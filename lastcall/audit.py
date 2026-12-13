"""Recompute results from saved field decisions. No model or network required."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from lastcall.calibration import compare, ranking
from lastcall.metrics import breakdown, summary
from lastcall.probes import SEEDS
from lastcall.protocol import LEVELS, filtered, select

DIRECTORY = Path(__file__).with_name("artifacts")
METHODS = ("base", "first", "second")


def observations(directory: Path = DIRECTORY) -> dict:
    logs = json.loads(gzip.decompress((directory / "observations.json.gz").read_bytes()))
    jobs = json.loads((directory / "jobs.json").read_bytes())
    hashes = {}
    for name, item in logs.items():
        panel, method, prompt = name.split("-")
        rows = item["rows"]
        if not rows or len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Empty or duplicate observations")
        summary(rows)
        if not item["hash"]:
            if method not in ("prior", "logistic", "nearest"):
                raise ValueError("Missing prompt digest")
            continue
        if name not in jobs["raw_hashes"] or len(item["hash"]) != 64:
            raise ValueError("Missing job record")
        if hashes.setdefault((panel, prompt), item["hash"]) != item["hash"]:
            raise ValueError("Unpaired prompts")
        for r in rows:
            if any(
                (not 0 <= p <= 1) or label != ("Yes" if p >= 0.5 else "No")
                for p, label in zip(r["yes"], r["pred"], strict=True)
            ):
                raise ValueError("Disagreement with saved probabilities")
    return logs


def correct(row: dict) -> int:
    return int(summary([row])["exact"])


def signature(row: dict) -> tuple:
    return (row["id"], row["group"], row["service"], tuple(row["gold"]), tuple(row["keys"]))


def paired(before: list[dict], after: list[dict], draws: int = 20_000) -> dict:
    """Percentile bootstrap of the paired absolute difference, resampling dialogues."""
    groups = defaultdict(lambda: [0, 0])
    services = defaultdict(lambda: [0, 0])
    outcomes = Counter()
    for a, b in zip(before, after, strict=True):
        if signature(a) != signature(b):
            raise ValueError("Outcomes do not share the same case")
        x, y = correct(a), correct(b)
        outcomes[(x, y)] += 1
        for counter in (groups[a["group"]], services[a["service"]]):
            counter[0] += y - x
            counter[1] += 1
    if not groups or draws < 1:
        raise ValueError("Empty comparison")
    matrix = np.array(list(groups.values()), dtype=np.int64)
    hits, n = matrix.sum(axis=0).tolist()
    rng = np.random.default_rng(31793)
    samples = []
    for off in range(0, draws, 256):
        block = rng.integers(len(matrix), size=(min(draws - off, 256), len(matrix)))
        diffs = matrix[block].sum(axis=1)
        samples.extend((diffs[:, 0] / diffs[:, 1]).tolist())
    loo = [(hits - a) / (n - b) for a, b in services.values() if b < n]
    return {
        "n": n,
        "dialogues": len(groups),
        "gains": outcomes[0, 1],
        "losses": outcomes[1, 0],
        "delta": hits / n,
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "services": len(services),
        "leave_one_service_out": [min(loo), max(loo)] if loo else None,
    }


def veto(rows: list[dict], matches: dict[str, list[str]]) -> list[dict]:
    if {r["id"] for r in rows} != matches.keys():
        raise ValueError("Wrong source for veto")
    return [
        {**r, "pred": ["No" if k in matches[r["id"]] else v for k, v in zip(r["keys"], r["pred"], strict=True)]}
        for r in rows
    ]


def intervention(rows: list[dict]) -> dict:
    counts = Counter()
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        key = b["id"].removeprefix(a["id"] + "~")
        if a["keys"] != b["keys"] or set(b["gold"]) | {key} != set(a["gold"]) or key in b["gold"]:
            raise ValueError("Malformed controlled pair")
        i = a["keys"].index(key)
        counts["pairs"] += 1
        counts["original"] += correct(a)
        counts["altered"] += correct(b)
        counts["both"] += correct(a) * correct(b)
        counts["probability_fell"] += a["yes"][i] > b["yes"][i]
        counts["target_flipped"] += a["pred"][i] == "Yes" and b["pred"][i] == "No"
    return dict(counts)


def score_table(rows: list[dict]) -> dict:
    s = summary(rows)
    return {
        k: s[k]
        for k in (
            "n",
            "exact",
            "extra",
            "omitted",
            "single_extra",
            "single_miss",
            "keep_all",
            "fields",
            "tp",
            "fp",
            "fn",
        )
    }


def strongest(logs: dict, ids: set[str]) -> dict:
    result = {}
    for model in (*METHODS, "prior", "nearest", "logistic", "examples"):
        which = "base-examples" if model == "examples" else model + "-main"
        rows = filtered(logs["test-" + which]["rows"], ids)
        dev = logs.get("dev-" + which)
        result[model] = compare(dev["rows"], rows) if dev else dict(**ranking(rows), raw=summary(rows)["exact"])
    return result


def stability(logs: dict, ids: set[str], draws: int) -> dict:
    result = {}
    groups = {}
    for name in METHODS:
        runs = [filtered(logs[f"seed{s}-{name}-main"]["rows"], ids) for s in SEEDS]
        if any(len(rows) != len(ids) for rows in runs):
            raise ValueError("Cases missing from one or more repeats")
        groups[name] = [row for run in runs for row in run]
        table = Counter()
        for triple in zip(*runs, strict=True):
            if len({r["id"] for r in triple}) != 1:
                raise ValueError("Unpaired orders")
            table[sum(map(correct, triple))] += 1
        result[name] = {
            "exact": [summary(rows)["exact"] for rows in runs],
            "greedy": [summary(rows, "greedy")["exact"] for rows in runs],
            "times_correct": [table[i] for i in range(len(runs) + 1)],
            "pooled": score_table(groups[name]),
        }
    result["gain"] = paired(groups["base"], groups["first"], draws)
    by_service = {}
    for k in sorted({r["service"] for r in groups["first"]}):
        by_service[k] = [summary([r for r in groups[name] if r["service"] == k])["exact"] for name in METHODS]
        by_service[k].append(sum(r["service"] == k for r in groups["first"]))
    result["by_service"] = by_service
    return result


def transfer(logs: dict, name: str, matches: dict[str, list[str]], draws: int) -> dict:
    rows = {k: logs[f"{name}-{k}-main"]["rows"] for k in METHODS}
    rows["examples"] = logs[name + "-base-examples"]["rows"]
    rows["veto"] = veto(rows["first"], matches)
    sets = {}
    for k, values in rows.items():
        repeated = [r for r in values if set(matches[r["id"]]) - set(r["gold"])]
        single = [r for r in values if len(r["gold"]) == 1]
        sets[k] = {"all": score_table(values), "repeat": score_table(repeated), "single": ranking(single)}
    return {
        "models": sets,
        "veto_gain": paired(rows["first"], rows["veto"], draws),
        "second_gain": paired(rows["first"], rows["second"], draws),
        "second_vs_veto": paired(rows["veto"], rows["second"], draws),
    }


def schema_pairs(logs: dict, ids: set[str]) -> dict:
    """Count every eligible pair once. A request can occur many times."""
    groups = defaultdict(list)
    for row in filtered(logs["test-first-main"]["rows"], ids):
        groups[row["service"], tuple(sorted(row["keys"]))].append(row)
    pairs = [
        (a["id"], b["id"])
        for group in groups.values()
        for a, b in combinations(group, 2)
        if a["gold"] != b["gold"] and a["group"] != b["group"]
    ]
    results = {}
    for tag in ("base-main", "base-examples", "first-main", "first-blind", "logistic-main", "second-main"):
        ok = {r["id"]: correct(r) for r in logs["test-" + tag]["rows"]}
        results[tag] = sum(ok[a] and ok[b] for a, b in pairs)
    return {"pairs": len(pairs), "requests": len({x for pair in pairs for x in pair}), "both": results}


def persistent(logs: dict, ids: set[str]) -> dict:
    """Characterize mistakes shared by all field orders, keeping each request once."""
    buckets = Counter()
    runs = [filtered(logs[f"seed{s}-first-main"]["rows"], ids) for s in SEEDS]
    for items in zip(*runs, strict=True):
        if any(correct(item) for item in items):
            continue
        service = items[0]["service"]
        gold = tuple(items[0]["gold"])
        predictions = {
            tuple(sorted(k for k, v in zip(r["keys"], r["pred"], strict=True) if v == "Yes")) for r in items
        }
        predicted = next(iter(predictions)) if len(predictions) == 1 else ("varied",)
        buckets[(service, gold, predicted)] += 1
    return {
        "requests": sum(buckets.values()),
        "patterns": [[s, list(y), list(p), n] for (s, y, p), n in buckets.most_common()],
    }


def analyze(directory: Path = DIRECTORY, draws: int = 20_000) -> dict:
    logs = observations(directory)
    cohorts = json.loads((directory / "cohorts.json").read_bytes())
    similarities = cohorts["similarity"]
    ids = set(similarities)
    clean = select(similarities)
    original = {r["id"] for r in logs["test-first-main"]["rows"] if r["fresh"] and r["gold"]}
    if ids != original:
        raise ValueError("Incomplete overlap data")
    sweeps = {}
    for t in LEVELS:
        keep = select(similarities, t)
        sweeps[str(t)] = {
            "n": len(keep),
            **{
                model: [summary(filtered(logs[f"seed{s}-{model}-main"]["rows"], keep))["exact"] for s in SEEDS]
                for model in METHODS
            },
        }
    matched = {}
    for name in ("first", "second"):
        rows = logs[f"contrast-{name}-main"]["rows"]
        matched[name] = intervention(rows)
        matched[name + "_veto"] = intervention(veto(rows, cohorts["matches"]["contrast"]))
    general = json.loads(gzip.decompress((directory / "general.json.gz").read_bytes()))
    return {
        "draws": draws,
        "original": stability(logs, ids, draws),
        "strict": stability(logs, clean, draws),
        "thresholds": sweeps,
        "baselines": strongest(logs, ids),
        "baselines_strict": strongest(logs, clean),
        "intervention": matched,
        "same_schema": schema_pairs(logs, clean),
        "stable_errors": persistent(logs, clean),
        "general": {
            name: {
                metric: [sum(r.get(metric, False) for r in values.values()), sum(metric in r for r in values.values())]
                for metric in ("forced", "strict", "readable")
            }
            for name, values in general.items()
        },
        **{k: transfer(logs, k, cohorts["matches"][k], draws) for k in ("transfer", "fresh")},
        "panels": {
            key: {
                k: {a: s[a] for a in ("n", "exact", "extra", "omitted") if a in s}
                for k, s in breakdown(value["rows"]).items()
            }
            for key, value in logs.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--draws", type=int, default=20_000)
    args = parser.parse_args()
    result = analyze(draws=args.draws)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    for key in ("strict", "original"):
        sys.stdout.write(
            json.dumps({key: {name: result[key][name]["exact"] for name in METHODS}, "paired": result[key]["gain"]})
            + "\n"
        )
    sys.stdout.write(json.dumps(result["intervention"]) + "\n")


if __name__ == "__main__":
    main()
