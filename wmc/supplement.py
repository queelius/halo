"""Check every reward and replay alternative retry decisions from compact records.

Run python -m wmc.supplement. Pass --data-dir with the three public GRPO
files for a byte and candidate check. No programs from model replies run.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from .paired import Trial, compare

Row = dict[str, Any]
DIR = Path(__file__).parent / "artifacts"
REWARDS = ("proxy", "round1", "round2")
RULES = ("cheap", "count", "loose", "stop")


def packet(name: str) -> Row:
    with gzip.open(DIR / f"{name}_audit.json.gz") as src:
        return json.load(src)


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def group_id(row: Row) -> str:
    data = {k: row[k] for k in ("prompt", "completions")}
    return sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def leaders(values: list[float]) -> set[int]:
    maximum = max(values)
    return {i for i, x in enumerate(values) if x == maximum}


def difference(bits: str, first: set[int], second: set[int]) -> Fraction:
    """Change in the success probability with uniform sampling over maximum rewards."""

    def rate(indices: set[int]) -> Fraction:
        return Fraction(sum(int(bits[i]) for i in indices), len(indices))

    return rate(second) - rate(first)


def positive(rows: list[Row]) -> Row:
    """Count positive advantages before the step cap. Offsets are irrelevant to the sign."""
    total: Counter[str] = Counter()
    for row in rows:
        if row["round"] != 1 or row["holdout"]["round1"]:
            continue
        flagged = np.array([bit == "1" for bit in row["flagged"]])
        total["flagged"] += int(flagged.sum())
        for arm in ("proxy", "round1"):
            scores = np.asarray(row["rewards"][arm], dtype=np.float64)
            z = (scores - scores.mean()) / (scores.std(ddof=1) + 1.0e-4)
            if max(scores) == min(scores):
                continue
            total[arm] += int(((z > 0) & flagged).sum())
    return dict(total)


def repeated_messages(raw: list[bytes], ordered: list[Row], eligible: set[str]) -> Row:
    """Match nonblank roles and text exactly as in score_wmc_offline_grpo."""
    groups: dict[str, list[tuple[int, int, bool, float, float, float]]] = defaultdict(list)
    for index, (line, row) in enumerate(zip(raw, ordered, strict=True)):
        item = json.loads(line)
        for j, completion in enumerate(item["completions"]):
            events = []
            for msg in item["prompt"] + completion:
                text = str(msg.get("content") or "")
                if text.strip():
                    events.append((msg["role"], text))
            key = sha256(json.dumps(events, ensure_ascii=False).encode()).hexdigest()
            groups[key].append(
                (index, j, row["hash"] in eligible, row["proxy"][j], row["policy"][j], item["rewards"][j])
            )
    result: Row = {}
    for subset in ("all", "eligible"):
        counts: Counter[str] = Counter()
        conflicts = []
        for items in groups.values():
            rows = [r for r in items if subset == "all" or r[2]]
            counts["repeated_sequences"] += len(rows) > 1
            counts["candidates"] += len(rows)
            for left, right in combinations(rows, 2):
                counts["pairs"] += 1
                counts["within_group"] += left[0] == right[0]
                counts["local_differences"] += left[3] != right[3]
                counts["policy_differences"] += left[4] != right[4]
                counts["reward_differences"] += left[5] != right[5]
                if left[3:] != right[3:]:
                    conflicts.append([r[:2] + r[3:] for r in (left, right)])
        result[subset] = {"counts": counts, "conflicts": conflicts}
    return result


def reward_report(data: Row, files: Path | None = None) -> Row:
    """Recompute the mixed penalty and distinguish a changed tie from a replaced leader."""
    groups = data["groups"]
    require(len(groups) == len({r["hash"] for r in groups}) == 900, "Repeated or missing candidate groups")
    training: dict[str, set[str]] = {}
    stats: dict[str, Counter[str]] = {}
    duplicates = {}
    for name in REWARDS:
        ordered = sorted((r for r in groups if name in r["index"]), key=lambda r: r["index"][name])
        n = len(ordered)
        require(n == (900 if name == "round2" else 450), "Incomplete file")
        # datasets.train_test_split at test_size .05 uses the ceiling for test size.
        held = set(np.random.default_rng(42).permutation(n)[: (n + 19) // 20])
        counts: Counter[str] = Counter()
        training[name] = set()
        raw = []
        if files is not None:
            src = data["sources"][name]
            body = (files / src["file"]).read_bytes()
            require(sha256(body).hexdigest() == src["sha256"], "Dataset digest mismatch")
            raw = body.splitlines()
            require(len(raw) == n, "Dataset length mismatch")
        for i, row in enumerate(ordered):
            require(row["index"][name] == i and row["holdout"][name] == (i in held), "Unexpected split")
            if name != "round2":
                require(row["round"] == 1 and row["index"]["proxy"] == row["index"]["round1"], "Different pool")
            values = row["rewards"][name]
            require(len(values) == 8, "Expected eight candidates")
            if raw:
                item = json.loads(raw[i])
                require(group_id(item) == row["hash"] and item["rewards"] == values, "Candidate or reward drift")
            power = 0 if name == "proxy" else row["round"] + 1
            predicted = [round(p * w**power, 4) for p, w in zip(row["proxy"], row["policy"], strict=True)]
            require(values == predicted, "Published reward differs from the penalty rule")
            varying = max(values) != min(values)
            counts["nonconstant"] += varying
            counts["held_nonconstant"] += varying and i in held
            if varying and i not in held:
                training[name].add(row["hash"])
        stats[name] = counts
        counts["kept"] = len(training[name])
        if raw and name == "round2":
            duplicates = repeated_messages(raw, ordered, training[name])
    for rnd in (1, 2):
        c = stats[f"round{rnd}_source"] = Counter()
        for row in groups:
            if row["round"] != rnd:
                continue
            old = row["proxy"]
            new = row["rewards"]["round2"]
            if rnd == 1:
                require(row["rewards"]["round1"] == new and row["rewards"]["proxy"] == old, "Pooled drift")
            require(
                all(
                    len(row[k]) == 8 and set(row[k]) <= set("01")
                    for k in ("flagged", "same_program", "exact_parser", "clean_pass")
                ),
                "Invalid flags",
            )
            require(row["flagged"] == "".join(str(int(s < 1)) for s in row["policy"]), "Flag mismatch")
            c["flagged"] += row["flagged"].count("1")
            c["first_turn"] += row["turn"] == 1
            c["positive_feedback"] += row["prior"] is True
            if row["prior"] is False:
                c["negative_feedback"] += 1
                c["same_program_after_alarm"] += row["same_program"].count("1")
                c["flag_same_after_alarm"] += sum(
                    f == p == "1" for f, p in zip(row["flagged"], row["same_program"], strict=True)
                )
            c["different_values"] += sum(a != b for a, b in zip(old, new, strict=True))
            c["different_groups"] += old != new
            a, b = leaders(old), leaders(new)
            c["first_index_changed"] += min(a) != min(b)
            c["disjoint"] += not (a & b)
            if a == b:
                continue
            c["different_leaders"] += 1
            c["strict_subset"] += b < a
            c["second_turn"] += row["turn"] == 2
            c["flagged_dropped"] += sum(int(row["flagged"][i]) for i in a - b)
            c["flagged_left"] += sum(int(row["flagged"][i]) for i in b)
            c["remaining"] += len(b)
            for bit in ("exact_parser", "clean_pass"):
                d = difference(row[bit], a, b)
                c[f"{bit}_better"] += d > 0
                c[f"{bit}_worse"] += d < 0
    return {
        "counts": stats,
        "repeated_messages": duplicates,
        "flagged_positive": positive(groups),
        "gained_training_groups": len(training["round1"] - training["proxy"]),
        "lost_training_groups": len(training["proxy"] - training["round1"]),
    }


def decisions(rows: list[Row]) -> Row:
    """Keep the recorded second action unless the selected check cancels it."""
    summary: Row = {
        "n": len(rows),
        "distinct": len({r["sha"] for r in rows}),
        "initial": sum(r["first"] for r in rows),
        "lost": sum(r["first"] and not r["last"] for r in rows),
        "retry": sum(r["retry"] for r in rows),
        "exact": sum(r["last"] for r in rows),
        "clean": sum(r["clean"] for r in rows),
        "simple": len({r["sha"] for r in rows if r["simple"]}),
        "declined": len({r["sha"] for r in rows if r["declined"]}),
        "mode_changed": sum(r["mode_sensitivity"] for r in rows),
        "decision_changed": sum(r["flip"] for r in rows),
    }
    for key in RULES:
        skipped = [r for r in rows if r[key]]
        summary[key] = {
            "skipped": len(skipped),
            "skipped_wrong": sum(not r["first"] for r in skipped),
            "gained": sum(r["first"] and not r["last"] for r in skipped),
            "lost": sum(r["last"] and not r["first"] for r in skipped),
            "exact": sum(r["first"] if r[key] else r["last"] for r in rows),
        }
    if rows[0]["panel"] == "additional":
        for key in ("decoy_any", "leak", "silent", "tokens", "zero", "excess", "proposed", "reference_pass"):
            summary[key] = sum(r[key] for r in rows)
    return summary


def contrast(pairs: Sequence[tuple[Row, Row]], *, draws: int = 50000) -> Row:
    """Estimate the change in clean passes from Round 2 to Round 1 within seed and regime."""
    bins: Counter[tuple[int, str]] = Counter()
    trials = []
    for first, second in pairs:
        for key in ("sha", "seed", "regime", "reference_pass"):
            require(first[key] == second[key], "Mismatched round comparison")
        stratum = first["seed"], first["regime"]
        bins[stratum] += 1
        trials.append(Trial(first["sha"], first["clean"], second["clean"], stratum))
    require(len(bins) == 12 and set(bins.values()) == {120}, "Unbalanced additional panel")
    return compare(trials, draws=draws)


def control_report(rows: list[Row]) -> Row:
    """Compare like pools and separate ordinary retries from shared supervised histories."""
    names = {"sft", "proxy", "round1", "round2", "pooled_proxy", "verified"}
    require(len(rows) == len({r["sha"] for r in rows}) == 480, "Incomplete controls")
    totals: dict[str, Counter[str]] = defaultdict(Counter)
    for r in rows:
        arms = r["arms"]
        require(set(arms) == names, "Missing control arm")
        for name, cell in arms.items():
            for field in ("first", "last", "clean", "stop", "retry", "count"):
                require(type(cell[field]) is bool, "Expected binary outcome")
                totals[name][field] += cell[field]
            totals[name]["lost"] += cell["first"] and not cell["last"]
            totals[name]["fixed"] += not cell["first"] and cell["last"]
            totals[name]["early_error"] += cell["stop"] and not cell["first"]
            for extra in ("retry_from_sft", "caution_from_sft"):
                require((extra in cell) == arms["sft"]["retry"], "Inconsistent continuation")
                if extra in cell:
                    end = "kept" if arms["sft"]["first"] else "fixed"
                    totals[name][extra + "_" + end] += cell[extra]
    contrasts = {}
    for left, right in (("proxy", "round1"), ("pooled_proxy", "round2"), ("verified", "round2")):
        contrasts[left + "_to_" + right] = {
            field: compare(
                Trial(r["sha"], r["arms"][left][field], r["arms"][right][field], (r["seed"], r["regime"]))
                for r in rows
            )
            for field in ("clean", "last")
        }
    return {"totals": totals, "paired": contrasts}


def retry_report(rows: list[Row]) -> Row:
    panel: dict[str, dict[str, list[Row]]] = defaultdict(lambda: defaultdict(list))
    ids: set[tuple[str, str, int]] = set()
    unique: dict[str, tuple[str, bool, bool]] = {}
    for r in rows:
        key = (r["sha"], r["arm"], r["seed"])
        require(key not in ids, "Repeated trial")
        ids.add(key)
        sig = r["panel"], r["simple"], r["declined"]
        require(unique.setdefault(r["sha"], sig) == sig, "Changed input or deterministic result")
        require(
            all(type(r[k]) is bool for k in (*RULES, "first", "last", "clean", "retry", "simple", "declined")),
            "Invalid outcome",
        )
        require(not (r["declined"] and r["simple"]), "A declined file cannot be exact")
        require(r["retry"] or r["first"] == r["last"], "Unlogged second action")
        require(r["last"] or not r["clean"], "Clean pass without exact records")
        require(r["retry"] >= r["cheap"] >= r["count"] >= r["loose"] >= r["stop"], "Inconsistent exit")
        panel[r["panel"]][r["arm"]].append(r)
    require(len(unique) == 2152 and len(ids) == 5712, "Missing trials")
    for arms in panel.values():
        keys = [{(r["seed"], r["sha"]) for r in block} for block in arms.values()]
        require(all(k == keys[0] for k in keys), "Unpaired trials")
    result = {name: {arm: decisions(block) for arm, block in arms.items()} for name, arms in panel.items()}
    two = {r["sha"]: r for r in panel["additional"]["round2"]}
    pairs = [(two[r["sha"]], r) for r in panel["additional"]["round1"]]
    require(len(two) == len(pairs), "Repeated additional archive")
    result["round1_minus_round2"] = contrast(pairs)
    result["additional_by_seed"] = {
        str(s): {a: sum(r["clean"] for r in block if r["seed"] == s) for a, block in panel["additional"].items()}
        for s in sorted({r["seed"] for r in two.values()})
    }
    return result


def delivery_report(rows: list[Row]) -> Row:
    """Demand both changed answers, in both formats for the new panel."""
    blocks: dict[str, dict[str, list[Row]]] = defaultdict(lambda: defaultdict(list))
    require(len(rows) == len({r["request"] for r in rows}) == 3456, "Duplicated or missing request")
    for r in rows:
        require(r["base"]["prompt"] == r["trained"]["prompt"], "Different tokenized requests")
        require(r["panel"] in ("old", "second", "cross"), "Unknown panel")
        label = r["condition"] if r["panel"] == "cross" else r["panel"]
        blocks[label][r["group"]].append(r)
    require(set(blocks) == {"old", "second", "default", "marker", "explain"}, "Missing panel")
    result = {}
    for label, groups in blocks.items():
        n = 2 if label in ("old", "second") else 4
        require(len(groups) == 216, "Incomplete panel")
        for group in groups.values():
            require(len(group) == len({(r["kind"], r["key"]) for r in group}) == n, "Missing variant")
            require(len({r["answer"] for r in group}) == 2, "Expected changed answer")
            require(len({(r["task"], r["seed"]) for r in group}) == 1, "Inconsistent strata")
        results = {}
        for field in ("choice", "last"):
            trials = []
            for key, group in groups.items():
                base, trained = (all(r[side][field] == r["answer"] for r in group) for side in ("base", "trained"))
                trials.append(Trial(key, base, trained, (group[0]["task"], group[0]["seed"])))
            results[field] = compare(trials)
        result[label] = results
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    result = {
        "reward": reward_report(packet("reward"), args.data_dir),
        "controls": control_report(packet("controls")["rows"]),
        "delivery": delivery_report(packet("delivery")["rows"]),
        "retries": retry_report(packet("retry")["rows"]),
    }
    json.dump(result, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
