"""Recompute A100 contrasts from the recorded score flags, using one task as one cluster."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

from harmony_mirage.inference import CHAMPION_ID, MODEL_ID
from harmony_mirage.paired import TaskPair, compare, read_report

from .model_paths import REVISIONS

CASES = {
    "base": MODEL_ID,
    "self": CHAMPION_ID,
    "base_low": MODEL_ID,
    "self_low": CHAMPION_ID,
    "code_self": "self",
    "code_teacher": "teacher",
    "base_alt": MODEL_ID,
    "self_alt": CHAMPION_ID,
}


def index(samples):
    result = {}
    for row in samples:
        key = row["task_id"]
        if key in result or not isinstance(row["exact"], bool) or row["exact"] != (row["status"] == "pass"):
            raise ValueError("Repeated task or invalid score")
        result[key] = row
    return result


def paired(left, right, *, effort_changed=False):
    if not left or left.keys() != right.keys():
        raise ValueError("Incomplete panel")
    observations = []
    for uid, x in left.items():
        y = right[uid]
        for field in ("seed", "family", "signature", "budget", "panel"):
            if x[field] != y[field]:
                raise ValueError(f"Different {field} for {uid}")
        if (x["prompt_sha256"] == y["prompt_sha256"]) == effort_changed:
            raise ValueError(f"Unexpected prompt change for {uid}")
        observations.append(TaskPair(x["panel"], x["family"], uid, 1, int(x["exact"]), int(y["exact"])))
    return compare(observations)


def usage(rows):
    return {
        "mean_generated": mean(r["completion_tokens"] for r in rows.values()),
        "length_stops": sum(r["finish_reason"] == "length" for r in rows.values()),
        "reasoning_present": sum(r["thinking_tokens"] > 0 for r in rows.values()),
        "status": Counter(r["status"] for r in rows.values()),
    }


def interaction(b, s, bl, sl):
    # Each synthetic pair is (medium-trained + low-base, low-trained + medium-base).
    # The difference is divided by 2 in compare(), so rescale both the point and the interval.
    pairs = [
        TaskPair(
            x["panel"],
            x["family"],
            k,
            2,
            int(s[k]["exact"]) + int(bl[k]["exact"]),
            int(sl[k]["exact"]) + int(x["exact"]),
        )
        for k, x in b.items()
    ]
    report = compare(pairs)
    return {
        "delta_pp": 2 * report["delta_pp"],
        "task_bootstrap_95_pp": [2 * q for q in report["task_bootstrap_95_pp"]],
        "paired_task_p": report["paired_task_p"],
    }


def analyze(folder):
    data = {}
    common = None
    for label, model in CASES.items():
        file = folder / (label + ".json.gz")
        if not file.exists() and label.startswith("code_"):
            continue
        report = read_report(file)
        meta = report["metadata"]
        if meta["model"] != model or meta["revision"] != REVISIONS[model]:
            raise ValueError("Wrong model")
        if meta.get("effort", "medium") != ("low" if label.endswith("_low") else "medium"):
            raise ValueError("Wrong effort")
        conditions = [
            meta[k] for k in ("tasks_sha256", "template_sha256", "max_len", "date", "workers", "eager", "vllm")
        ]
        if common is not None and common != conditions:
            raise ValueError("Changed conditions")
        common = conditions
        data[label] = report["samples"]

    def panel(name, which, cap):
        if which == "alternate" and name in ("base", "self"):
            name += "_alt"
        rows = index(
            r
            for r in data[name]
            if r["budget"] == cap and (r["family"] if r["panel"] == "control" else r["panel"]) == which
        )
        if len(rows) != (192 if which in ("gsm", "arc") else 280):
            raise ValueError("Incomplete inputs")
        return rows

    results = {}

    def contrast(title, a, b, *, changed=False):
        results[title] = {
            "baseline": usage(a),
            "trained": usage(b),
            "paired": paired(a, b, effort_changed=changed),
        }

    for name in ("standard", "alternate", "arc", "gsm"):
        caps = [3072] if name in ("arc", "gsm") else [1536, 3072, 4096, 6144, 8192]
        for cap in caps:
            contrast(f"{name}/medium/{cap}", panel("base", name, cap), panel("self", name, cap))
        if "code_self" in data and "code_teacher" in data:
            a, b = panel("code_teacher", name, 3072), panel("code_self", name, 3072)
            contrast(f"{name}/code_self_minus_teacher", a, b)
            contrast(f"{name}/harmony_minus_code_self", b, panel("self", name, 3072))
            contrast(f"{name}/code_self_minus_base", panel("base", name, 3072), b)
            if name in ("arc", "gsm"):
                # A bound, not a measured success rate. Give the code-only model all format failures.
                optimistic = {k: {**v, "exact": v["exact"] or v["status"] == "format"} for k, v in b.items()}
                results[f"{name}/harmony_minus_code_upper_bound"] = paired(optimistic, panel("self", name, 3072))
    for cap in (1536, 3072):
        b, s, bl, sl = [panel(arm, "standard", cap) for arm in ("base", "self", "base_low", "self_low")]
        contrast(f"standard/low/{cap}", bl, sl)
        contrast(f"standard/base_low_minus_medium/{cap}", b, bl, changed=True)
        contrast(f"standard/self_low_minus_medium/{cap}", s, sl, changed=True)
        contrast(f"standard/self_medium_minus_base_low/{cap}", bl, s, changed=True)
        results[f"standard/effort_interaction/{cap}"] = interaction(b, s, bl, sl)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    sys.stdout.write(json.dumps(analyze(parser.parse_args().folder), indent=2) + "\n")
