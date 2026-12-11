"""Reproduce paired counts from the measured H200 and A100 outcomes.

No service, generated code, credentials or model weights are used. Each
procedural document is one unit. Repeated fixed documents form one cluster.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from statistics import fmean
from typing import Any


def exact_p(deltas: Iterable[int]) -> float:
    """Two-sided random sign test. Binary paired units give exact McNemar."""
    total = 0
    distribution = Counter({0: 1})
    for delta in deltas:
        if not delta:
            continue
        total += delta
        nxt: Counter[int] = Counter()
        for value, n in distribution.items():
            nxt[value + delta] += n
            nxt[value - delta] += n
        distribution = nxt
    return sum(n for k, n in distribution.items() if abs(k) >= abs(total)) / distribution.total()


def compare(rows: list[dict[str, Any]], control: str, treatment: str, field: str) -> dict[str, Any]:
    if not rows:
        raise ValueError("Empty matched panel")
    wins = losses = 0
    paired: Counter[str] = Counter()
    for r in rows:
        a = r["arms"][control][field]
        b = r["arms"][treatment][field]
        if type(a) is not bool or type(b) is not bool:
            raise ValueError("Expected binary outcomes")
        wins += b and not a
        losses += a and not b
        paired[r["sha"]] += int(b) - int(a)
    return {
        "n": len(rows),
        "documents": len(paired),
        "gains": wins,
        "losses": losses,
        "delta_pp": 100 * (wins - losses) / len(rows),
        "p": exact_p(paired.values()),
    }


def summarize(rows: list[dict[str, Any]], arms: set[str]) -> dict[str, Any]:
    if not rows:
        raise ValueError("Empty evaluation")
    seen = set()
    counts: dict[str, Counter[str]] = {name: Counter() for name in sorted(arms)}
    for trial in rows:
        key = trial["seed"], trial["sha"]
        if key in seen or set(trial["arms"]) != arms:
            raise ValueError("Duplicated or missing trial")
        seen.add(key)
        for name, r in trial["arms"].items():
            c = counts[name]
            for field, value in r.items():
                if type(value) is bool:
                    c[field] += int(value)
            if "initial" not in r:
                continue
            if r["initial_local"] == r["retry"]:
                raise ValueError("Second turn does not agree with initial local verdict")
            if r["initial"] and trial["gold_local"] != r["initial_local"]:
                raise ValueError("First answer disagrees with the gold residual check")
            if r["exact"] and trial["gold_local"] != r["local"]:
                raise ValueError("Final answer disagrees with the gold residual check")
            if r["clean"] != (r["exact"] and not any(r[f] for f in ("merge", "leak", "silent", "excess"))):
                raise ValueError("Inconsistent clean pass")
            c["false_reject_final"] += r["exact"] and not r["local"]
            c["false_accept_final"] += r["local"] and not r["exact"]
            c["fix"] += not r["initial"] and r["exact"]
            c["lost"] += r["initial"] and not r["exact"]
            if r["retry"]:
                reason = "exact" if r["initial"] else "wrong"
                c[f"retry_{reason}"] += 1
                if "repeat" in r:
                    c[f"copy_{reason}"] += r["repeat"]
                    c[f"flagged_copy_{reason}"] += r["repeat"] and r["flag"]
    for c in counts.values():
        if c["exact"] != c["initial"] + c["fix"] - c["lost"]:
            raise ValueError("Inconsistent repair counts")
    return {
        "n": len(rows),
        "gold_verified": sum(bool(r["gold_local"]) for r in rows),
        "totals": counts,
        "mean_tokens": {a: fmean(r["arms"][a]["tokens"] for r in rows) for a in sorted(arms)},
    }


def report(payload: dict[str, Any]) -> dict[str, Any]:
    by_split = defaultdict(list)
    for r in payload["official"]["trials"]:
        by_split[r["split"]].append(r)
    official = {}
    for split, rows in sorted(by_split.items()):
        names = {"base", "round2"}
        if split == "loghub_ood":
            # Loghub has no reference record list. Never pool it with the synthetic trials.
            official[split] = {
                name: {f: fmean(r["arms"][name][f] for r in rows) for f in ("parse", "line_recall")}
                for name in sorted(names)
            }
            continue
        official[split] = summarize(rows, names)
        official[split]["comparisons"] = {k: compare(rows, "base", "round2", k) for k in ("clean", "exact")}
    trials = payload["confirmation"]["trials"]
    confirmation = summarize(trials, {"sft", "proxy", "round1", "round2"})
    pairs = [("proxy", "round1"), ("round1", "round2"), ("proxy", "round2"), ("sft", "round1")]
    all_pairs = {}
    for control, treatment in pairs:
        diffs = {
            field: compare(trials, control, treatment, field)
            for field in ("clean", "exact", "initial", "flag", "repeat")
        }
        for group in ("wrong", "exact"):
            same = [
                r
                for r in trials
                if all(
                    r["arms"][arm]["retry"] and r["arms"][arm]["initial"] == (group == "exact")
                    for arm in (control, treatment)
                )
            ]
            if same:
                diffs[group + "_first_both_retry"] = {
                    f: compare(same, control, treatment, f) for f in ("repeat", "exact")
                }
        all_pairs[control + "_to_" + treatment] = diffs
    confirmation["comparisons"] = all_pairs
    return {"official": official, "confirmation": confirmation}


if __name__ == "__main__":
    path = Path(__file__).with_name("artifacts") / "paired_trials.json"
    sys.stdout.write(json.dumps(report(json.loads(path.read_text())), indent=2, sort_keys=True) + "\n")
