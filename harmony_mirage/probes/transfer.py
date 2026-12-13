"""Separate the two headline families from the five others on the later confirmation set."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from harmony_mirage.paired import TaskPair, compare, read_report

from .select import best, load

ROOT = Path(__file__).resolve().parents[1] / "evidence"


def group(before: dict, after: dict, held_out: set[str], policy: str) -> dict:
    if before.keys() != after.keys() or not before:
        raise ValueError("Unmatched task identifiers")
    signatures = set()
    joint = []
    counts = Counter()
    for uid, x in before.items():
        y = after[uid]
        if any(x[k] != y[k] for k in ("family", "signature", "seed", "prompts")) or x["signature"] in signatures:
            raise ValueError("Changed or duplicate input")
        signatures.add(x["signature"])
        family = x["family"]
        counts[family] += 1
        scores = []
        for row in (x, y):
            data = row["policies"][policy]
            (call,) = data["calls"]
            integer = call["status"] == "integer"
            if type(data["correct"]) is not bool or (data["correct"] and not integer):
                raise ValueError("Invalid output status")
            scores.append((int(data["correct"]), int(integer), call["prompt"], call["generated"]))
        joint.append((uid, family, *scores))
    if not held_out or not held_out < counts.keys():
        raise ValueError("Missing families")

    def summarize(records: list) -> dict:
        def result(i: int) -> dict:
            pairs = [TaskPair("confirmation", f, uid, 1, a[i], b[i]) for uid, f, a, b in records]
            return compare(pairs)

        transitions = Counter((bool(a[1]), bool(b[1]), bool(a[0]), bool(b[0])) for _, _, a, b in records)
        return {
            "exact": result(0),
            "integer": result(1),
            "prompt": [sum(row[i][2] for row in records) for i in (2, 3)],
            "generated": [sum(row[i][3] for row in records) for i in (2, 3)],
            "states": [[*k, v] for k, v in sorted(transitions.items())],
        }

    subsets = {
        "all": joint,
        "same_two": [r for r in joint if r[1] in held_out],
        "other_five": [r for r in joint if r[1] not in held_out],
    }
    subsets.update({f: [r for r in joint if r[1] == f] for f in sorted(counts)})
    return {k: summarize(data) for k, data in subsets.items()}


def report(folder: Path = ROOT) -> dict:
    headline = read_report(folder / "heldout" / "protocol.json")
    held_out = set(headline["families"])
    p = folder / "prospective"
    choice = p / "decision.json"
    decision = read_report(choice)
    scores, sources = load(p, p / "design.json", "confirmation", choice)
    if sources != decision["sources"] or len(held_out) != 2:
        raise ValueError("Study identity changed")
    for key in ("base", "trained"):
        if (
            decision[key] != best(decision["development"], base=key == "base")
            or decision[key]["policy"] != "single/plan"
        ):
            raise ValueError("Frozen policy changed")
    base, trained = [scores[decision[k]["arm"]] for k in ("base", "trained")]
    if len(base) != 280 or set(Counter(r["family"] for r in base.values()).values()) != {40}:
        raise ValueError("Incomplete study")
    return {k: group(base, trained, held_out, k) for k in ("single/plan", "single/standard", "single/direct")}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))  # noqa: T201
