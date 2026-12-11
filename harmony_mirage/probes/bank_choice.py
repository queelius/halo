"""Measure every possible program library by combining the held-out scores of individual programs."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from math import prod
from pathlib import Path

from harmony_mirage.paired import read_report
from harmony_mirage.proximity import digest as text_digest

from .extraction import MODELS, choose, indexed
from .score_probe import digest


def outcomes(programs, rows):
    """Count libraries at each possible total score, choosing one program per group."""
    available = {}
    scores = {}
    for group, info in programs.items():
        choices = set(info["eligible"])
        if not choices or len(choices) != len(info["eligible"]) or info["candidate_sha256"] != min(choices):
            raise ValueError("Changed program set or digest order")
        available[group] = choices
        scores[group] = Counter(dict.fromkeys(choices, 0))
    sizes = Counter()
    verdicts = Counter()
    seen = set()
    for row in rows:
        uid, group = row["task_id"], row["group"]
        if uid in seen or row["answers"].keys() != available[group]:
            raise ValueError("Duplicate question or missing program")
        seen.add(uid)
        sizes[group] += 1
        for key, status in row["answers"].items():
            scores[group][key] += status == "pass"
            verdicts[status] += 1
    if sizes.keys() != programs.keys():
        raise ValueError("Missing evaluation group")
    histogram = {0: 1}
    for group in programs:
        counts = Counter(scores[group].values())
        new = defaultdict(int)
        for previous, multiplicity in histogram.items():
            for successes, occurrences in counts.items():
                new[previous + successes] += multiplicity * occurrences
        histogram = dict(new)
    banks = prod(map(len, available.values()))
    if sum(histogram.values()) != banks:
        raise ValueError("Missing combinations")
    return {
        "questions": len(rows),
        "executions": verdicts,
        "programs": sum(map(len, available.values())),
        "perfect_programs": sum(v == sizes[group] for group, values in scores.items() for v in values.values()),
        "banks": banks,
        "selected_correct": sum(scores[k][v["candidate_sha256"]] for k, v in programs.items()),
        "minimum": min(histogram),
        "maximum": max(histogram),
        "expected_correct": sum(n * multiplicity for n, multiplicity in histogram.items()) / banks,
        "perfect_fraction": histogram.get(len(rows), 0) / banks,
        "distribution": dict(sorted(histogram.items())),
    }


def acquire(rows, training):
    """Use only the first draw from each model. Stop on the first passing program per group."""
    order = sorted(training, key=lambda uid: text_digest("structure-mixture-v1/" + uid))
    inputs = defaultdict(dict)
    for row in rows:
        uid, arm = row["id"], row["arm"]
        if row["draw"] != 0:
            continue
        if arm in inputs[uid] or arm not in MODELS or row["group"] != training[uid]:
            raise ValueError("Invalid first draw")
        inputs[uid][arm] = row
    if any(set(inputs[uid]) != set(MODELS) for uid in training):
        raise ValueError("Missing first draw")

    def schedule(start, both, alternate):
        used = []
        done = set()
        for rank, uid in enumerate(order):
            group = training[uid]
            if group in done:
                continue
            first = (start + rank * alternate) % 2
            for index in (first, 1 - first) if both else (first,):
                draw = inputs[uid][MODELS[index]]
                used.append(draw)
                if draw["passed"] == draw["support"]:
                    done.add(group)
                    break
        return choose(used)

    costs = {}
    for start, name in enumerate(MODELS):
        costs[name] = schedule(start, False, False)
        costs[name + "_first"] = schedule(start, True, False)
        costs["alternating_" + str(start)] = schedule(start, True, True)
    return costs


def random_order(rows):
    """Expected costs for a uniform permutation of proposals, skipping solved groups."""
    first = [r for r in rows if not r["draw"]]
    passing = Counter(r["group"] for r in first if r["passed"] == r["support"])
    totals = Counter()
    for r in first:
        # Visit exactly when there is no passing proposal in this group earlier in the order.
        chance = Fraction(1, passing[r["group"]] + int(r["passed"] != r["support"]))
        totals["draws"] += chance
        totals["completion_tokens"] += chance * r["completion"]
        totals["prompt_tokens"] += chance * r["prompt"]
        totals["verified_inputs"] += chance * r["checked"]
    return {k: float(v) for k, v in totals.items()}


def success(plans, records):
    return {
        name: Counter(r["answers"][sel[r["group"]]] if r["group"] in sel else "abstain" for r in records)
        for name, plan in plans.items()
        for sel in [plan["selected"]]
    }


def inspect(folder):
    path = folder / "programs.json"
    packet = read_report(path)
    programs = packet["programs"]
    rows = read_report(folder / "attempts.json.gz")["scores"]
    indexed(rows, packet["training"])
    expected = {g: set(info["eligible"]) for g, info in programs.items()}
    qualified = defaultdict(set)
    for r in rows:
        if r["draw"] == 0 and r["passed"] == r["support"]:
            qualified[r["group"]].add(r["program"])
    if expected != qualified:
        raise ValueError("Changed eligible set")
    plans = acquire(rows, packet["training"])
    combined = []
    result = {"early_stop": {"development": plans, "uniform_order_mean": random_order(rows)}}
    for panel in ("primary", "confirmation"):
        observed = read_report(folder / f"sensitivity_{panel}.json.gz")
        expected = read_report(folder / f"compiled_{panel}.json.gz")
        if observed["bank"] != digest(path) or observed["tasks"] != expected["questions"]:
            raise ValueError("Changed programs or question panel")
        if len(observed["records"]) != len(expected["records"]):
            raise ValueError("Missing evaluation question")
        for row, ref in zip(observed["records"], expected["records"], strict=True):
            if any(row[key] != ref[key] for key in ("task_id", "prompt_sha256", "group")):
                raise ValueError("Changed prompt")
            if row["answers"][programs[row["group"]]["candidate_sha256"]] != ref["status"]:
                raise ValueError("Different deployment outcome for the chosen program")
        result[panel] = outcomes(programs, observed["records"])
        result["early_stop"][panel] = success(plans, observed["records"])
        combined.extend(observed["records"])
    result["combined"] = outcomes(programs, combined)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    sys.stdout.write(json.dumps(inspect(p.parse_args().folder), indent=2) + "\n")
