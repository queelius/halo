"""Detect same-family questions that ask for the same scalar function at different N.

A matching sequence of 32 positive terms identifies each modular linear sequence
because the difference has state dimension at most 26. For game and congruence
counts, compare the exact, eventually periodic sequence of first differences.

For the fixed sampler the tiling profile and a parity or previous-color bit
give at most eight states. Weighted sums require two polynomial sequences
through degree three and an accumulator. Walks need at most twelve directed
edges after the first step. Coupled recurrences keep three sequences of up to
four terms. Cayley-Hamilton applied to a direct sum of two such maps gives
the stated bound. The divisor-sum coefficients are recovered from N=1,2.
At N=1 that branch is at least two, unlike the coprimality branch.

A collision means that the answer functions coincide at all positive N.
Different functions need not have dissimilar prompts or solution strategies.
"""

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .families import SPLITS, get_split
from .independent_oracle import coupled, solve, tilings, walks, weighted
from .paired import compare, pairs, read_report


def divisors(n):
    return sorted({d for i in range(1, math.isqrt(n) + 1) if n % i == 0 for d in (i, n // i)})


def canonical_period(period, events):
    """Return the smallest repeating period and its event positions indexed from zero."""
    events = set(events)
    for copies in reversed(divisors(math.gcd(period, len(events)))):
        size = period // copies
        shorter = {i % size for i in events}
        if len(shorter) * copies == len(events):
            return size, sorted(shorter)
    raise ValueError("Invalid periodic event set")


def residues(congruences, exclusions):
    stride = math.lcm(*(m for _, _, m in congruences))
    cycle = math.lcm(stride, *(d for _, d in exclusions))
    valid = []
    for start in range(1, stride + 1):
        if any((a * start - b) % m for a, b, m in congruences):
            continue
        for x in range(start, cycle + 1, stride):
            if all(x % d != r for r, d in exclusions):
                valid.append(x - 1)
    return canonical_period(cycle, valid)


def wins(moves, misere):
    longest = max(moves)
    terms = []
    seen = {}
    while True:
        size = len(terms)
        legal = [x for x in moves if x <= size]
        winner = any(not terms[size - x] for x in legal) if legal else misere
        terms.append(int(winner))
        if len(terms) < longest:
            continue
        state = tuple(terms[-longest:])
        if state in seen:
            begin = seen[state]
            break
        seen[state] = len(terms)
    prefix = terms[1:begin]
    tail = terms[begin:]
    period, _ = canonical_period(len(tail), [i for i, v in enumerate(tail) if v])
    tail = tail[:period]
    while prefix and prefix[-1] == tail[-1]:
        prefix.pop()
        tail = [tail[-1], *tail[:-1]]
    return prefix, tail


def canonical(family, data):
    match family:
        case "perturbed_tiling":
            return list(tilings(**data))[1:33]
        case "twisted_walk":
            return list(walks(**data))[1:33]
        case "poly_weighted_sum":
            return list(weighted(**data))[1:33]
        case "high_order_recurrence":
            return list(coupled(**data))[1:33]
        case "nim_period_game":
            return wins(**data)
        case "modular_diophantine":
            return residues(**data)
        case "non_linear_count" if "c1" in data:
            return ["hyperbola", data["c1"], data["c2"]]
        case "non_linear_count":
            return [
                "coprime",
                *residues([(1, data["r"], data["q"])], [(0, p) for p in data["primes"]]),
            ]
        case _:
            raise ValueError(family)


def key(item):
    family, data = item
    payload = [family, canonical(family, data)]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def verify_task(task):
    answer = solve(task.family, task.target_n, task.meta)
    if answer != task.answer:
        raise ValueError(f"Independent oracle disagrees on {task.task_id}")
    return key((task.family, task.meta))


def screen(groups, signatures, reports, selected):
    all_tasks = [task for tasks in groups.values() for task in tasks]
    if len(set(signatures)) != len(all_tasks) or any(t.task_id not in signatures for t in all_tasks):
        raise ValueError("Missing or duplicate tasks")
    train = {task.prompt: task for task in groups["train"]}
    if len(train) != len(groups["train"]):
        raise ValueError("Repeated prompt in the training pool")
    if selected is not None and not set(selected) <= train.keys():
        raise ValueError("Unexpected training prompt")
    source = defaultdict(list)
    for prompt, task in train.items():
        if selected is None or prompt in selected:
            source[signatures[task.task_id]].append(task.task_id)
    if not source:
        raise ValueError("Missing training examples")
    tests = {
        task.task_id: (split, task) for split, tasks in groups.items() if split.startswith("eval_") for task in tasks
    }
    collisions = {}
    for uid, (_, task) in tests.items():
        if task.prompt in train:
            raise ValueError(f"Repeated training prompt {uid}")
        if signatures[uid] in source:
            collisions[uid] = sorted(source[signatures[uid]])
    for report in reports:
        for row in report:
            split, task = tests[row["task_id"]]
            if (
                row["split"] != split
                or row["family"] != task.family
                or row["prompt_sha256"] != hashlib.sha256(task.prompt.encode()).hexdigest()
            ):
                raise ValueError(f"Changed evaluation prompt {task.task_id}")
    paired = pairs(*reports)
    if {p.task_id for p in paired} != tests.keys():
        raise ValueError("Incomplete evaluation reports")
    return {
        "training_rows": sum(map(len, source.values())),
        "test_to_training": collisions,
        "all": compare(paired),
        "without_equivalents": compare([p for p in paired if p.task_id not in collisions]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("trained", type=Path)
    parser.add_argument("--training", type=Path, help="Optional JSONL of examples used in SFT")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    splits = [s for s in SPLITS if s == "train" or s.startswith("eval_")]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        groups = dict(zip(splits, pool.map(get_split, splits), strict=True))
        all_tasks = [task for group in groups.values() for task in group]
        signatures = dict(
            zip((t.task_id for t in all_tasks), pool.map(verify_task, all_tasks, chunksize=5), strict=True)
        )
    reports = [read_report(p)["samples"] for p in (args.baseline, args.trained)]
    result = {"labels_verified": len(signatures), "pool": screen(groups, signatures, reports, None)}
    if args.training is not None:
        rows = [json.loads(line) for line in args.training.read_text().splitlines()]
        prompts = {r["messages"][1]["content"] for r in rows}
        if len(rows) != len(prompts):
            raise ValueError("Duplicate training examples")
        result["selected"] = screen(groups, signatures, reports, prompts)
    sys.stdout.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
