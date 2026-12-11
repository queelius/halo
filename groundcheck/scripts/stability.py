"""Summarize the paired effect across repeated greedy runs grouped by source host."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import quantiles
from typing import Any

from groundcheck import GroundCheckItem, load_jsonl
from groundcheck.compare import cluster_differences
from groundcheck.scripts.quote_panel import SPLITS


def bootstrap(strata: list[list[tuple[int, int]]], *, draws: int = 25000, seed: int = 20261211) -> dict[str, Any]:
    """Draw primary hosts with replacement within split. Keep all observations of a host together."""
    if not strata or not all(strata) or draws < 2:
        raise ValueError("Empty stratum or too few replicates")
    rng = Random(seed)
    totals = []
    equal_host = []
    for _ in range(draws):
        sampled = [pair for split in strata for pair in rng.choices(split, k=len(split))]
        totals.append(sum(d for n, d in sampled) / sum(n for n, d in sampled))
        equal_host.append(sum(d / n for n, d in sampled) / len(sampled))

    def bounds(values: list[float]) -> list[float]:
        q = quantiles(values, n=40, method="inclusive")
        return [q[0], q[-1]]

    return {
        "draws": draws,
        "seed": seed,
        "item_weighted_95": bounds(totals),
        "host_weighted_95": bounds(equal_host),
    }


def paired_hosts(
    items: list[GroundCheckItem],
    pairs: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]],
    *,
    draws: int = 25000,
) -> dict[str, Any]:
    """Refuse missing responses and repeated hosts across splits. Do not count seeds as new items."""
    keys = {(it.split, it.problem_id): it for it in items}
    if not pairs or not keys or len(keys) != len(items):
        raise ValueError("Expected non-empty, unique questions and paired runs")
    reports = []
    for pair in pairs:
        votes = []
        for rows in pair:
            scores = {(row["split"], row["problem_id"]): row["strict_grounded_ok"] for row in rows}
            if (
                len(scores) != len(rows)
                or scores.keys() != keys.keys()
                or not all(isinstance(v, bool) for v in scores.values())
            ):
                raise ValueError("One score per question required")
            votes.append(scores)
        reports.append(votes)

    result = {}
    for name, single in (("all", False), ("one_excerpt", True)):
        groups = defaultdict(list)
        changes = [0, 0]
        count = 0
        for key, item in keys.items():
            if single and len(item.docs) != 1:
                continue
            count += 1
            outcomes = [(a[key], b[key]) for a, b in reports]
            for i in range(2):
                changes[i] += len({r[i] for r in outcomes}) > 1
            groups[item.split, item.host].extend(b - a for a, b in outcomes)
        by_host = {host: (len(d), sum(d)) for (_, host), d in groups.items()}
        if len(by_host) != len(groups):
            raise ValueError("Expected disjoint primary hosts across splits")
        strata = defaultdict(list)
        for split, host in sorted(groups):
            strata[split].append(by_host[host])
        result[name] = {
            "items": count,
            "pairs": len(pairs),
            "base_unstable_items": changes[0],
            "final_unstable_items": changes[1],
            "clusters": cluster_differences(by_host),
            "bootstrap": bootstrap(list(strata.values()), draws=draws),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base", type=Path, nargs="+", required=True)
    parser.add_argument("--final", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    items = [GroundCheckItem.from_dict(r) for s in SPLITS for r in load_jsonl(args.data / f"{s}.jsonl")]
    pairs = [(load_jsonl(a), load_jsonl(b)) for a, b in zip(args.base, args.final, strict=True)]
    print(json.dumps(paired_hosts(items, pairs), indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
