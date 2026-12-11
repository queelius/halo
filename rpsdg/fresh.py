"""Generate a split after screening against released training tasks.

Run python -m rpsdg.fresh --data PATH/TO/data to reproduce the registry
and audit the earlier seed-999 diagnostic. Salted seeds alone do not prevent
formula reuse. Comparisons here are to the two released training files and
the fixed integral list. The screen is heuristic and also rejects unresolved
near matches. It cannot certify novelty relative to arbitrary pretraining.
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from rpsdg.calculus import generate_calculus_split, load_ood_integrals
from rpsdg.circuits import generate_circuit_split
from rpsdg.holdout import (
    AUDIT,
    arithmetic,
    digest,
    near_matches,
    probe,
    proportional_pairs,
    training_expressions,
    training_questions,
)

REGISTRY = AUDIT.with_name("training_questions.json")
DIAGNOSTIC = AUDIT.with_name("fresh_audit.json")


def extract(data: Path) -> dict:
    _, circuits, formulas, _, hashes = training_questions(data)
    if hashes != json.loads(AUDIT.read_text())["sources"]:
        raise ValueError("Training data do not match the published release")
    return {"sources": hashes, "topologies": sorted(circuits), "integrands": training_expressions(formulas)}


def registry() -> dict:
    record = json.loads(REGISTRY.read_text())
    audit = json.loads(AUDIT.read_text())
    if (
        record["sources"] != audit["sources"]
        or len(set(record["topologies"])) != audit["distinct_training_topologies"]
        or len(set(record["integrands"])) != audit["distinct_training_integrands"]
        or digest(json.dumps(record, sort_keys=True)) != json.loads(DIAGNOSTIC.read_text())["registry_sha256"]
    ):
        raise ValueError("Unexpected training registry")
    return record


@lru_cache(maxsize=1)
def reference(expressions: tuple[str, ...]) -> np.ndarray:
    matrix = np.stack([probe(arithmetic(s)) for s in expressions])
    matrix.setflags(write=False)
    return matrix


def screened(seed: int, count: int, exclude: list[str], prior: tuple[str, ...] = ()) -> list[dict]:
    """Discard normalized complex-ratio matches without consulting any model."""
    if count < 1:
        return []
    base = reference(tuple(exclude))
    if prior:
        base = np.concatenate((base, np.stack([probe(arithmetic(x)) for x in prior])))
    known = np.empty((len(base) + count, *base.shape[1:]))
    known[: len(base)] = base
    result = []
    third = count // 3
    for tier, target in ((3, third), (4, third), (5, count - 2 * third)):
        if not target:
            continue
        accepted = 0
        seen = 0
        for factor in (2, 4, 8):
            pool = generate_calculus_split("fresh", {tier: factor * target + 2}, seed=seed, exclude_ood=True)
            for row in pool[seen:]:
                point = probe(arithmetic(row["integrand_str"]))
                size = len(base) + len(result)
                if len(near_matches(known[:size], point)):
                    continue
                known[size] = point
                # Distinct identifiers from the old, unscreened stream, and
                # across possible changes of the generator or sample count.
                key = digest(row["integrand_str"])[:16]
                result.append(dict(row, problem_id=f"calc_screened_s{seed}_t{tier}_{key}"))
                accepted += 1
                if accepted == target:
                    break
            if accepted == target:
                break
            seen = len(pool)
        if accepted < target:
            raise ValueError(f"Insufficient non-overlapping candidates at tier {tier}")
    return result


def fresh_panels(seeds: list[int], total: int = 120) -> dict[int, list[dict]]:
    """Screen all seeds in the invocation jointly, independent of their order."""
    if total < 1:
        raise ValueError("Need a positive sample count")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct seeds")
    source = registry()
    controls = [r["integrand_str"] for r in load_ood_integrals()]
    n = max(1, total // 2)
    past: list[str] = []
    topologies = set(source["topologies"])
    panels = {}
    for seed in sorted(seeds):
        items = screened(seed, n, source["integrands"] + controls, tuple(past))
        past.extend(r["integrand_str"] for r in items)
        if n < total:
            circuits = generate_circuit_split("fresh", count=max(3, total - n), seed=seed, forbidden_topos=topologies)
            for row in circuits[: total - n]:
                key = row["topology_hash"]
                topologies.add(key)
                items.append(dict(row, problem_id=f"{row['problem_id']}_{key}"))
        if len({x["problem_id"] for x in items}) != total:
            raise ValueError("Missing or duplicate fresh question")
        panels[seed] = items
    return panels


def generate_fresh(seed: int, total: int = 120) -> list[dict]:
    return fresh_panels([seed], total)[seed]


def diagnose(record: dict) -> dict:
    samples = generate_calculus_split("fresh", {3: 20, 4: 20, 5: 20}, seed=999, exclude_ood=True)
    matches = proportional_pairs(record["integrands"], [row["integrand_str"] for row in samples])
    for pair in matches:
        pair["problem_id"] = samples[pair.pop("index")]["problem_id"]
    return {
        "registry_sha256": digest(json.dumps(record, sort_keys=True)),
        "legacy_seed": 999,
        "legacy_integrals": len(samples),
        "legacy_distinct_matched": len({r["problem_id"] for r in matches}),
        "proportional": matches,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="Write new files here instead of comparing with the release")
    args = parser.parse_args()
    record = extract(args.data)
    audit = diagnose(record)
    for path, obj in ((REGISTRY, record), (DIAGNOSTIC, audit)):
        if args.output_dir:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / path.name).write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n")
        elif json.loads(path.read_text()) != obj:
            raise ValueError(f"Changed {path.name}")
    sys.stdout.write(
        f"Seed 999 matched {audit['legacy_distinct_matched']} of {audit['legacy_integrals']} legacy integrals.\n"
    )


if __name__ == "__main__":
    main()
