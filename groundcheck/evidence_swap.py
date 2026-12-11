"""Synthetic counterfactuals with one claim and three word-matched evidence assignments."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from random import Random
from typing import Any

from .schema import VERDICTS, GroundCheckItem, load_jsonl, save_jsonl


class Layout(StrEnum):
    PROSE = "prose"
    TABLE = "table"
    JOIN = "join"
    REPLACEMENT = "replacement"


@dataclass(frozen=True)
class _Excerpt:
    text: str
    anchors: tuple[str, ...] = ()


def _catalog(rng: Random, size: int, prefix: str) -> list[str]:
    return [f"{prefix}-{n}" for n in rng.sample(range(1000, 9999), size)]


def _inventory(keys: list[str], values: list[str], layout: Layout, order: list[int]) -> str:
    if layout == Layout.TABLE:
        lines = ["# Deployment defaults", "| Build | Buffered rows |", "| --- | ---: |"]
        lines.extend(f"| `{keys[i]}` | {values[i]} |" for i in order)
    else:
        lines = ["# Buffer configuration"]
        lines.extend(f"The default buffer for {keys[i]} (rows) is {values[i]}." for i in order)
    return "\n".join(lines)


def _triplet(rng: Random, layout: Layout, serial: int) -> list[GroundCheckItem]:
    size = rng.randint(6, 11)
    keys = _catalog(rng, size, "Plot")
    candidates = [str(v) for v in rng.sample(range(1000, 9999), size)]
    candidates[2] = "unspecified"
    order = rng.sample(range(size), size)
    extra = None
    subject = keys[0]
    when = ""
    if layout == Layout.JOIN:
        aliases = _catalog(rng, size, "Suite")
        subject = aliases[0]
        lines = ["# Application bundles"]
        for i in rng.sample(range(size), size):
            lines.append(f"Bundle {aliases[i]} uses the default settings of {keys[i]}.")
        extra = _Excerpt("\n".join(lines), (subject, keys[0]))
    elif layout == Layout.REPLACEMENT:
        old = rng.sample(candidates, size)
        extra = _Excerpt("Bulletin of 2026-04-06\n" + _inventory(keys, old, layout, rng.sample(range(size), size)))
        when = " as of 2026-06-04"
    reverse = rng.choice((False, True))
    claim = f"The default buffer for {subject}{when} holds {candidates[0]} rows."
    responses = []
    for offset, verdict in enumerate(VERDICTS):
        values = candidates[offset:3] + candidates[:offset] + candidates[3:]
        text = _inventory(keys, values, layout, order)
        if layout == Layout.REPLACEMENT:
            text = "Bulletin of 2026-06-04. This replaces all earlier defaults. No value carries over.\n" + text
        excerpts = [_Excerpt(text, (keys[0], values[0]))]
        if extra:
            excerpts.append(extra)
        if reverse:
            excerpts.reverse()
        indexed = {f"DOC {i}": e for i, e in enumerate(excerpts, 1)}
        anchors = {doc: list(e.anchors) for doc, e in indexed.items() if e.anchors and verdict != "UNVERIFIABLE"}
        responses.append(
            GroundCheckItem(
                problem_id=f"{layout}_{serial:03d}_{offset}",
                split="evidence_swap",
                host="synthetic.invalid",
                url="",
                verdict=verdict,
                claim=claim,
                docs={doc: e.text for doc, e in indexed.items()},
                regime=layout.value,
                gold_doc_ids=list(anchors),
                gold_anchors_by_doc=anchors,
                claimed_value=candidates[0] if verdict == "CONTRADICTED" else "",
                doc_value=values[0] if verdict == "CONTRADICTED" else "",
            )
        )
    return responses


def build_items(*, seed: int = 20261211, per_layout: int = 30) -> list[GroundCheckItem]:
    """Keep each claim fixed and permute three values across entities within one excerpt."""
    if per_layout < 1:
        raise ValueError("At least one triplet per layout is required")
    rng = Random(seed)
    items = [item for layout in Layout for serial in range(per_layout) for item in _triplet(rng, layout, serial)]
    rng.shuffle(items)
    return items


def _counts(triplets: list[list[dict[str, Any]]]) -> dict[str, int]:
    return {
        "claims": len(triplets),
        "all_verdicts": sum(all(row["verdict_ok"] for row in triplet) for triplet in triplets),
        "all_strict": sum(all(row["strict_grounded_ok"] for row in triplet) for triplet in triplets),
    }


def summarize_triplets(items: list[GroundCheckItem], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Count complete triplets, rejecting missing, duplicate or extraneous predictions."""
    lookup = {row["problem_id"]: row for row in predictions}
    if (
        not items
        or len(lookup) != len(predictions)
        or len(items) != len(lookup)
        or {it.problem_id for it in items} != lookup.keys()
    ):
        raise ValueError("Expected exactly one prediction per evidence-swap item")
    groups = defaultdict(list)
    for item in items:
        groups[item.regime, item.claim].append(item)
    strata = defaultdict(list)
    for (regime, claim), group in groups.items():
        if len(group) != len(VERDICTS) or {it.verdict for it in group} != set(VERDICTS):
            raise ValueError(f"Incomplete counterfactual set for {claim}")
        strata[regime].append([lookup[it.problem_id] for it in group])
    return {
        "overall": _counts([triplet for stratum in strata.values() for triplet in stratum]),
        "by_regime": {regime: _counts(triplets) for regime, triplets in sorted(strata.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("/tmp/evidence_swap.jsonl"))
    parser.add_argument(
        "--predictions", type=Path, help="Score the three answers per claim after running the evaluator"
    )
    args = parser.parse_args()
    items = build_items()
    if args.predictions:
        result = summarize_triplets(items, load_jsonl(args.predictions))
        print(json.dumps(result, indent=2))  # noqa: T201
    else:
        save_jsonl(args.dataset, [it.to_dict() for it in items])


if __name__ == "__main__":
    main()
