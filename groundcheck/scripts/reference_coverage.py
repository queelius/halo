"""Offline reference-only feasibility check. This oracle never runs during model inference."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from groundcheck import GroundCheckItem, load_jsonl, normalize_ws, verify_prediction
from groundcheck.evidence_missing import build_items
from groundcheck.references import Passage, passages, render
from groundcheck.scripts.quote_panel import SPLITS
from groundcheck.verifier import MAX_EVIDENCE_QUOTES


def feasible(item: GroundCheckItem, options: list[Passage]) -> int | None:
    """Can an oracle choosing up to three candidate passages satisfy the frozen verifier?"""
    if item.verdict == "UNVERIFIABLE":
        return 0
    for size in range(len(item.required_docs()), MAX_EVIDENCE_QUOTES + 1):
        for selected in combinations(options, size):
            if set(item.required_docs()) != {p.doc_id for p in selected}:
                continue
            if item.gold_anchors_by_doc:
                found = {
                    d: normalize_ws(" ".join(p.quote for p in selected if p.doc_id == d)).lower()
                    for d in item.required_docs()
                }
                if any(
                    normalize_ws(a).lower() not in found.get(d, "")
                    for d, anchors in item.gold_anchors_by_doc.items()
                    for a in anchors
                ):
                    continue
            response = {
                "answer": "Offline feasibility check.",
                "verdict": item.verdict,
                "evidence": [p.ref for p in selected],
                "conflict_detail": f"claimed: {item.claimed_value} vs documented: {item.doc_value}"
                if item.verdict == "CONTRADICTED"
                else "",
            }
            if verify_prediction(render(json.dumps(response), options), item).strict_grounded_ok:
                return size
    return None


def coverage(items: list[GroundCheckItem]) -> dict:
    sizes = Counter()
    lengths = []
    for item in items:
        options = passages(item.docs)
        lengths.extend(len(p.quote) for p in options)
        n = feasible(item, options)
        sizes[str(n) if n is not None else "infeasible"] += 1
    return {
        "minimum_selected_passages": dict(sizes),
        "items": len(items),
        "require_evidence": len(items) - sizes["0"],
        "admit_evidence": len(items) - sizes["0"] - sizes["infeasible"],
        "passages": len(lengths),
        "min_raw_chars": min(lengths),
        "max_raw_chars": max(lengths),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    items = [GroundCheckItem.from_dict(r) for s in SPLITS for r in load_jsonl(args.data / f"{s}.jsonl")]
    print(json.dumps({"web": coverage(items), "missing": coverage(build_items())}, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
