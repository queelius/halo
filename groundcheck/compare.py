"""Paired GroundCheck diagnostics, leaving the official verifier and model output unchanged."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
from math import comb
from pathlib import Path
from statistics import mean
from typing import Any

from .schema import GroundCheckItem, load_jsonl, normalize_ws, parse_json_obj
from .verifier import verify_prediction


@dataclass(frozen=True)
class Audit:
    verdict: bool
    strict: bool
    invalid: bool
    absent_text: bool
    invalid_but_present: bool
    invalid_structure: bool
    literal_strict: bool
    aligned_strict: bool


def nearest_substring(query: str, source: str) -> tuple[str, int]:
    """Return the contiguous span with minimum edit distance, breaking ties by start then end."""
    # A free starting column prevents charging for characters outside the chosen span.
    cells = [(0, i) for i in range(len(source) + 1)]
    for i, char in enumerate(query, 1):
        previous, cells = cells, [(i, 0)]
        for j, candidate in enumerate(source, 1):
            delete, origin_d = previous[j]
            insert, origin_i = cells[-1]
            replace, origin_r = previous[j - 1]
            cells.append(
                min((delete + 1, origin_d), (insert + 1, origin_i), (replace + (candidate != char), origin_r))
            )
    (distance, start), end = min((cell, j) for j, cell in enumerate(cells))
    return source[start:end], distance


@lru_cache(maxsize=2048)
def repair_quote(quote: str, source: str) -> str:
    """Align a nonmatching normalized quote given only its cited source and the quote itself."""
    if quote in source:
        return quote
    span, distance = nearest_substring(quote, source)
    if list(filter(str.isdigit, span)) != list(filter(str.isdigit, quote)):
        return quote
    return span if 10 * distance <= len(quote) else quote


def audit_prediction(item: GroundCheckItem, row: dict[str, Any]) -> Audit:
    """Regrade one completion, distinguishing non-matching text from length and attribution failures."""
    if row["finish_reason"] not in ("stop", "length"):
        raise ValueError(f"Incomplete response for {item.problem_id}")
    result = verify_prediction(row["content"], item)
    for key, value in result.to_dict().items():
        if key in row and row[key] != value:
            raise ValueError(f"Archived {key} disagrees for {(item.split, item.problem_id)}")
    parsed = parse_json_obj(row["content"]) if result.parse_ok else None
    absent = False
    nonempty = True
    literal = result.strict_grounded_ok
    aligned = result.strict_grounded_ok
    if parsed is not None:
        docs = {k: normalize_ws(doc) for k, doc in item.docs.items()}
        for citation in parsed["evidence"]:
            if not isinstance(citation, dict) or not isinstance(citation.get("quote"), str):
                literal = False
                nonempty = False
                continue
            raw = citation["quote"]
            doc_id = str(citation.get("doc_id") or "")
            normalized = normalize_ws(raw)
            nonempty &= bool(normalized)
            literal &= bool(raw) and raw in item.docs.get(doc_id, "")
            if normalized and all(normalized not in doc for doc in docs.values()):
                absent = True
            if doc_id in docs and normalized not in docs[doc_id]:
                citation["quote"] = repair_quote(normalized, docs[doc_id])
        if result.fabricated_quote:
            aligned = verify_prediction(json.dumps(parsed), item).strict_grounded_ok
    return Audit(
        verdict=result.verdict_ok,
        strict=result.strict_grounded_ok,
        invalid=result.fabricated_quote,
        absent_text=absent,
        invalid_but_present=result.fabricated_quote and nonempty and not absent,
        invalid_structure=not result.parse_ok,
        literal_strict=literal,
        aligned_strict=aligned,
    )


def cluster_differences(groups: dict[str, tuple[int, int]]) -> dict[str, Any]:
    """Summarize (size, net wins) per source with an exact two-sided source sign-flip test."""
    if not groups or any(n <= 0 or abs(net) > n for n, net in groups.values()):
        raise ValueError("Expected non-empty groups with feasible counts")
    total = sum(n for n, _ in groups.values())
    gain = sum(net for _, net in groups.values())
    leave = [(gain - net) / (total - n) for n, net in groups.values() if n < total]
    distribution = Counter({0: 1})
    for _, net in groups.values():
        next_counts = Counter()
        for partial, count in distribution.items():
            next_counts[partial + net] += count
            next_counts[partial - net] += count
        distribution = next_counts
    return {
        "groups": len(groups),
        "positive": sum(net > 0 for _, net in groups.values()),
        "negative": sum(net < 0 for _, net in groups.values()),
        "item_weighted": gain / total,
        "host_weighted": mean(net / n for n, net in groups.values()),
        "leave_one_out": [min(leave), max(leave)] if leave else [],
        "sign_flip_p": sum(n for score, n in distribution.items() if abs(score) >= abs(gain)) / (2 ** len(groups)),
    }


def paired_counts(differences: list[int]) -> dict[str, Any]:
    """Count discordances for right minus left values and compute exact, two-sided McNemar p."""
    wins = differences.count(1)
    losses = differences.count(-1)
    n = wins + losses
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / (2**n))
    return {"wins": wins, "losses": losses, "exact_p": p}


def _index_predictions(items: list[GroundCheckItem], rows: list[dict[str, Any]]) -> list[Audit]:
    predictions = {(row["split"], row["problem_id"]): row for row in rows}
    keys = [(item.split, item.problem_id) for item in items]
    if not items or len(predictions) != len(rows) or len(items) != len(rows) or predictions.keys() != set(keys):
        raise ValueError("Require a single prediction per (split, problem_id)")
    return [audit_prediction(item, predictions[key]) for item, key in zip(items, keys, strict=True)]


def compare_predictions(
    items: list[GroundCheckItem], left: list[dict[str, Any]], right: list[dict[str, Any]]
) -> dict[str, Any]:
    """Pair every item once and retain the deterministic outcomes from both arms."""
    first, second = (_index_predictions(items, rows) for rows in (left, right))
    records = list(zip(items, first, second, strict=True))
    hosts = defaultdict(list)
    result = {}
    for label, arm in (("left", first), ("right", second)):
        result[label] = {k: sum(getattr(a, k) for a in arm) for k in asdict(arm[0])}
    for item, a, b in records:
        hosts[item.host].append((a, b))
    for key in ("strict", "verdict", "invalid", "absent_text", "literal_strict", "aligned_strict"):
        differences = [getattr(b, key) - getattr(a, key) for _, a, b in records]
        groups = {
            host: (len(pairs), sum(getattr(b, key) - getattr(a, key) for a, b in pairs))
            for host, pairs in hosts.items()
        }
        result[key] = {**paired_counts(differences), "by_primary_host": cluster_differences(groups)}
    common = [b.strict - a.strict for _, a, b in records if a.verdict and b.verdict]
    result["both_verdicts_correct"] = {"n": len(common), **paired_counts(common)}
    result["n"] = len(items)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, nargs="+", required=True)
    parser.add_argument("--left", type=Path, nargs="+", required=True)
    parser.add_argument("--right", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    items = [GroundCheckItem.from_dict(r) for path in args.items for r in load_jsonl(path)]
    left = [r for path in args.left for r in load_jsonl(path)]
    right = [r for path in args.right for r in load_jsonl(path)]
    print(json.dumps(compare_predictions(items, left, right), indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
