"""Separate boxed-letter compliance from answer correctness on the ARC sanity subset."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from groundcheck import load_jsonl


@dataclass(frozen=True)
class Answer:
    choice: str
    boxed: bool


def extract(content: str) -> Answer:
    """Accept only the exact formats observed, failing on ambiguity rather than inferring a choice."""
    text = content.strip()
    letters = ("A", "B", "C", "D")
    if text in letters:
        return Answer(text, False)
    prefix = "\\boxed{"
    if text.count(prefix) == 1:
        answer, end, _ = text.partition(prefix)[2].partition("}")
        if end and answer in letters:
            return Answer(answer, True)
    raise ValueError("Expected a bare letter or a single boxed letter")


def strip_answers(benchmark: list[dict[str, Any]], predictions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only one answer and one formatting flag per ARC item, in public dataset order."""
    rows = {r["problem_id"]: r for r in predictions if r["category"] == "arc_challenge"}
    keys = [r["problem_id"] for r in benchmark if r["category"] == "arc_challenge"]
    if (
        not keys
        or len(keys) != len(set(keys))
        or set(keys) != rows.keys()
        or len(rows) != sum(r["category"] == "arc_challenge" for r in predictions)
    ):
        raise ValueError("Expected one prediction per ARC question")
    return [asdict(extract(rows[key]["content"])) for key in keys]


def summarize(benchmark: list[dict[str, Any]], answers: list[dict[str, Any]]) -> dict[str, int]:
    gold = [row["gold"]["letter"] for row in benchmark if row["category"] == "arc_challenge"]
    rows = [Answer(**item) for item in answers]
    if not gold or any(a.choice not in ("A", "B", "C", "D") or not isinstance(a.boxed, bool) for a in rows):
        raise ValueError("Unexpected ARC choice")
    correct = [a.choice == target for a, target in zip(rows, gold, strict=True)]
    bare_correct = sum(ok and not a.boxed for a, ok in zip(rows, correct, strict=True))
    return {
        "n": len(rows),
        "boxed": sum(a.boxed for a in rows),
        "boxed_correct": sum(correct) - bare_correct,
        "bare_correct": bare_correct,
        "answer_correct": sum(correct),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--predictions", type=Path)
    group.add_argument("--archive", type=Path)
    args = parser.parse_args()
    benchmark = load_jsonl(args.benchmark)
    if args.predictions:
        counts = summarize(benchmark, strip_answers(benchmark, load_jsonl(args.predictions)))
    else:
        saved = json.loads(args.archive.read_text())
        counts = {arm: summarize(benchmark, answers) for arm, answers in saved.items()}
    print(json.dumps(counts, indent=2, sort_keys=True))  # noqa: T201


if __name__ == "__main__":
    main()
