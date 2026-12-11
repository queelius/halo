"""Report blinded sensitivity checks from per-item votes. No API calls or edits to scores."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from groundcheck import VERDICTS, GroundCheckItem, load_jsonl, verify_prediction
from groundcheck.compare import paired_counts
from groundcheck.scripts.label_check import build_request, parse_label
from groundcheck.scripts.quote_panel import SPLITS, archive_runs, quote_inputs

READERS = ("openai/gpt-oss-120b", "deepseek-ai/DeepSeek-V4.1-Flash-1017")
Label = str | None
Votes = dict[str, dict[str, list[Label]]]


def ordered_votes(items: list[GroundCheckItem], responses: list[dict[str, Any]], model: str) -> list[Label]:
    """Check individual request identities before stripping output to categories in dataset order."""
    rows = {(r["split"], r["problem_id"]): r for r in responses}
    if len(rows) != len(responses) or len(items) != len(rows):
        raise ValueError("Expected one response per question")
    votes = []
    for item in items:
        row = rows[item.split, item.problem_id]
        payload = json.dumps(build_request(item, model), ensure_ascii=False).encode()
        if row["request_sha256"] != hashlib.sha256(payload).hexdigest():
            raise ValueError("Request identity mismatch")
        if row["model"] != model or row["label"] != parse_label(row["output"]):
            raise ValueError("Mismatched reader output")
        votes.append(row["label"] if row["finish"] == "stop" else None)
    return votes


def _agree(items: list[GroundCheckItem], readers: dict[str, list[Label]]) -> list[bool]:
    if readers.keys() != set(READERS):
        raise ValueError("Expected both readers")
    if any(label is not None and label not in VERDICTS for values in readers.values() for label in values):
        raise ValueError("Unknown vote")
    return [a == b == it.verdict for it, a, b in zip(items, *readers.values(), strict=True)]


def _counts(
    indices: list[int], strict: dict[str, list[bool]], stricter: dict[str, list[bool]] | None = None
) -> dict[str, Any]:
    selected = {"strict": strict}
    if stricter is not None:
        selected["strict_and_quote_agreement"] = stricter
    out = {}
    for key, records in selected.items():
        entry = {arm: sum(values[i] for i in indices) for arm, values in records.items()}
        diffs = [records["final_nothink"][i] - records["base_nothink"][i] for i in indices]
        out[key] = {"passed": entry, "base_to_final": paired_counts(diffs)}
    return {"items": len(indices), **out}


def summarize(items: list[GroundCheckItem], runs: dict[str, list[dict[str, Any]]], votes: Votes) -> dict[str, Any]:
    questions, index = quote_inputs(items, runs)
    agree = _agree(items, votes["full"])
    supported = _agree(questions, votes["quotes"])
    quote_agreement = {q.problem_id: ok for q, ok in zip(questions, supported, strict=True)}
    by_prediction = {(r["arm"], r["split"], r["problem_id"]): quote_agreement[r["quote_key"]] for r in index}
    strict = {}
    with_quotes = {}
    for arm, rows in runs.items():
        content = {(r["split"], r["problem_id"]): r["content"] for r in rows}
        strict[arm] = [verify_prediction(content[it.split, it.problem_id], it).strict_grounded_ok for it in items]
        with_quotes[arm] = [
            passed and by_prediction.get((arm, it.split, it.problem_id), False)
            for it, passed in zip(items, strict[arm], strict=True)
        ]
    full = votes["full"]
    joint = Counter()
    for item, a, b in zip(items, *full.values(), strict=True):
        if a is None or b is None:
            joint["missing_or_invalid"] += 1
        elif a == b:
            joint["both_match" if a == item.verdict else "both_same_other"] += 1
        elif item.verdict in (a, b):
            joint["one_matches"] += 1
        else:
            joint["neither_matches"] += 1
    all_indices = list(range(len(items)))
    evidence = [i for i in all_indices if items[i].verdict != "UNVERIFIABLE"]
    return {
        "both_readers": dict(joint),
        "reference_matches": {
            model: sum(it.verdict == v for it, v in zip(items, values, strict=True)) for model, values in full.items()
        },
        "invalid": {name: {m: vs.count(None) for m, vs in panel.items()} for name, panel in votes.items()},
        "quote_requests": len(questions),
        "valid_quote_sets": len(index),
        "all": _counts(all_indices, strict),
        "full_agreement": _counts([i for i in all_indices if agree[i]], strict),
        "evidence_required": _counts(evidence, strict, with_quotes),
        "evidence_required_both_strict": _counts(
            [i for i in evidence if strict["base_nothink"][i] and strict["final_nothink"][i]], strict, with_quotes
        ),
        "evidence_required_full_agreement": _counts([i for i in evidence if agree[i]], strict, with_quotes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument(
        "--votes", required=True, type=Path, help="Read votes from this path or save newly stripped votes there"
    )
    parser.add_argument("--responses", type=Path, help="Optional directory of completed Nebius requests to strip")
    args = parser.parse_args()
    items = [GroundCheckItem.from_dict(r) for s in SPLITS for r in load_jsonl(args.dataset / "data" / f"{s}.jsonl")]
    runs = archive_runs(args.dataset / "results" / "trajectories.tar.gz")
    if args.responses:
        questions, _ = quote_inputs(items, runs)
        votes = {
            group: {
                m: ordered_votes(rows, load_jsonl(args.responses / f"{name}_{m.split('/')[-1]}.jsonl"), m)
                for m in READERS
            }
            for group, name, rows in (("full", "labels", items), ("quotes", "quotes", questions))
        }
        args.votes.write_text(json.dumps(votes, separators=(",", ":")) + "\n")
    else:
        votes = json.loads(args.votes.read_text())
    print(json.dumps(summarize(items, runs, votes), indent=2, sort_keys=True))  # noqa: T201


if __name__ == "__main__":
    main()
