"""Check one same-model, same-seed conditional run using anonymized per-question evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from groundcheck import GroundCheckItem, load_jsonl
from groundcheck.compare import paired_counts
from groundcheck.scripts.matched import fingerprint, restore, strip_rows, totals
from groundcheck.scripts.panel_summary import READERS, ordered_votes
from groundcheck.scripts.quote_panel import SPLITS, quote_item


def matched_votes(items: list[GroundCheckItem], rows: list[dict], cache: Path) -> list[bool | None]:
    """Reuse exact logged reader requests only. A missing pair contributes to the upper bound."""
    texts = {(r["split"], r["problem_id"]): r["content"] for r in rows}
    questions = [quote_item(it, texts[it.split, it.problem_id]) for it in items]
    wanted = {q.problem_id: q for q in questions if q is not None}
    votes = []
    for reader in READERS:
        files = load_jsonl(cache / f"review_{reader.split('/')[-1]}.jsonl")
        seen = [r for r in files if r["problem_id"] in wanted]
        keys = [r["problem_id"] for r in seen]
        replies = ordered_votes([wanted[key] for key in keys], seen, reader)
        votes.append(dict(zip(keys, replies, strict=True)))
    return [
        None
        if q is None or any(q.problem_id not in v for v in votes)
        else all(v[q.problem_id] == it.verdict for v in votes)
        for q, it in zip(questions, items, strict=True)
    ]


def reader_range(items: list[GroundCheckItem], rows: list[dict], votes: list[bool | None]) -> dict:
    low = missing = eligible = 0
    for it, r, v in zip(items, rows, votes, strict=True):
        if v is not None and not isinstance(v, bool):
            raise ValueError("Invalid vote")
        if it.verdict != "UNVERIFIABLE":
            eligible += 1
            if r["strict_grounded_ok"]:
                low += v is True
                missing += v is None
    return {"items": eligible, "confirmed": low, "unrated": missing, "upper": low + missing}


def summarize(items: list[GroundCheckItem], saved: dict) -> dict:
    if fingerprint(items) != saved["items_sha256"]:
        raise ValueError("Input ordering mismatch")
    direct, repaired = (restore(items, saved[name]) for name in ("direct", "repair"))
    changes = []
    for a, b in zip(direct, repaired, strict=True):
        if a["verdict_ok"] != b["verdict_ok"] or (b["replaced"] and not b["requested"]):
            raise ValueError("Broken fallback invariant")
        if not b["replaced"] and a["strict_grounded_ok"] != b["strict_grounded_ok"]:
            raise ValueError("Unexpected change to an untouched answer")
        for counter in ("prompt_tokens", "completion_tokens"):
            if b[counter] < a[counter] or not b["requested"] and b[counter] != a[counter]:
                raise ValueError("Unexpected token budget")
        changes.append(b["strict_grounded_ok"] - a["strict_grounded_ok"])
    stats = {"direct": totals(direct), "repair": totals(repaired), "strict_pairs": paired_counts(changes)}
    if "votes" in saved:
        stats["readers"] = {
            label: reader_range(items, rows, saved["votes"][label])
            for label, rows in (("direct", direct), ("repair", repaired))
        }
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--outcomes", type=Path, required=True)
    p.add_argument("--predictions", type=Path, nargs=2, metavar=("DIRECT", "REPAIRED"))
    p.add_argument(
        "--reader-cache", type=Path, help="Optional original quote-only reader completions to match exactly"
    )
    args = p.parse_args()
    if args.reader_cache and not args.predictions:
        p.error("Matching reader requests requires predictions")
    items = [GroundCheckItem.from_dict(r) for s in SPLITS for r in load_jsonl(args.data / f"{s}.jsonl")]
    if args.predictions:
        direct, repair = (strip_rows(items, load_jsonl(path)) for path in args.predictions)
        saved = {"items_sha256": fingerprint(items), "direct": direct, "repair": repair}
        if args.reader_cache:
            saved["votes"] = {
                name: matched_votes(items, load_jsonl(path), args.reader_cache)
                for name, path in zip(("direct", "repair"), args.predictions, strict=True)
            }
        result = summarize(items, saved)
        args.outcomes.write_text(json.dumps(saved, separators=(",", ":")) + "\n")
    else:
        result = summarize(items, json.loads(args.outcomes.read_text()))
    print(json.dumps(result, indent=2, sort_keys=True))  # noqa: T201


if __name__ == "__main__":
    main()
