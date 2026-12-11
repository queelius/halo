"""A deployment control that restores source-line formatting without consulting the reference answer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from groundcheck import load_jsonl, normalize_ws, parse_json_obj, save_jsonl
from groundcheck.verifier import MAX_QUOTE_CHARS, MIN_QUOTE_CHARS


def _visible(line: str) -> str:
    """Ignore balanced inline code delimiters and the outer pipes of a table row."""
    text = normalize_ws(line)
    if text.startswith("|") and text.endswith("|") and "|" in text[1:-1]:
        text = text[1:-1].strip()
    if text.count("`") % 2 == 0 and "``" not in text:
        text = text.replace("`", "")
    return text


def restore(quote: str, source: str) -> str:
    """Copy a single complete line only when it matches the entire displayed text of the quote."""
    normalized = normalize_ws(quote)
    if not normalized or (
        MIN_QUOTE_CHARS <= len(normalized) <= MAX_QUOTE_CHARS and normalized in normalize_ws(source)
    ):
        return quote
    text = _visible(quote)
    if not text:
        return quote
    candidates = [line for line in source.splitlines() if _visible(line) == text]
    if len(candidates) == 1 and MIN_QUOTE_CHARS <= len(normalize_ws(candidates[0])) <= 320:
        return candidates[0]
    return quote


def restore_quotes(content: str, docs: dict[str, str]) -> str:
    """Keep the verdict, explanation and document identities fixed."""
    parsed = parse_json_obj(content)
    if parsed is None or not isinstance(parsed.get("evidence"), list):
        return content
    changed = False
    for entry in parsed["evidence"]:
        if not isinstance(entry, dict):
            continue
        doc_id, quote = entry.get("doc_id"), entry.get("quote")
        if isinstance(doc_id, str) and doc_id in docs and isinstance(quote, str):
            entry["quote"] = restore(quote, docs[doc_id])
            changed |= entry["quote"] != quote
    return json.dumps(parsed, ensure_ascii=False) if changed else content


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, nargs="+", required=True)
    parser.add_argument("--predictions", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    items = [r for p in args.items for r in load_jsonl(p)]
    docs = {(r["split"], r["problem_id"]): r["docs"] for r in items}
    rows = [r for p in args.predictions for r in load_jsonl(p)]
    if (
        len(items) != len(docs)
        or len(rows) != len(docs)
        or {(r["split"], r["problem_id"]) for r in rows} != docs.keys()
    ):
        raise ValueError("Expected one reply per question")
    out = []
    for row in rows:
        key = row["split"], row["problem_id"]
        out.append(
            {
                "split": key[0],
                "problem_id": key[1],
                "finish_reason": row["finish_reason"],
                "content": restore_quotes(row["content"], docs[key]),
            }
        )
    save_jsonl(args.output, out)


if __name__ == "__main__":
    main()
