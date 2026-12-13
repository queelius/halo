"""Expand an accurate quotation to a unique, short source line. No verdict or source changes."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .cascade import valid_citations
from .releases.release_stats import Reply, grade
from .schema import GroundCheckItem, load_jsonl, normalize_ws, parse_json_obj


def expand(content: str, docs: dict[str, str]) -> str:
    """Restore local context from the original source when the matching line is unambiguous."""
    obj = parse_json_obj(content)
    if not obj or str(obj.get("verdict", "")).strip().upper() not in ("SUPPORTED", "CONTRADICTED"):
        return content
    evidence = obj.get("evidence")
    if not isinstance(evidence, list) or not valid_citations(evidence, docs):
        return content
    changed = False
    for citation in evidence:
        source = docs[citation["doc_id"].strip()]
        phrase = normalize_ws(citation["quote"])
        lines = [line.strip() for line in source.splitlines() if phrase in normalize_ws(line)]
        if len(lines) != 1:
            continue
        full = lines[0]
        if len(full) <= 320 and phrase != normalize_ws(full):
            citation["quote"] = full
            changed = True
    return json.dumps(obj, ensure_ascii=False) if changed else content


def audit(items: list[GroundCheckItem], predictions: list[dict], *, releases: bool = False) -> dict[str, int]:
    """Score one full prediction file. Preserve malformed answers as failures."""

    def identity(row: dict) -> tuple[str, str]:
        return ("", row["id"]) if releases else (row["split"], row["problem_id"])

    indexed = {identity(row): row for row in predictions}
    keys = [("" if releases else x.split, x.problem_id) for x in items]
    if set(keys) != indexed.keys() or len(keys) != len(indexed) or len(predictions) != len(indexed):
        raise ValueError("Expected one response per problem")
    counts: Counter[str] = Counter()
    for item, key in zip(items, keys, strict=True):
        row = indexed[key]
        if row["finish_reason"] not in ("stop", "length"):
            raise ValueError("Unfinished prediction")
        raw = row["content"]
        result = expand(raw, item.docs)
        a, b = (grade(item, Reply(text, 1, False, row["completion_tokens"], 0, False)) for text in (raw, result))
        if (a.verdict, a.predicts) != (b.verdict, b.predicts):
            raise ValueError("Changed verdict")
        counts["rows"] += 1
        counts["expanded"] += int(raw != result)
        for field in ("strict", "sufficient") if releases else ("strict",):
            left, right = getattr(a, field), getattr(b, field)
            counts["before_" + field] += int(left)
            counts["after_" + field] += int(right)
            counts["gains_" + field] += int(right and not left)
            counts["losses_" + field] += int(left and not right)
        if raw != result:
            before, after = (parse_json_obj(payload) for payload in (raw, result))
            for original, new in zip(before["evidence"], after["evidence"], strict=True):
                if original["quote"] != new["quote"]:
                    counts["lines"] += 1
                    counts["before_chars"] += len(original["quote"])
                    counts["after_chars"] += len(new["quote"])
    return dict(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, nargs="+", required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument(
        "--roles", type=Path, help="Release metadata only. Used for reporting and never shown to expand()."
    )
    args = parser.parse_args()
    items = [GroundCheckItem.from_dict(obj) for f in args.items for obj in load_jsonl(f)]
    rows = load_jsonl(args.predictions)
    if not args.roles:
        print(json.dumps(audit(items, rows)))  # noqa: T201
        return
    metadata = load_jsonl(args.roles)
    role = {x["id"]: x["archive"] for x in metadata}
    if (
        len(role) != len(metadata)
        or set(role.values()) != {"control", "competing"}
        or role.keys() != {x.problem_id for x in items}
    ):
        raise ValueError("Incomplete role information")
    output = {}
    for k in sorted(set(role.values())):
        subset = [x for x in items if role[x.problem_id] == k]
        output[k] = audit(subset, [row for row in rows if role[row["id"]] == k], releases=True)
    print(json.dumps(output))  # noqa: T201


if __name__ == "__main__":
    main()
