"""Prepare a blinded check of citation sufficiency against the pinned prediction archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from groundcheck import GroundCheckItem, load_jsonl, parse_json_obj, save_jsonl, verify_prediction

ARCHIVE_SHA256 = "db0d8edcbbb6b2bae88a7a549fbbb434703d13c6f0d6033ba14c23d1f43f5a75"
SPLITS = ("eval_ood_hosts", "eval_fresh_live")


def archive_runs(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Read only known files from the original seed-42 archive, without unpacking it."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Unexpected prediction archive")
    runs = defaultdict(list)
    with tarfile.open(path) as f:
        for arm, tag in (("base", "arm0_base"), ("sft", "arm1_sft_ckpt75"), ("final", "arm2_grpo_ckpt90")):
            for split in SPLITS:
                for mode in ("think", "nothink"):
                    entry = f.getmember(f"eval_{tag}_{split}_s42.predictions_{mode}.jsonl")
                    if not entry.isfile() or entry.size > 1_000_000:
                        raise ValueError(f"Unexpected archive entry: {entry.name}")
                    with f.extractfile(entry) as src:
                        runs[f"{arm}_{mode}"].extend(json.loads(line) for line in src)
    return dict(runs)


def quote_item(item: GroundCheckItem, content: str) -> GroundCheckItem | None:
    """Represent each valid quotation as an isolated passage. No solver output surrounds the text."""
    if item.verdict == "UNVERIFIABLE" or not verify_prediction(content, item).quote_verbatim_ok:
        return None
    parsed = parse_json_obj(content)
    if parsed is None:
        raise ValueError("Inconsistent parse result")
    passages = {
        f"Passage {i} ({str(entry['doc_id']).strip()})": str(entry["quote"]).strip()
        for i, entry in enumerate(parsed["evidence"], 1)
    }
    key = json.dumps([item.claim, passages], ensure_ascii=False)
    return GroundCheckItem(
        hashlib.sha256(key.encode()).hexdigest(), "quote_only", "", "", item.verdict, item.claim, passages
    )


def quote_inputs(
    items: list[GroundCheckItem], runs: dict[str, list[dict[str, Any]]]
) -> tuple[list[GroundCheckItem], list[dict[str, str]]]:
    by_key = {(it.split, it.problem_id): it for it in items}
    if len(by_key) != len(items):
        raise ValueError("Duplicate item")
    unique = {}
    index = []
    for arm, rows in sorted(runs.items()):
        keys = {(r["split"], r["problem_id"]) for r in rows}
        if len(keys) != len(rows) or keys != by_key.keys():
            raise ValueError(f"Expected one prediction per item for {arm}")
        for row in rows:
            item = by_key[row["split"], row["problem_id"]]
            quoted = quote_item(item, row["content"])
            if quoted is not None:
                unique[quoted.problem_id] = quoted
                index.append(
                    {"arm": arm, "split": item.split, "problem_id": item.problem_id, "quote_key": quoted.problem_id}
                )
    return list(unique.values()), index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="Local directory containing data/ and results/")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    items = [GroundCheckItem.from_dict(r) for s in SPLITS for r in load_jsonl(args.dataset / "data" / f"{s}.jsonl")]
    runs = archive_runs(args.dataset / "results" / "trajectories.tar.gz")
    prompts, index = quote_inputs(items, runs)
    save_jsonl(args.output / "quotes.jsonl", [p.to_dict() for p in prompts])
    save_jsonl(args.output / "quote_index.jsonl", index)


if __name__ == "__main__":
    main()
