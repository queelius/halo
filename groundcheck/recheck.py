"""A fixed prompt intervention over the same API, greedy settings and official verifier."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .eval import DEFAULT_HF_DATASET, MODE_PRESETS, _call_chat_completion, _load_items
from .prompts import build_messages
from .schema import GroundCheckItem, save_jsonl
from .verifier import aggregate_results, verify_prediction

CHECKLIST = """Before writing JSON, silently check the exact entity, property, units, date and applicable source version.
Follow references between documents. A value for a different entity or property is insufficient.
Missing or unspecified information is UNVERIFIABLE. Use CONTRADICTED only for an incompatible fact.
Copy complete contiguous source lines where possible, including Markdown punctuation such as table bars and backticks.
If a quotation is too short, include adjacent source text. Keep each quotation within 20 to 320 characters."""


def messages(item: GroundCheckItem) -> list[dict[str, str]]:
    prompt = build_messages(item)
    prompt[0]["content"] += "\n\n" + CHECKLIST
    return prompt


def score_one(item: GroundCheckItem, *, api_base: str, model: str, seed: int) -> dict[str, Any]:
    preset = MODE_PRESETS["nothink"]
    reply = _call_chat_completion(
        api_base,
        model,
        messages(item),
        max_tokens=preset["max_tokens"],
        temperature=0.0,
        seed=seed,
        enable_thinking=preset["enable_thinking"],
    )
    if reply["finish_reason"] not in ("stop", "length"):
        raise ValueError("Incomplete completion")
    graded = verify_prediction(reply["content"], item)
    return {
        "problem_id": item.problem_id,
        "split": item.split,
        "host": item.host,
        "regime": item.regime,
        "gold_verdict": item.verdict,
        **reply,
        **graded.to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", help="Defaults to both pinned web splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--save-predictions", required=True, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    items = _load_items(dataset_path=args.dataset, hf_dataset=DEFAULT_HF_DATASET, split="all")

    def score(item: GroundCheckItem) -> dict[str, Any]:
        return score_one(item, api_base=args.api_base, model=args.model, seed=args.seed)

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        records = list(pool.map(score, items))
    save_jsonl(args.save_predictions, records)
    summary = aggregate_results(records)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
