"""Turn teacher conversations or scored-policy rollouts into the two Halo training formats."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from groundcheck import GroundCheckItem, build_messages, load_jsonl, save_jsonl, verify_prediction

CLOSED_THOUGHT = "<think></think>"


def align_sft(row: dict[str, Any]) -> dict[str, Any]:
    """Align the assistant response with the closed thought tag in the SFT masking template."""
    messages = row["messages"]
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("SFT examples must end with an assistant message")
    response = messages[-1]
    if response.get("reasoning_content"):
        raise ValueError("Expected a closed thought channel in SFT data")
    content = CLOSED_THOUGHT + response["content"].removeprefix(CLOSED_THOUGHT)
    return {"messages": [*messages[:-1], {"role": "assistant", "content": content}]}


def build_grpo(row: dict[str, Any]) -> dict[str, Any] | None:
    """Score a complete rollout group in sampling order and discard groups with constant rewards."""
    item = GroundCheckItem.from_dict(row["item"])
    if item.split != "train":
        raise ValueError(f"{item.problem_id} is outside the training split")
    if row["prompt"] != build_messages(item):
        raise ValueError(f"Rollout prompt does not match item {item.problem_id}")
    texts = [completion["content"] for completion in row["completions"]]
    if len(texts) < 2:
        raise ValueError(f"Expected at least two completions for {item.problem_id}")
    rewards = [verify_prediction(text, item).reward for text in texts]
    if len(set(rewards)) == 1:
        return None
    return {
        "prompt": row["prompt"],
        "completions": [[{"role": "assistant", "content": text}] for text in texts],
        "rewards": rewards,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("sft", "grpo"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    rows = load_jsonl(args.source)
    transform = align_sft if args.method == "sft" else build_grpo
    prepared = [record for row in rows if (record := transform(row)) is not None]
    if not prepared:
        raise ValueError("No training data remain after filtering")
    save_jsonl(args.output, prepared)
    counts = {
        "input": len(rows),
        "output": len(prepared),
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    print(json.dumps(counts))  # noqa: T201


if __name__ == "__main__":
    main()
