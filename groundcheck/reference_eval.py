"""Score an optional passage-selection policy with the original GroundCheck verifier."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .eval import (
    CHAMPION_MODEL,
    DEFAULT_HF_DATASET,
    MODE_PRESETS,
    _call_chat_completion,
    _find_free_port,
    _launch_vllm_server,
    _load_items,
    _wait_vllm_healthy,
    resolve_model_revision,
)
from .references import messages, passages, render
from .schema import GroundCheckItem, save_jsonl
from .verifier import aggregate_results, verify_prediction


def predict(
    claim: str, docs: dict[str, str], *, api_base: str, model: str, seed: int, reverse: bool
) -> dict[str, Any]:
    """The request and renderer have access only to the claim and the source text."""
    options = passages(docs)
    request = messages(claim, options, reverse=reverse)
    preset = MODE_PRESETS["nothink"]
    reply = _call_chat_completion(
        api_base,
        model,
        request,
        max_tokens=preset["max_tokens"],
        temperature=0.0,
        seed=seed,
        enable_thinking=preset["enable_thinking"],
    )
    if reply["finish_reason"] not in ("stop", "length"):
        raise ValueError("Incomplete reference response")
    raw = reply["content"]
    rendered = render(raw, options)
    return {**reply, "raw_content": raw, "content": rendered or "", "unresolved": rendered is None}


def evaluate(
    items: list[GroundCheckItem], *, api_base: str, model: str, seed: int, reverse: bool, concurrency: int
) -> list[dict[str, Any]]:
    def one(item: GroundCheckItem) -> dict[str, Any]:
        response = predict(item.claim, item.docs, api_base=api_base, model=model, seed=seed, reverse=reverse)
        graded = verify_prediction(response["content"], item)
        return {
            "split": item.split,
            "problem_id": item.problem_id,
            "host": item.host,
            "regime": item.regime,
            "gold_verdict": item.verdict,
            **response,
            **graded.to_dict(),
        }

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(one, items))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--api-base", default="", help="An existing OpenAI-compatible server. Otherwise start vLLM locally."
    )
    parser.add_argument("--model", default=CHAMPION_MODEL)
    parser.add_argument("--revision", default="")
    parser.add_argument("--dataset", help="Local file. Defaults to both pinned public web splits.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument(
        "--reverse",
        action="store_true",
        help="Reverse passage presentation inside each source while keeping IDs fixed",
    )
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-predictions", type=Path, help="Write raw and rendered outputs, tagged by seed.")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Repeated seeds")
    items = _load_items(dataset_path=args.dataset, hf_dataset=DEFAULT_HF_DATASET, split="all")
    server = None
    try:
        api_base = args.api_base
        if not api_base:
            port = _find_free_port()
            server = _launch_vllm_server(
                args.model, revision=resolve_model_revision(args.model, args.revision), port=port
            )
            _wait_vllm_healthy(port, server)
            api_base = f"http://127.0.0.1:{port}/v1"
        results = {}
        for seed in args.seeds:
            rows = evaluate(
                items,
                api_base=api_base,
                model=args.model,
                seed=seed,
                reverse=args.reverse,
                concurrency=args.concurrency,
            )
            if args.save_predictions:
                p = args.save_predictions
                save_jsonl(p.with_name(f"{p.stem}_s{seed}.jsonl"), rows)
            results[str(seed)] = {**aggregate_results(rows), "unresolved": sum(row["unresolved"] for row in rows)}
        report = {"model": args.model, "reverse": args.reverse, "per_seed": results}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))  # noqa: T201
    finally:
        if server is not None:
            server.terminate()
            server.wait(timeout=60)


if __name__ == "__main__":
    main()
