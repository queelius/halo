"""Keep the direct answer. Request passage IDs only when its citations fail an observable check."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .eval import CHAMPION_MODEL, DEFAULT_HF_DATASET, _call_chat_completion, _load_items
from .prompts import build_messages
from .reference_eval import predict
from .schema import GroundCheckItem, load_jsonl, normalize_ws, parse_json_obj, save_jsonl
from .verifier import aggregate_results, verify_prediction


def valid_citations(evidence: list[Any], docs: dict[str, str]) -> bool:
    """Only checks observable to a caller. The solver prompt asks for 20 to 320 characters."""
    if not 1 <= len(evidence) <= 3:
        return False
    for entry in evidence:
        if not isinstance(entry, dict):
            return False
        doc, quote = entry.get("doc_id"), entry.get("quote")
        if not isinstance(doc, str) or not isinstance(quote, str):
            return False
        normalized = normalize_ws(quote)
        if not 20 <= len(normalized) <= 320 or normalized not in normalize_ws(docs.get(doc.strip(), "")):
            return False
    return True


def repair(content: str, docs: dict[str, str], select: Callable[[], str]) -> str:
    """The second response can supply citations only. Keep the first verdict and explanation."""
    direct = parse_json_obj(content)
    if not direct or not isinstance(direct.get("evidence"), list):
        return content
    verdict = str(direct.get("verdict") or "").strip().upper()
    if verdict not in ("SUPPORTED", "CONTRADICTED") or valid_citations(direct["evidence"], docs):
        return content
    new = parse_json_obj(select())
    if not new or str(new.get("verdict") or "").strip().upper() != verdict:
        return content
    if not isinstance(new.get("evidence"), list) or not valid_citations(new["evidence"], docs):
        return content
    direct["evidence"] = new["evidence"]
    return json.dumps(direct, ensure_ascii=False)


def combine(item: GroundCheckItem, direct: dict[str, Any], selector: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    used = []

    def request() -> str:
        row = selector()
        if row["finish_reason"] not in ("stop", "length"):
            raise ValueError("Selector request incomplete")
        used.append(row)
        return row["content"]

    if direct["finish_reason"] not in ("stop", "length"):
        raise ValueError("Direct request incomplete")
    text = repair(direct["content"], item.docs, request)
    grade = verify_prediction(text, item)
    original = verify_prediction(direct["content"], item)
    if (grade.verdict_ok, grade.pred_verdict) != (original.verdict_ok, original.pred_verdict):
        raise ValueError("Verdict changed")
    replies = [direct, *used]
    return {
        "problem_id": item.problem_id,
        "split": item.split,
        "host": item.host,
        "regime": item.regime,
        "gold_verdict": item.verdict,
        "content": text,
        "requested": bool(used),
        "replaced": text != direct["content"],
        "finish_reason": "length" if any(r["finish_reason"] == "length" for r in replies) else "stop",
        "completion_tokens": sum(r["completion_tokens"] for r in replies),
        "prompt_tokens": sum(r["prompt_tokens"] for r in replies),
        **grade.to_dict(),
    }


def replay(items: list[GroundCheckItem], direct: list[dict], selected: list[dict]) -> list[dict]:
    """Replay a conditional request from separately generated responses, aligning by split and ID."""
    indexes = []
    keys = {(it.split, it.problem_id) for it in items}
    for records in (direct, selected):
        index = {(r["split"], r["problem_id"]): r for r in records}
        if set(index) != keys or len(items) != len(records) or len(index) != len(records):
            raise ValueError("Expected one response per item")
        indexes.append(index)
    results = []
    for item in items:
        key = (item.split, item.problem_id)
        results.append(combine(item, indexes[0][key], lambda k=key: indexes[1][k]))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--api-base", help="Existing OpenAI-compatible vLLM server")
    group.add_argument(
        "--replay", nargs=2, type=Path, metavar=("DIRECT", "RENDERED"), help="Saved JSONL files, one seed"
    )
    parser.add_argument("--dataset", help="Local input. Defaults to the two public web splits.")
    parser.add_argument("--model", default=CHAMPION_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    items = _load_items(dataset_path=args.dataset, hf_dataset=DEFAULT_HF_DATASET, split="all")
    if args.replay:
        rows = replay(items, load_jsonl(args.replay[0]), load_jsonl(args.replay[1]))
    else:

        def one(item: GroundCheckItem) -> dict[str, Any]:
            first = _call_chat_completion(
                args.api_base,
                args.model,
                build_messages(item),
                max_tokens=1024,
                temperature=0.0,
                seed=args.seed,
                enable_thinking=False,
            )
            return combine(
                item,
                first,
                lambda: predict(
                    item.claim, item.docs, api_base=args.api_base, model=args.model, seed=args.seed, reverse=False
                ),
            )

        with ThreadPoolExecutor(max_workers=16) as pool:
            rows = list(pool.map(one, items))
    save_jsonl(args.output, rows)
    report = aggregate_results(rows)
    report.update(requested=sum(r["requested"] for r in rows), replaced=sum(r["replaced"] for r in rows))
    print(json.dumps(report, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
