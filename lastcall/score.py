"""Matched action checking. Each score is a one-token choice in the model's native chat format."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from lastcall.metrics import breakdown, pack
from lastcall.probes import direct, permute
from lastcall.task import BASE, CHOICES, REV, Case, fingerprint, load


def tokenize(tok: Any, messages: list[dict]) -> list[int]:
    raw = tok.apply_chat_template(messages, tokenize=False, enable_thinking=False, add_generation_prompt=True)
    return tok.encode(raw, add_special_tokens=False)


def forward(model: Any, tok: Any, queries: list[list[int]], choices: list[str], batch: int) -> list[dict]:

    options = [tok.encode(c, add_special_tokens=False) for c in choices]
    if any(len(ids) != 1 for ids in options) or len({r[0] for r in options}) != len(choices):
        raise ValueError("Choice tokens")
    indices = [x[0] for x in options]
    order = sorted(range(len(queries)), key=lambda i: len(queries[i]))
    answers = {}
    with torch.inference_mode():
        for off in range(0, len(queries), batch):
            ids = order[off : off + batch]
            width = max(len(queries[i]) for i in ids)
            data = torch.full((len(ids), width), tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros_like(data)
            for row, idx in enumerate(ids):
                words = queries[idx]
                data[row, -len(words) :] = torch.tensor(words)
                mask[row, -len(words) :] = 1
            logits = (
                model(
                    input_ids=data.to(model.device),
                    attention_mask=mask.to(model.device),
                    position_ids=(mask.cumsum(-1) - 1).clamp_min(0).to(model.device),
                    use_cache=False,
                    logits_to_keep=1,
                )
                .logits[:, -1, :]
                .float()
            )
            if not torch.isfinite(logits).all().item():
                raise ValueError("Non-finite logit")
            chosen = logits[:, indices].softmax(-1).cpu().tolist()
            actual = logits.argmax(-1).cpu().tolist()
            for i, pr, argmax in zip(ids, chosen, actual, strict=True):
                answers[i] = {
                    "label": choices[max(range(len(pr)), key=lambda j: pr[j])],
                    "pr": pr,
                    "natural": choices[indices.index(argmax)] if argmax in indices else "",
                }
    return [answers[i] for i in range(len(queries))]


def hardware() -> dict:

    return {
        "device": torch.cuda.get_device_name(0),
        "versions": {k: importlib.metadata.version(k) for k in ["torch", "transformers", "peft"]},
    }


def engine(model_path: str, revision: str | None, adapter: str | None = None) -> tuple[Any, Any]:

    tok = AutoTokenizer.from_pretrained(model_path, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    return model.eval(), tok


def evaluate(model: Any, tok: Any, cases: list[Case], training: list[Case], batch: int, variant: str = "main") -> dict:
    alt = variant in {"brief", "scope", "mention", "binary"}
    queries = [
        tokenize(tok, direct(c, k, variant) if alt else c.messages(k, variant=variant)) for c in cases for k in c.keys
    ]
    predictions = forward(model, tok, queries, list(CHOICES), batch)
    rows = pack(cases, predictions, {c.service for c in training}, {f.key for c in training for f in c.fields})
    return {"counts": breakdown(rows), "open": breakdown(rows, "greedy"), "hash": fingerprint(queries), "rows": rows}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=BASE)
    p.add_argument("--revision", default=REV)
    p.add_argument("--adapter")
    p.add_argument("--variant", default="main")
    p.add_argument("--seed", type=int)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    model, tok = engine(a.model, a.revision, a.adapter)
    cases = load(a.data)
    if a.seed is not None:
        cases = [permute(c, a.seed) for c in cases]
    result = evaluate(model, tok, cases, load(a.train), a.batch, a.variant)
    info = {"hardware": hardware(), "variant": a.variant, **result}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(info, allow_nan=False) + "\n")
    sys.stdout.write(json.dumps(info["counts"]) + "\n")


if __name__ == "__main__":
    main()
