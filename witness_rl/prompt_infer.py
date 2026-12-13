"""vLLM inference on registered blinded requests only. Run each model in a fresh process."""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import sys
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import monotonic

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from witness_rl import CHECKPOINT_ID, MODEL_ID, PINNED_REVISIONS
from witness_rl.eval import TEMPLATE
from witness_rl.prompt_panel import CHUNK, ENGINE, REQUESTS, SAMPLING, TEMPLATE_DIGEST, TOKEN_DIGEST, registered


def encode(tokenizer, template: str, rows: list[dict]) -> list[dict]:
    inputs = []
    by_text = {}
    for r in rows:
        prompt = r["text"]
        if prompt not in by_text:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                chat_template=template,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = tokenizer.encode(text, add_special_tokens=False)
            if not ids or len(ids) + SAMPLING["max_tokens"] > 2048:
                raise ValueError("Insufficient context")
            by_text[prompt] = ids
        inputs.append({"prompt_token_ids": by_text[prompt]})
    return inputs


def record(x: dict, p: dict, result) -> dict:
    if list(result.prompt_token_ids) != p["prompt_token_ids"]:
        raise ValueError("Record mismatch")
    (sample,) = result.outputs
    if sample.finish_reason not in {"stop", "length"}:
        raise ValueError("Generation error")
    return {
        "id": x["id"],
        "tokens": len(sample.token_ids),
        "completion": sample.text,
        "finish": sample.finish_reason,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", choices=("base", "trained"))
    parser.add_argument("gsm", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    start = monotonic()
    _, rows = registered(args.gsm)
    out = args.output
    if out.resolve().is_relative_to(TEMPLATE.parents[2]):
        raise ValueError("Use scratch outside the checkout")
    out.mkdir(exist_ok=True, parents=True)
    template = TEMPLATE.read_text()
    if sha256(template.encode()).hexdigest() != TEMPLATE_DIGEST:
        raise ValueError("Template mismatch")
    repo = MODEL_ID if args.side == "base" else CHECKPOINT_ID
    info = {"repo": repo, "rev": PINNED_REVISIONS[repo]}
    location = snapshot_download(
        repo, revision=info["rev"], token=False, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model"]
    )
    params = ENGINE
    meta = {
        "side": args.side,
        "request_sha256": REQUESTS,
        "template_sha256": TEMPLATE_DIGEST,
        "device": subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv",
            ],
            text=True,
        ),
        "versions": {k: version(k) for k in ("torch", "vllm", "transformers", "huggingface_hub")},
        "sampling": SAMPLING,
        "engine": params,
    }
    inputs = encode(AutoTokenizer.from_pretrained(location, local_files_only=True), template, rows)
    token_hash = sha256(json.dumps(inputs).encode()).hexdigest()
    if token_hash != TOKEN_DIGEST:
        raise ValueError("Tokenization mismatch")
    meta.update(
        source=info,
        tokens_sha256=token_hash,
        longest=max(len(x["prompt_token_ids"]) for x in inputs),
        prep_seconds=monotonic() - start,
    )
    if args.side == "trained":
        previous = json.loads((out / "base.json").read_text())
        for k in (
            "request_sha256",
            "template_sha256",
            "device",
            "versions",
            "sampling",
            "engine",
            "tokens_sha256",
        ):
            if previous[k] != meta[k]:
                raise ValueError("Unmatched " + k)
    sys.stdout.write(json.dumps(meta) + "\n")
    model = LLM(model=str(location), **params)
    meta["ready_seconds"] = monotonic() - start
    path = out / (args.side + ".jsonl.gz")
    with gzip.open(path, "xt") as file:
        done = 0
        for left in range(0, len(rows), CHUNK):
            prompts = inputs[left : left + CHUNK]
            qs = rows[left : left + CHUNK]
            settings = [SamplingParams(**SAMPLING, seed=q["seed"]) for q in qs]
            results = model.generate(prompts, sampling_params=settings, use_tqdm=False)
            for q, p, r in zip(qs, prompts, results, strict=True):
                file.write(json.dumps(record(q, p, r), ensure_ascii=False) + "\n")
                done += 1
            file.flush()
            sys.stdout.write(f"Generated {done}/{len(rows)}\n")
            sys.stdout.flush()
    meta.update(output_sha256=sha256(path.read_bytes()).hexdigest(), seconds=monotonic() - start)
    (out / (args.side + ".json")).write_text(json.dumps(meta, indent=2) + "\n")
    sys.stdout.write(f"Complete {args.side} in {meta['seconds']:.1f}s\n")


if __name__ == "__main__":
    main()
