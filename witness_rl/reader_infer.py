"""Batch all four Gemma held-outs and optional reader studies in one isolated vLLM process."""

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict
from itertools import product
from pathlib import Path

import torch
import transformers
import vllm
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from witness_rl import PINNED_REVISIONS, LocalCheckpoint, identity
from witness_rl.eval import TEMPLATE
from witness_rl.reader import CONDITIONS, SEEDS, cases
from witness_rl.reader_stress import CONDITIONS as STRESS_CONDITIONS
from witness_rl.reader_stress import stress_cases
from witness_rl.reader_transfer import CONDITIONS as TRANSFER_CONDITIONS
from witness_rl.reader_transfer import make_pairs
from witness_rl.replication import SAMPLING, replicate

CHUNK = 384


class Generator:
    def __init__(self, model: str | LocalCheckpoint):
        self.checkpoint = model
        self.model, revision = identity(model)
        if isinstance(model, LocalCheckpoint):
            local = str(model.path)
        else:
            local = snapshot_download(
                model, revision=revision, token=False, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model"]
            )
        self.template = TEMPLATE.read_text(encoding="utf-8")
        self.tokenizer = AutoTokenizer.from_pretrained(local)
        settings = {
            "dtype": "bfloat16",
            "moe_backend": "triton",
            "max_model_len": 2048,
            "max_num_seqs": 128,
            "gpu_memory_utilization": 0.90,
            "language_model_only": True,
            "seed": 42,
        }
        self.metadata = {
            "model": self.model,
            "revision": revision,
            "engine": settings,
            "sampling": SAMPLING,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "vllm": vllm.__version__,
            "template_sha256": hashlib.sha256(self.template.encode()).hexdigest(),
            "device": torch.cuda.get_device_name(),
        }
        self.engine = LLM(model=local, **settings)

    def _tokens(self, prompt: str) -> dict:
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            chat_template=self.template,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) + SAMPLING["max_tokens"] > self.metadata["engine"]["max_model_len"]:
            raise ValueError("Insufficient context length")
        return {"prompt_token_ids": ids}

    def generate(self, pairs: list[tuple[str, int]]) -> list[dict]:
        """Require the same input order and one output per request."""
        outputs = []
        for start in range(0, len(pairs), CHUNK):
            chunk = pairs[start : start + CHUNK]
            prompts = [self._tokens(prompt) for prompt, _ in chunk]
            params = [SamplingParams(seed=seed, **SAMPLING) for _, seed in chunk]
            requests = self.engine.generate(prompts, sampling_params=params, use_tqdm=False)
            for prompt, request in zip(prompts, requests, strict=True):
                if list(request.prompt_token_ids) != prompt["prompt_token_ids"]:
                    raise ValueError("Generated output does not match prompt order")
                (result,) = request.outputs
                outputs.append(
                    {"completion": result.text, "tokens": len(result.token_ids), "finish": result.finish_reason}
                )
            sys.stdout.write(f"Generated {len(outputs)}/{len(pairs)}\n")
            sys.stdout.flush()
        return outputs

    def batch(self, pairs: list[tuple[str, int]]) -> list[tuple[str, int]]:
        return [(record["completion"], record["tokens"]) for record in self.generate(pairs)]

    def score_heldout(self) -> dict:
        return {**replicate(self.checkpoint, self.batch), "runtime": self.metadata}

    def score_reader(self, study: str) -> dict:
        if study == "order":
            tasks, conditions = cases(), CONDITIONS
        elif study == "stress":
            tasks, conditions = stress_cases(), STRESS_CONDITIONS
        elif study == "transfer":
            tasks, conditions = make_pairs(), TRANSFER_CONDITIONS
        else:
            raise ValueError(f"Unknown reader study {study!r}")
        keys, pairs = [], []
        for task, variant, seed in product(tasks, conditions, SEEDS):
            prompt = variant.prompt(task)
            keys.append(
                {
                    "index": task.index,
                    **asdict(variant),
                    "seed": seed,
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                }
            )
            pairs.append((prompt, seed))
        rows = [{**key, **row} for key, row in zip(keys, self.generate(pairs), strict=True)]
        return {**self.metadata, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(PINNED_REVISIONS), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--studies",
        nargs="+",
        choices=("heldout", "order", "stress", "transfer"),
        default=["heldout", "order", "stress"],
    )
    args = parser.parse_args()
    if args.output_dir.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("--output-dir must be outside the repository")
    args.output_dir.mkdir(exist_ok=True, parents=True)
    paths = {study: args.output_dir / f"{study}.json" for study in args.studies}
    if len(paths) != len(args.studies) or any(
        path.exists() for path in (*paths.values(), args.output_dir / "timing.json")
    ):
        raise FileExistsError("Use a fresh output for each study")
    begin = time.monotonic()
    generator = Generator(args.model)
    times = {"init_seconds": time.monotonic() - begin, "chunk_size": CHUNK}
    for study, path in paths.items():
        started = time.monotonic()
        report = generator.score_heldout() if study == "heldout" else generator.score_reader(study)
        staging = path.with_suffix(".tmp")
        staging.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(staging, path)
        times[f"{study}_seconds"] = time.monotonic() - started
        if study == "heldout":
            sys.stdout.write(json.dumps(report["by_split"], allow_nan=False) + "\n")
        sys.stdout.write(f"Finished {study} at {path}\n")
        sys.stdout.flush()
    with (args.output_dir / "timing.json").open("x") as stream:
        json.dump(times, stream, indent=2)


if __name__ == "__main__":
    main()
