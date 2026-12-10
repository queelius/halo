"""Score generated Python on the pilot or the held-out Paper B splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harmony_mirage.families import get_split  # noqa: E402
from harmony_mirage.inference import (  # noqa: E402
    MAX_MODEL_LEN,
    MAX_TOKENS,
    MODEL_ID,
    MODEL_REVISION,
    TEMPERATURE,
    TOP_P,
    Generate,
    generation_backend,
)
from harmony_mirage.sandbox import score  # noqa: E402

EVAL_SPLITS = ("eval_id", "eval_ood_family", "eval_fresh")


@dataclass(frozen=True)
class Observation:
    split: str
    family: str
    task_id: str
    prompt_sha256: str
    seed: int
    exact: bool
    syntax_ok: bool
    finish_reason: str
    thinking_tokens: int
    completion_tokens: int
    nonempty_thinking: bool


def _summarize(rows: Sequence[Observation]) -> dict:
    return {
        "n": len(rows),
        "n_tasks": len({r.task_id for r in rows}),
        "exact_acc": mean(r.exact for r in rows),
        "syntax_ok_rate": mean(r.syntax_ok for r in rows),
        "truncation_rate": mean(r.finish_reason == "length" for r in rows),
        "avg_thinking_tokens": mean(r.thinking_tokens for r in rows),
        "avg_completion_tokens": mean(r.completion_tokens for r in rows),
        "nonempty_thinking_rate": mean(r.nonempty_thinking for r in rows),
    }


def evaluate(splits: dict, seeds: Sequence[int], generate: Generate, workers: int = 4) -> dict:
    def sample(item) -> Observation:
        name, task, seed = item
        result = generate(task.messages, seed)
        verdict = score(result.content, task.answer)
        return Observation(
            name,
            task.family,
            task.task_id,
            hashlib.sha256(task.prompt.encode()).hexdigest(),
            seed,
            verdict.exact,
            verdict.syntax_ok,
            result.finish_reason,
            result.thinking_tokens,
            result.completion_tokens,
            bool(result.thinking.strip()),
        )

    by_split, by_family = defaultdict(list), defaultdict(list)
    jobs = ((name, task, seed) for name, tasks in splits.items() for task in tasks for seed in seeds)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(sample, jobs):
            by_split[row.split].append(row)
            by_family[row.family].append(row)
    if set(by_split) != set(splits):
        raise ValueError("Each requested split needs at least one task and seed")
    return {
        "by_split": {k: _summarize(rows) for k, rows in by_split.items()},
        "by_family": {k: _summarize(rows) for k, rows in by_family.items()},
        "samples": [asdict(row) for rows in by_split.values() for row in rows],
    }


def _seeds(value: str) -> list[int]:
    seeds = [int(part) for part in value.split(",")]
    if len(set(seeds)) != len(seeds) or any(s < 0 or s >= 2**63 for s in seeds):
        raise argparse.ArgumentTypeError("Supply distinct seeds from 0 through 2**63-1")
    return seeds


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--api-base", help="Existing pinned vLLM server URL ending in /v1")
    parser.add_argument("--backend", choices=("auto", "vllm", "transformers"), default="auto")
    parser.add_argument(
        "--split",
        choices=("pilot", *EVAL_SPLITS, "all"),
        default="all",
        help="all scores the three held-out evaluation splits; pilot runs separately",
    )
    parser.add_argument("--seeds", type=_seeds, default="42,137,2026")
    parser.add_argument("--output", type=Path, default=Path("/tmp/harmony_mirage_eval.json"))
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    names = EVAL_SPLITS if args.split == "all" else (args.split,)
    splits = {name: get_split(name) for name in names}
    with generation_backend(args.model, args.api_base, args.max_tokens, args.backend) as generate:
        report = evaluate(splits, args.seeds, generate, args.workers)
    report.update(
        model=args.model,
        revision=MODEL_REVISION if args.model == MODEL_ID else None,
        seeds=args.seeds,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_tokens=args.max_tokens,
        max_model_len=MAX_MODEL_LEN,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=args.output.parent, delete=False) as stream:
        tmp_path = Path(stream.name)
        try:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            tmp_path.replace(args.output)
        finally:
            tmp_path.unlink(missing_ok=True)
    sys.stdout.write(json.dumps({"by_split": report["by_split"], "by_family": report["by_family"]}, indent=2) + "\n")


if __name__ == "__main__":
    main()
