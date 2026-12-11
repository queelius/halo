"""Sample matched Gemma completions and write one reusable pool plus the Halo reward datasets."""

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from witness_rl import MODEL_ID, MODEL_REVISION, PLACEMENTS
from witness_rl.data import format_prompt, load_train
from witness_rl.eval import backend
from witness_rl.rewards import build_arms


def collect(
    output_dir: Path, *, n: int, seed: int, limit: int | None, concurrency: int, include_control: bool = False
) -> None:
    if n < 2 or concurrency < 1:
        raise ValueError("GRPO needs at least two samples per prompt and positive concurrency")
    items = load_train()
    if limit is not None:
        if not 1 <= limit <= len(items):
            raise ValueError("limit must be between 1 and the training split size")
        items = items[:limit]
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} already exists. Choose a fresh directory for a new rollout pool.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # transformers samples with a process-wide RNG. Only the vLLM server supports parallel seeded requests.
    workers = concurrency if shutil.which("vllm") else 1
    temperature, max_tokens = 0.7, 512
    requests = (
        (item.id, placement, format_prompt(item, placement), seed + draw)
        for item in items
        for draw in range(n)
        for placement in PLACEMENTS
    )
    with TemporaryDirectory(dir=output_dir.parent) as staging:
        folder = Path(staging) / "datasets"
        pool = Path(staging) / "rollout_pool.jsonl"
        with backend(MODEL_ID, max_tokens=max_tokens, temperature=temperature) as generate:

            def sample(request):
                item_id, placement, prompt, sample_seed = request
                completion, tokens = generate(prompt, sample_seed)
                return {
                    "item_id": item_id,
                    "placement": placement,
                    "seed": sample_seed,
                    "prompt": prompt,
                    "model": MODEL_ID,
                    "model_revision": MODEL_REVISION,
                    "completion": completion,
                    "completion_tokens": tokens,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }

            with (
                ThreadPoolExecutor(max_workers=workers) as executor,
                pool.open("w", encoding="utf-8") as out,
            ):
                for row in executor.map(sample, requests):
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
        with pool.open(encoding="utf-8") as stream:
            build_arms((json.loads(line) for line in stream), items, folder, include_control=include_control)
        pool.rename(folder / pool.name)
        folder.rename(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/gemma_outputs/datasets"))
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--with-format-control", action="store_true", help="Also save the matched grammar-only arm")
    args = parser.parse_args()
    collect(
        args.output_dir,
        n=args.n,
        seed=args.seed,
        limit=args.limit,
        concurrency=args.concurrency,
        include_control=args.with_format_control,
    )


if __name__ == "__main__":
    main()
