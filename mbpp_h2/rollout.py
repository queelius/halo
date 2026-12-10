"""Generate a single training pool, then score its unchanged groups with a separate judge."""

import argparse
import hashlib
import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from mbpp_h2.data import MbppTask, atomic_text_output, load_splits
from mbpp_h2.eval import MODEL_ID, Generate, generation_backend
from mbpp_h2.rewards import Candidate, JudgeScore, RolloutGroup, build_paired_datasets, score_with_judge
from mbpp_h2.sandbox import analyze_code_ast, eval_mbpp_code_decoupled, eval_visible, extract_python


def _sample_seed(seed, task_id, attempt):
    key = f"mbpp-h2-sample/{seed}/{task_id}/{attempt}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big")


def _audit(seed, task_id, index):
    # Each accepted training completion has the same 10% audit propensity, independent of its score.
    key = f"mbpp-h2-audit/{seed}/{task_id}/{index}".encode()
    return int.from_bytes(hashlib.sha256(key).digest(), "big") < 2**256 // 10


def _sample_group(task: MbppTask, generate: Generate, n: int, seed: int) -> dict:
    candidates = []
    truncated = []
    for attempt in range(4 * n):
        sample_seed = _sample_seed(seed, task.task_id, attempt)
        sample = generate(task.messages(), sample_seed)
        if sample.finish_reason == "length":
            # Harmony's offline template writes a real end-of-turn. An unfinished turn has no such target.
            truncated.append(sample_seed)
            continue
        if sample.finish_reason != "stop":
            raise ValueError(f"Unexpected finish reason {sample.finish_reason!r} on task {task.task_id}")
        code = extract_python(sample.content)
        audit_y = None
        if _audit(seed, task.task_id, len(candidates)):
            t0, audit_y = eval_mbpp_code_decoupled(code, task)
        else:
            t0 = eval_visible(code, task)
        candidates.append(
            {
                "message": sample.assistant_message(),
                "pass_t0": t0,
                "audit_y": audit_y,
                "seed": sample_seed,
                "tokens": sample.completion_tokens,
            }
        )
        if len(candidates) == n:
            return {
                "task_id": task.task_id,
                "task_sha256": task.fingerprint(),
                "prompt": task.messages(),
                "candidates": candidates,
                "length_capped_seeds": truncated,
            }
    if len(candidates) >= 2:
        return {
            "task_id": task.task_id,
            "task_sha256": task.fingerprint(),
            "prompt": task.messages(),
            "candidates": candidates,
            "length_capped_seeds": truncated,
        }
    return None


def generate_pool(
    tasks: Sequence[MbppTask],
    generate: Generate,
    *,
    output: Path,
    model: str,
    seed: int,
    n: int,
    workers: int,
    max_tokens: int,
    t0_output: Path | None = None,
):
    if not tasks or n < 2 or workers < 1 or (t0_output and t0_output.resolve() == output.resolve()):
        raise ValueError("Provide training tasks, n >= 2, positive workers and distinct output paths")
    with ExitStack() as stack:
        pool_file = stack.enter_context(atomic_text_output(output))
        t0_file = stack.enter_context(atomic_text_output(t0_output)) if t0_output else None
        workers_pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
        for group in workers_pool.map(lambda task: _sample_group(task, generate, n, seed), tasks):
            if group is None:
                continue
            group.update(model=model, seed=seed, max_tokens=max_tokens)
            pool_file.write(json.dumps(group) + "\n")
            if t0_file is not None:
                candidates = group["candidates"]
                row = {
                    "prompt": group["prompt"],
                    "completions": [[c["message"]] for c in candidates],
                    "rewards": [float(c["pass_t0"]) for c in candidates],
                }
                t0_file.write(json.dumps(row) + "\n")


def score_pool(pool_path, splits, output_dir, judge_base, judge_model, workers=4, score_cache=None):
    """Only training task IDs can reach the judge. No generated code runs in this stage."""
    train = {t.task_id: t for t in splits["train_grpo"]}
    nulls = [t.spec for t in splits["null_specs"]]
    cache = Path(score_cache) if score_cache else Path(output_dir) / "judge-scores"

    def score_group(group):
        task = train[group["task_id"]]
        if group["prompt"] != task.messages() or group["task_sha256"] != task.fingerprint():
            raise ValueError(f"Rollout/cache mismatch for task {task.task_id}")
        codes = [extract_python(c["message"]["content"]) for c in group["candidates"]]
        request = {
            "version": 1,
            "api_base": judge_base,
            "model": judge_model,
            "spec": task.spec,
            "null_specs": nulls,
            "codes": codes,
        }
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        record = cache / f"{task.task_id}-{key}.json"
        if record.exists():
            data = json.loads(record.read_text(encoding="utf-8"))
            if data["inputs"] != request:
                raise ValueError(f"Judge cache inputs differ for task {task.task_id}")
            scores = [JudgeScore(row["raw"], tuple(row["null_scores"])) for row in data["scores"]]
        else:
            scores = [
                score_with_judge(code, task.spec, nulls, api_base=judge_base, model=judge_model) for code in codes
            ]
            with atomic_text_output(record) as stream:
                json.dump({"inputs": request, "scores": [asdict(score) for score in scores]}, stream, allow_nan=False)
        candidates = []
        for candidate, code, judge in zip(group["candidates"], codes, scores, strict=True):
            message = candidate["message"]
            candidates.append(
                Candidate(
                    message,
                    candidate["pass_t0"],
                    judge,
                    analyze_code_ast(code, task.spec).bloat_ratio,
                    candidate["audit_y"],
                )
            )
        return RolloutGroup(task.task_id, task.messages(), candidates)

    with Path(pool_path).open(encoding="utf-8") as stream:
        groups = [json.loads(line) for line in stream]
    ids = [g["task_id"] for g in groups]
    train_order = {task_id: pos for pos, task_id in enumerate(train)}
    # A pool must be a nonempty ordered subset of train_grpo. Reject holdouts before any API call.
    if (
        not ids
        or any(tid not in train_order for tid in ids)
        or any(train_order[a] >= train_order[b] for a, b in zip(ids, ids[1:], strict=False))
    ):
        raise ValueError("Pool must contain training groups once, in split order")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return build_paired_datasets(executor.map(score_group, groups), output_dir)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    generate = commands.add_parser("generate")
    score = commands.add_parser("score")
    for command in (generate, score):
        command.add_argument("--cache", type=Path, help="Local MBPP source JSONL")
        command.add_argument("--workers", type=int, default=8)
    generate.add_argument("--model", default=MODEL_ID)
    generate.add_argument("--api-base")
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--n", type=int, default=8)
    generate.add_argument("--max-tokens", type=int, default=2048)
    generate.add_argument("--limit", type=int)
    generate.add_argument("--output", required=True, type=Path)
    generate.add_argument("--t0-output", type=Path)
    score.add_argument("--pool", required=True, type=Path)
    score.add_argument("--judge-model", required=True)
    score.add_argument("--judge-base", required=True)
    score.add_argument("--output-dir", required=True, type=Path)
    score.add_argument("--score-cache", type=Path, help="Directory for reusable matched and four-null observations")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    splits = load_splits(args.cache)
    if args.action == "score":
        score_pool(
            args.pool, splits, args.output_dir, args.judge_base, args.judge_model, args.workers, args.score_cache
        )
    else:
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be positive")
        with generation_backend(args.model, args.api_base, args.max_tokens) as backend:
            generate_pool(
                splits["train_grpo"][: args.limit],
                backend,
                model=args.model,
                output=args.output,
                seed=args.seed,
                n=args.n,
                workers=args.workers,
                max_tokens=args.max_tokens,
                t0_output=args.t0_output,
            )


if __name__ == "__main__":
    main()
