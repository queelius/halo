"""Harvest verified training rollouts and construct paired Harmony SFT and offline GRPO datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from harmony_mirage.families import get_split
from harmony_mirage.inference import (
    CHAT_TEMPLATE,
    MAX_MODEL_LEN,
    MAX_TOKENS,
    MODEL_ID,
    MODEL_REVISION,
    TEMPERATURE,
    TOP_P,
    generation_backend,
)
from harmony_mirage.sandbox import score

TEACHER_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast"
NEBIUS_BASE = "https://api.tokenfactory.nebius.com/v1"
SELF_ROLLOUTS = 4
SFT_MAX_LENGTH = MAX_MODEL_LEN
SFT_ARMS = ("sft_arm1_frontier_code_only", "sft_arm2_self_harmony", "sft_arm3_frontier_harmony")
GRPO_ARM = "grpo_arm4_self_verified"


@dataclass(frozen=True)
class TeacherReply:
    thinking: str
    content: str
    finish_reason: str


def _teacher_chat(messages, seed, *, model, max_tokens):
    request = Request(
        NEBIUS_BASE + "/chat/completions",
        data=json.dumps(
            {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": TEMPERATURE, "seed": seed}
        ).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['NEBIUS_API_KEY']}"},
    )
    for retry in range(6):
        try:
            with urlopen(request, timeout=300) as response:
                body = json.load(response)
            break
        except HTTPError as error:
            if retry == 5 or error.code not in (408, 429, 500, 502, 503, 504, 520, 522, 524, 529):
                raise
        except (URLError, TimeoutError):
            if retry == 5:
                raise
        time.sleep(min(30, 2**retry))
    (choice,) = body["choices"]
    message = choice["message"]
    return TeacherReply(
        message.get("reasoning_content") or message.get("reasoning") or "",
        message.get("content") or "",
        choice["finish_reason"],
    )


def _atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(path)


def _fingerprint(task):
    payload = [task.task_id, task.family, task.messages, task.answer]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


def _seed(task, index, seed):
    key = f"harmony-mirage/{seed}/{task.task_id}/{index}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big") % 2**31


def _train(limit):
    if limit is not None and limit <= 0:
        raise ValueError("--limit must be positive")
    return get_split("train")[:limit]


def _record_path(folder, task):
    # IDs identify tasks in reports; the filename has no dependency on their syntax.
    return folder / (hashlib.sha256(task.task_id.encode()).hexdigest() + ".json")


def _start_cache(folder, config):
    manifest = folder / "harvest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise ValueError(f"Different harvest settings in {folder}. Choose another cache directory.")
    else:
        _atomic_json(manifest, config)


def _record(folder, task, config):
    path = _record_path(folder, task)
    identity = {"task_sha256": _fingerprint(task), "config": config, "task_id": task.task_id}
    if path.exists():
        record = json.loads(path.read_text())
        if any(record.get(k) != v for k, v in identity.items()):
            raise ValueError(f"Cached task or settings changed for {task.task_id}")
    else:
        record = {**identity, "samples": []}
    return path, record


def _verified_message(reply, answer):
    if not isinstance(reply.content, str) or not isinstance(reply.thinking, str):
        raise ValueError("Expected string response channels")
    exact = bool(score(reply.content, answer).exact)
    message = {"role": "assistant", "thinking": reply.thinking, "content": reply.content}
    eligible = exact and bool(reply.thinking.strip()) and bool(reply.content.strip())
    return exact, message, eligible


def harvest_frontier(
    cache_dir: Path,
    *,
    teacher_model: str = TEACHER_MODEL,
    attempts: int = 2,
    workers: int = 12,
    seed: int = 42,
    limit: int | None = None,
    generate: Callable | None = None,
):
    """Stop at the first verified two-channel teacher solution, saving each completed attempt."""
    if min(attempts, workers) < 1:
        raise ValueError("attempts and workers must be positive")
    folder = cache_dir / "frontier"
    config = {
        "version": 1,
        "api_base": NEBIUS_BASE,
        "model": teacher_model,
        "seed": seed,
        "max_tokens": 8192,
        "temperature": TEMPERATURE,
    }
    # The attempt budget can grow on resume without discarding completed generations.
    _start_cache(folder, config)
    budget_file = folder / "attempts.json"
    if budget_file.exists() and attempts < json.loads(budget_file.read_text()):
        raise ValueError("A resumed teacher harvest can increase its attempt budget. Use a fresh cache to lower it.")
    _atomic_json(budget_file, attempts)
    generate = generate or partial(_teacher_chat, model=teacher_model, max_tokens=config["max_tokens"])

    def harvest(task):
        path, record = _record(folder, task, config)
        for index in range(len(record["samples"]), attempts):
            if record.get("verified_message") is not None:
                break
            sample_seed = _seed(task, index, seed)
            reply = generate(task.messages, sample_seed)
            exact, message, eligible = _verified_message(reply, task.answer)
            record["samples"].append({"seed": sample_seed, "exact": exact, "finish_reason": reply.finish_reason})
            if eligible:
                record["verified_message"] = message
            _atomic_json(path, record)
        return bool(record.get("verified_message"))

    with ThreadPoolExecutor(max_workers=workers) as executor:
        verified = list(executor.map(harvest, _train(limit)))
    return {"tasks": len(verified), "verified": sum(verified)}


def harvest_self(cache_dir: Path, generate: Callable, *, workers: int = 8, seed: int = 42, limit: int | None = None):
    """Cache four independent student draws per task, including zero-reward and length-capped draws."""
    folder = cache_dir / "self"
    config = {
        "version": 1,
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "seed": seed,
        "n": SELF_ROLLOUTS,
        "template_sha256": hashlib.sha256(CHAT_TEMPLATE.read_bytes()).hexdigest(),
    }
    _start_cache(folder, config)

    def harvest(task):
        path, record = _record(folder, task, config)
        for index in range(len(record["samples"]), SELF_ROLLOUTS):
            sample_seed = _seed(task, index, seed)
            reply = generate(task.messages, sample_seed)
            if reply.finish_reason not in {"stop", "length"} or not reply.raw_completion:
                raise ValueError(f"Missing generated Harmony text or unexpected finish reason for {task.task_id}")
            exact, message, eligible = _verified_message(reply, task.answer)
            record["samples"].append(
                {
                    "seed": sample_seed,
                    "finish_reason": reply.finish_reason,
                    "message": message,
                    "raw_completion": reply.raw_completion,
                    "served_prompt": reply.prompt_text,
                    "token_ids": list(reply.token_ids),
                    "eligible": eligible,
                    "reward": float(exact),
                }
            )
            _atomic_json(path, record)
        return sum(item["reward"] for item in record["samples"])

    with ThreadPoolExecutor(max_workers=workers) as executor:
        passes = list(executor.map(harvest, _train(limit)))
    return {"tasks": len(passes), "draws": len(passes) * SELF_ROLLOUTS, "passes": int(sum(passes))}


def load_tokenizer():
    from transformers import AutoTokenizer  # noqa: PLC0415 -- only the dataset writer needs the training tokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    tokenizer.chat_template = CHAT_TEMPLATE.read_text()
    return tokenizer


@dataclass(frozen=True)
class TokenCounts:
    row: int
    thinking: int
    content: int


def _counts(tokenizer, messages):
    last = messages[-1]
    return TokenCounts(
        len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, return_dict=False)),
        len(tokenizer.encode(last["thinking"], add_special_tokens=False)),
        len(tokenizer.encode(last["content"], add_special_tokens=False)),
    )


def _eligible(tasks, candidates, sources, tokenizer):
    selected = {source: {} for source in sources}
    exclusions = Counter()
    for task in tasks:
        for source, messages in candidates[task.task_id].items():
            for candidate in messages:
                counts = _counts(tokenizer, [*task.messages, candidate])
                if counts.row <= SFT_MAX_LENGTH:
                    selected[source][task.task_id] = candidate
                    break
            else:
                reason = "over_length" if messages else "no_verified_two_channel_solution"
                exclusions[f"{source}/{reason}"] += 1
    return selected, exclusions


def _matching(tasks, selected):
    groups = defaultdict(list)
    for task in tasks:
        groups[task.family].append(task.task_id)
    common = []
    frontier = []
    student = []
    for ids in groups.values():
        both = [i for i in ids if i in selected["frontier"] and i in selected["self"]]
        common.extend(both)
        # Include all shared tasks first. Fill the remaining quota independently, in stable split order.
        extra_f = [i for i in ids if i in selected["frontier"] and i not in selected["self"]]
        extra_s = [i for i in ids if i in selected["self"] and i not in selected["frontier"]]
        n = min(len(extra_f), len(extra_s))
        frontier.extend(both + extra_f[:n])
        student.extend(both + extra_s[:n])
    all_frontier = [t.task_id for t in tasks if t.task_id in selected["frontier"]]
    all_self = [t.task_id for t in tasks if t.task_id in selected["self"]]
    return {"intersection": (common, common), "stratified": (frontier, student), "full": (all_frontier, all_self)}


def _write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _sft_dataset(folder, arm, ids, tasks, messages, tokenizer):
    rows = []
    sizes = []
    for task_id in ids:
        assistant = messages[task_id].copy()
        if arm == SFT_ARMS[0]:
            assistant["thinking"] = ""
        conversation = [*tasks[task_id].messages, assistant]
        rows.append({"messages": conversation})
        sizes.append(asdict(_counts(tokenizer, conversation)))
    _write_rows(folder / (arm + ".jsonl"), rows)
    return {
        "n": len(ids),
        "by_family": dict(Counter(tasks[i].family for i in ids)),
        "task_ids": ids,
        "tokens_per_row": sizes,
        "total_tokens": {k: sum(s[k] for s in sizes) for k in ("row", "thinking", "content")},
    }


def _sft_datasets(folder, matching, tasks, selected, tokenizer):
    frontier, student = matching
    stats = {"shared_task_ids": sorted(set(frontier) & set(student)), "arms": {}}
    for arm, source, ids in zip(
        SFT_ARMS, ("frontier", "self", "frontier"), (frontier, student, frontier), strict=True
    ):
        stats["arms"][arm] = _sft_dataset(folder, arm, ids, tasks, selected[source], tokenizer)
    return stats


@contextmanager
def _stage_datasets(output_dir):
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as tmp:
        staged = Path(tmp) / "datasets"
        yield staged
        if output_dir.exists() and any(output_dir.iterdir()):
            for path in staged.rglob("*"):
                target = output_dir / path.relative_to(staged)
                if path.is_file() and (not target.is_file() or target.read_bytes() != path.read_bytes()):
                    raise FileExistsError(f"Dataset contents changed. Choose a fresh output directory: {output_dir}")
        else:
            staged.replace(output_dir)


def _student_samples(folder, task, config):
    _, student = _record(folder, task, config)
    samples = student["samples"]
    if len(samples) != SELF_ROLLOUTS:
        raise ValueError(f"Incomplete student group for {task.task_id}")
    return samples


def _self_candidates(samples):
    return [sample["message"] for sample in samples if sample["eligible"]]


def _build_self_dataset(folder, output_dir, tasks, config, tokenizer):
    candidates = {task.task_id: {"self": _self_candidates(_student_samples(folder, task, config))} for task in tasks}
    selected, exclusions = _eligible(tasks, candidates, ("self",), tokenizer)
    messages = selected["self"]
    if not messages:
        raise ValueError("No verified student trace fits the training context")
    with _stage_datasets(output_dir) as staged:
        arm = SFT_ARMS[1]
        audit = _sft_dataset(staged, arm, list(messages), {t.task_id: t for t in tasks}, messages, tokenizer)
        stats = {
            "sources": {"self": config},
            "tokenizer": {"model": MODEL_ID, "revision": MODEL_REVISION},
            "sft_max_length": SFT_MAX_LENGTH,
            "excluded_tasks": dict(exclusions),
            "full": {"arms": {arm: audit}},
        }
        _atomic_json(staged / "dataset_stats.json", stats)
    return stats


def build_datasets(
    cache_dir: Path, output_dir: Path, *, tokenizer=None, limit: int | None = None, self_only: bool = False
):
    """Publish the full self SFT arm alone or all matched SFT and offline GRPO datasets with their audit."""
    tokenizer = tokenizer or load_tokenizer()
    tasks = _train(limit)
    self_folder = cache_dir / "self"
    self_config = json.loads((self_folder / "harvest.json").read_text())
    if self_config["template_sha256"] != hashlib.sha256(CHAT_TEMPLATE.read_bytes()).hexdigest():
        raise ValueError("The chat template changed since student sampling; start a new harvest.")
    if self_only:
        return _build_self_dataset(self_folder, output_dir, tasks, self_config, tokenizer)
    frontier_folder = cache_dir / "frontier"
    frontier_config = json.loads((frontier_folder / "harvest.json").read_text())
    attempts = json.loads((frontier_folder / "attempts.json").read_text())
    candidates = {}
    grpo = []
    group_passes = Counter()
    replay_counts = Counter(draws=0, different_tokenization=0, length_stops_retokenized_shorter=0)
    for task in tasks:
        _, frontier = _record(frontier_folder, task, frontier_config)
        teacher_message = frontier.get("verified_message")
        if not teacher_message and len(frontier["samples"]) < attempts:
            raise ValueError(f"Incomplete frontier harvest for {task.task_id}")
        samples = _student_samples(self_folder, task, self_config)
        candidates[task.task_id] = {
            "frontier": [teacher_message] if teacher_message else [],
            "self": _self_candidates(samples),
        }
        completions = [[{**s["message"], "raw_completion": s["raw_completion"]}] for s in samples]
        for sample in samples:
            # Halo tokenizes stored completion text again. A noncanonical sampled
            # BPE segmentation can decode to the same text with different IDs.
            ids = tokenizer.encode(sample["raw_completion"], add_special_tokens=False)
            sampled = sample["token_ids"]
            replay_counts["draws"] += 1
            replay_counts["different_tokenization"] += ids != sampled
            replay_counts["length_stops_retokenized_shorter"] += sample["finish_reason"] == "length" and len(
                ids
            ) < len(sampled)
        rewards = [s["reward"] for s in samples]
        if not all(r in (0.0, 1.0) for r in rewards):
            raise ValueError(f"Non-binary reward for {task.task_id}")
        grpo.append({"prompt": task.messages, "completions": completions, "rewards": rewards})
        group_passes[int(sum(rewards))] += 1
    selected, exclusions = _eligible(tasks, candidates, ("frontier", "self"), tokenizer)
    stats = {
        "sources": {"frontier": {**frontier_config, "attempts": attempts}, "self": self_config},
        "tokenizer": {"model": MODEL_ID, "revision": MODEL_REVISION},
        "sft_max_length": SFT_MAX_LENGTH,
        "excluded_tasks": dict(exclusions),
        "grpo": {
            "groups": len(grpo),
            "groups_by_pass_count": dict(sorted(group_passes.items())),
            "replay_tokenization": dict(replay_counts),
            "task_ids": [task.task_id for task in tasks],
        },
    }
    by_id = {t.task_id: t for t in tasks}
    with _stage_datasets(output_dir) as staged:
        for scheme, matching in _matching(tasks, selected).items():
            folder = staged if scheme == "intersection" else staged / scheme
            stats[scheme] = _sft_datasets(folder, matching, by_id, selected, tokenizer)
        _write_rows(staged / (GRPO_ARM + ".jsonl"), grpo)
        _atomic_json(staged / "dataset_stats.json", stats)
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    teacher = commands.add_parser("harvest_frontier")
    student = commands.add_parser("harvest_self")
    build = commands.add_parser("build_datasets")
    for command in (teacher, student, build):
        command.add_argument("--cache-dir", type=Path, required=True)
        command.add_argument("--limit", type=int, help="First N training tasks for an isolated smoke run")
    for command in (teacher, student):
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--workers", type=int, default=6)
    teacher.add_argument("--teacher-model", default=TEACHER_MODEL)
    teacher.add_argument("--attempts", type=int, default=2)
    student.add_argument("--api-base", help="Existing vLLM server URL ending in /v1")
    build.add_argument("--output-dir", type=Path, required=True)
    build.add_argument(
        "--self-only", action="store_true", help="Build the full self SFT arm from student rollouts alone"
    )
    args = parser.parse_args(argv)
    if args.action == "build_datasets":
        build_datasets(args.cache_dir, args.output_dir, limit=args.limit, self_only=args.self_only)
    elif args.action == "harvest_frontier":
        harvest_frontier(
            args.cache_dir,
            teacher_model=args.teacher_model,
            attempts=args.attempts,
            workers=args.workers,
            seed=args.seed,
            limit=args.limit,
        )
    else:
        with generation_backend(
            model=MODEL_ID, api_base=args.api_base, max_tokens=MAX_TOKENS, backend="vllm"
        ) as generate:
            harvest_self(args.cache_dir, generate, workers=args.workers, seed=args.seed, limit=args.limit)


if __name__ == "__main__":
    main()
