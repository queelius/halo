"""Replay immutable Harmony responses at nested budgets through the submitted checker."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from harmony_mirage.inference import CHAT_TEMPLATE, HarmonyDecoder
from harmony_mirage.sandbox import score

from . import progress
from .model_paths import REVISIONS, locate
from .probe_tasks import Task

BUDGETS = (1536, 3072, 4096, 6144, 8192)


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def control(task: Task, answer: str) -> str:
    """Score strict format as well as correctness, without extracting an answer from prose."""
    answer = answer.strip()
    if task.labels:
        if answer not in task.labels:
            return "format"
        return "pass" if answer == task.answer else "wrong_answer"
    magnitude = answer[1:] if answer[:1] in {"+", "-"} else answer
    if not magnitude.isascii() or not magnitude.isdigit():
        return "format"
    if len(magnitude) > 4096:
        return "wrong_answer"
    return "pass" if int(answer) == int(task.answer) else "wrong_answer"


def replay(task: Task, row: dict, decoder: HarmonyDecoder, max_tokens: int = max(BUDGETS)) -> list[dict]:
    budgets = (3072,) if task.panel == "control" else tuple(cap for cap in BUDGETS if cap <= max_tokens)
    ids = row["tokens"]
    if row["finish"] not in {"stop", "length"} or not 0 < len(ids) <= max(budgets):
        raise ValueError("Invalid completion")
    if row["finish"] == "length" and len(ids) != max(budgets):
        raise ValueError("Length termination before the specified budget")
    verdicts = {}
    result = []
    for cap in budgets:
        reason = "length" if len(ids) > cap else row["finish"]
        generation = decoder.generation(ids[:cap], reason, None)
        content = generation.content
        if content not in verdicts:
            if task.panel == "control":
                verdicts[content] = control(task, content)
            else:
                verdicts[content] = score(content, int(task.answer)).status
        status = verdicts[content]
        result.append(
            {
                "task_id": task.task_id,
                "signature": task.signature,
                "prompt_sha256": row["prompt_sha256"],
                "family": task.family,
                "panel": task.panel,
                "seed": task.sample_seed,
                "budget": cap,
                "completion_tokens": generation.completion_tokens,
                "thinking_tokens": generation.thinking_tokens,
                "nonempty_final": bool(content.strip()),
                "finish_reason": reason,
                "status": status,
                "exact": status == "pass",
            }
        )
    return result


def read_samples(source: Path, tasks: Path, panels: list[str]) -> tuple[dict, list[tuple[Task, dict]]]:
    panel = [Task(**json.loads(line)) for line in tasks.read_text().splitlines()]
    expected = {f"{t.panel}-{t.task_id}": t for t in panel if t.panel in panels}
    if not expected or len(expected) != sum(t.panel in panels for t in panel):
        raise ValueError("Invalid task panel")
    with gzip.open(source, "rt") as f:
        meta = json.loads(next(f))
        run = fingerprint({k: v for k, v in meta.items() if k not in {"duration", "generated"}})
        if meta["revision"] != REVISIONS[meta["model"]] or meta["template_sha256"] != digest(CHAT_TEMPLATE):
            raise ValueError("The model revision or chat template changed")
        if meta["tasks_sha256"] != digest(tasks) or meta["max_tokens"] not in {
            3072,
            max(BUDGETS),
        }:
            raise ValueError("The task file or generation budget changed")
        rows = []
        for line in f:
            row = json.loads(line)
            if row["run"] != run or row["id"] not in expected:
                raise ValueError("Foreign or repeated response")
            rows.append((expected.pop(row["id"]), row))
        if expected:
            raise ValueError("Missing responses")
    return meta, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tasks", type=Path, default=Path("tasks.jsonl"))
    parser.add_argument("--panels", nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if not score("```python\nprint(5)\n```", 5).exact:
        raise RuntimeError("The execution verifier failed a smoke test")
    meta, rows = read_samples(args.source, args.tasks, args.panels)
    from transformers import AutoTokenizer  # noqa: PLC0415

    path = locate(meta["model"])
    decoder = HarmonyDecoder(AutoTokenizer.from_pretrained(path))
    # Resume from completed, atomically saved row verdicts on interruption.
    key = fingerprint([digest(args.source), digest(Path(__file__)), digest(CHAT_TEMPLATE)])
    state = Path(os.environ["ROOT"]) / "replay" / key
    state.mkdir(parents=True, exist_ok=True)

    def evaluate(pair):
        task, row = pair
        target = state / f"{row['id']}.json"
        if not target.exists():
            verdicts = replay(task, row, decoder, meta["max_tokens"])
            temp = target.with_suffix(".part")
            temp.write_text(json.dumps(verdicts))
            temp.replace(target)
        return json.loads(target.read_bytes())

    samples = []
    progress("::clab::phase scoring cached tokens")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, sample in enumerate(pool.map(evaluate, rows), 1):
            samples.extend(sample)
            if i % 25 == 0 or i == len(rows):
                progress(f"::clab::progress {i}/{len(rows)}")
    summary = {
        "source_sha256": digest(args.source),
        "metadata": meta,
        "samples": samples,
    }
    args.output.write_text(json.dumps(summary, separators=(",", ":")) + "\n")
    for _, row in rows:
        (state / f"{row['id']}.json").unlink(missing_ok=True)
    state.rmdir()
    progress(f"Scored {len(samples)} observations")


if __name__ == "__main__":
    main()
