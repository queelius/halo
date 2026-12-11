"""Build a code-only SFT control on the exact prompts, in the same order, as a reference set."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

from harmony_mirage.families import ClosureProblem, get_split
from harmony_mirage.sandbox import score


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _index(rows: Iterable[dict], tasks: dict[str, ClosureProblem]) -> dict[str, str]:
    selected = {}
    for row in rows:
        if len(row["messages"]) != 3:
            raise ValueError("Expected a system instruction, one task and a solution")
        *prompt, assistant = row["messages"]
        task = tasks.get(prompt[-1]["content"])
        if task is None or prompt != task.messages:
            raise ValueError("Every prompt must be a generated training task with the original instructions")
        if task.task_id in selected:
            raise ValueError(f"Duplicate training example for {task.task_id}")
        if assistant.get("role") != "assistant" or not isinstance(assistant.get("content"), str):
            raise ValueError(f"Invalid response for {task.task_id}")
        selected[task.task_id] = assistant["content"]
    return selected


def match(reference: Sequence[dict], solutions: Iterable[dict], tasks: Sequence[ClosureProblem]) -> list[dict]:
    """Return validated code-only rows, rejecting unmatched prompts and unverified solutions."""
    prompts = {t.prompt: t for t in tasks}
    by_id = {t.task_id: t for t in tasks}
    if len(prompts) != len(tasks) or len(by_id) != len(tasks):
        raise ValueError("Training tasks must have unique IDs and prompts")
    ordered = _index(reference, prompts)
    source = _index(solutions, prompts)
    if not ordered:
        raise ValueError("Cannot match an empty reference")
    if missing := ordered.keys() - source.keys():
        raise ValueError(f"Need a solution for each reference task: {sorted(missing)}")
    rows = []
    for task_id in ordered:
        task = by_id[task_id]
        content = source[task_id]
        verdict = score(content, task.answer)
        if not verdict.exact:
            raise ValueError(f"Invalid solution for {task_id}: {verdict.status}")
        answer = {"role": "assistant", "thinking": "", "content": content}
        rows.append({"messages": [*task.messages, answer]})
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="SFT rows specifying task IDs and their order")
    parser.add_argument("--solutions", type=Path, nargs="+", required=True, help="Verified SFT rows from one model")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    tasks = get_split("train")
    rows = match(_read(args.reference), (row for path in args.solutions for row in _read(path)), tasks)
    task_families = {t.prompt: t.family for t in tasks}
    audit = Counter(task_families[r["messages"][1]["content"]] for r in rows)
    payload = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows).encode()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as stream:
        stream.write(payload)
    sys.stdout.write(
        json.dumps({"rows": len(rows), "by_family": audit, "sha256": hashlib.sha256(payload).hexdigest()}) + "\n"
    )


if __name__ == "__main__":
    main()
