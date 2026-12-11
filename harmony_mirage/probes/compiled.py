"""Replay ten extracted programs on visible questions using the unchanged integer checker.

The program library was developed from paired plain and structured training prompts.
No competition training or evaluation launcher imports it.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from harmony_mirage.paired import read_report
from harmony_mirage.program_library import question_panel
from harmony_mirage.proximity import digest as text_digest
from harmony_mirage.sandbox import score

from . import progress
from .embedded import program
from .prospective import REFERENCE_SHA256
from .score_probe import digest, fingerprint
from .structured_inputs import Parser


def schema(instruction, payload):
    return fingerprint((instruction, sorted(payload)))


def training(path, selected):
    if digest(path) != REFERENCE_SHA256:
        raise ValueError("The first panel has changed")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    plain = {r["task_id"]: r for r in rows if r["panel"] == "standard" and r["task_id"] in selected}
    examples = []
    tasks = []
    for r in rows:
        uid = r["task_id"]
        if uid not in plain or r["panel"] != "alternate":
            continue
        text, marker, raw = r["user"].partition("\nInput data (JSON)\n")
        if not marker or r["answer"] != plain[uid]["answer"]:
            raise ValueError("Inconsistent training pair")
        obj = json.loads(raw)
        key = schema(text, obj)
        if selected[uid] != key:
            raise ValueError("Changed training instructions")
        examples.append((plain[uid]["user"], key, obj))
        tasks.append({**plain[uid], "prompt": plain[uid]["user"]})
    if len(tasks) != 268 or {t["task_id"] for t in tasks} != selected.keys():
        raise ValueError("Incomplete training pairs")
    parser = Parser.fit(examples)
    if any(parser.parse(text) != (key, value) for text, key, value in examples):
        raise ValueError("Training prompt parsing failed")
    return parser, tasks


@dataclass(frozen=True)
class Library:
    parser: Parser
    programs: dict

    @classmethod
    def fit(cls, tasks, archive):
        parser, examples = training(tasks, archive["training"])
        support = Counter(archive["training"].values())
        if len(support) != 10 or len(parser.rules) != 19:
            raise ValueError("Changed input formats")
        entries = archive["programs"]
        if entries.keys() != support.keys():
            raise ValueError("Incomplete bank")
        for group, entry in entries.items():
            if (
                text_digest(entry["template"]) != entry["template_sha256"]
                or entry["support"] != support[group]
                or archive["training"][entry["task_id"]] != group
                or entry["candidate_sha256"] != min(entry["eligible"])
            ):
                raise ValueError("Invalid program or selection")
        return cls(parser, entries), examples

    def respond(self, text):
        """Emit a standalone Python program from the user text alone."""
        parsed = self.parser.parse(text)
        if parsed is None:
            return None, None
        group, values = parsed
        entry = self.programs.get(group)
        if entry is None:
            return None, None
        return group, program(entry["template"], values)


def replay(library, questions, workers, checker=score):
    def solve(item):
        group, code = library.respond(item["prompt"])
        status = checker(code, int(item["answer"])).status if code is not None else "abstain"
        return {
            "task_id": item["task_id"],
            "family": item["family"],
            "prompt_sha256": text_digest(item["prompt"]),
            "group": group,
            "program_sha256": text_digest(code) if code is not None else None,
            "status": status,
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(solve, questions))
    return {"status": Counter(r["status"] for r in rows), "records": rows}


def run(tasks, archive, questions, design, workers, checker=score):
    solver, train = Library.fit(tasks, read_report(archive))
    if questions is None and design is not None:
        raise ValueError("Confirmation requires the generated question panel")
    chosen = question_panel(questions, design) if questions else train
    results = replay(solver, chosen, workers, checker)
    return {"source": digest(archive), "questions": digest(questions or tasks), **results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tasks", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--questions", type=Path)
    p.add_argument("--design", type=Path)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    result = run(args.tasks, args.archive, args.questions, args.design, args.workers)
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    progress(result["status"])
