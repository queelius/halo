"""Challenge the model with a lookup procedure using only the published training programs.

This separate diagnostic has access to an external library of solutions at inference.
It never changes the competition evaluator or the model's score. A rule must work on
every other training question of the same form before it can answer a new question.
"""

import argparse
import ast
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from enum import StrEnum
from functools import cache
from pathlib import Path

from . import release
from .families import get_split
from .proximity import digest, lex, masked
from .sandbox import Verdict, execute, extract_python

TEACHER = Path(release.SOURCE).with_name("sft_arm1_frontier_code_only.jsonl")
DATA = {
    "self": (Path(release.SOURCE), release.DIGEST),
    "teacher": (TEACHER, "f5d6ad5789f582c32e9f47c03ec4d094b3e784bb790f0f12271b01439abd7f90"),
}


class Rule(StrEnum):
    MAX = "largest"
    SEQUENCE = "containers_and_largest"
    SCALAR = "containers_and_unambiguous"


@dataclass(frozen=True)
class Pattern:
    shape: tuple
    values: tuple[int, ...]

    @staticmethod
    def parse(text):
        tokens = tuple(lex(text))
        return Pattern(masked(tokens), tuple(int(t) for t in tokens if t.isdecimal()))


@dataclass(frozen=True)
class Example:
    arm: str
    index: int
    text: str
    pattern: Pattern
    program: str


@dataclass(frozen=True)
class Candidate:
    arm: str
    index: int
    rule: Rule
    support: int


def integer_fields(node):
    """Return the integer leaves of an all-integer literal container, in source order."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return [node]
    if isinstance(node, (ast.List, ast.Set, ast.Tuple)):
        children = node.elts
    elif isinstance(node, ast.Dict):
        children = [entry for pair in zip(node.keys, node.values, strict=True) for entry in pair]
    else:
        return None
    result = []
    for child in children:
        leaves = integer_fields(child)
        if leaves is None:
            return None
        result.extend(leaves)
    return result


def substitute(example: Example, target: Pattern, rule: Rule):
    """Map contiguous runs of numerals only if all aligned occurrences agree."""
    if example.pattern.shape != target.shape:
        raise ValueError("Different prompt templates")
    source = example.pattern.values
    if len(source) != len(target.values) or not source:
        raise ValueError("Incompatible numeric fields")
    largest = max(source)
    tree = ast.parse(example.program)

    @cache
    def replacement(values):
        width = len(values)
        mapped = None
        for start in range(len(source) + 1 - width):
            if source[start : start + width] == values:
                candidate = target.values[start : start + width]
                if mapped is not None and mapped != candidate:
                    return None
                mapped = candidate
        return mapped

    def walk(node):
        slots = integer_fields(node)
        if slots:
            use = (rule != Rule.MAX) if len(slots) > 1 else (rule == Rule.SCALAR or slots[0].value == largest)
            values = replacement(tuple(x.value for x in slots)) if use else None
            if values is not None:
                for item, value in zip(slots, values, strict=True):
                    item.value = value
                return
        for child in ast.iter_child_nodes(node):
            walk(child)

    walk(tree)
    return ast.unparse(tree)


def run(program):
    return execute(f"```python\n{program}\n```")


def load_examples(folder):
    result = {}
    for arm, (name, expected) in DATA.items():
        raw = (folder / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Unexpected training source {name}")
        for index, line in enumerate(raw.splitlines()):
            _, user, final = json.loads(line)["messages"]
            program = extract_python(final["content"])
            if not program:
                raise ValueError("Missing training program")
            prompt = user["content"]
            result[arm, index] = Example(arm, index, prompt, Pattern.parse(prompt), program)
    return result


def qualify(example, same_template):
    """Test a particular training program and transformation on all other matching training questions."""
    if example.text not in same_template or run(example.program) != same_template[example.text]:
        raise ValueError("Training example failed verification")
    support = len(same_template) - 1
    if support < 2:
        return []
    pending = list(Rule)
    for text, answer in same_template.items():
        if text == example.text:
            continue
        target = Pattern.parse(text)
        check = cache(run)
        pending = [rule for rule in pending if check(substitute(example, target, rule)) == answer]
        if not pending:
            break
    return [Candidate(example.arm, example.index, rule, support) for rule in pending]


def fit(examples, workers):
    training = get_split("train")
    groups = defaultdict(dict)
    for item in training:
        groups[Pattern.parse(item.prompt).shape][item.prompt] = item.answer
    if sum(map(len, groups.values())) != 350:
        raise ValueError("Unexpected training pool")

    def try_source(row):
        return qualify(row, groups[row.pattern.shape])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [c for result in pool.map(try_source, examples.values()) for c in result]


def retrieve(examples, candidates, text, source=None):
    """Select the first best-compatible training solution without consulting any evaluation label."""
    target = Pattern.parse(text)
    eligible = []
    for row in candidates:
        item = examples[row.arm, row.index]
        if (source is None or source == row.arm) and item.pattern.shape == target.shape:
            distance = sum(x != y for x, y in zip(item.pattern.values, target.values, strict=True))
            priority = distance, list(DATA).index(row.arm), row.index, list(Rule).index(row.rule)
            eligible.append((priority, row, item))
    if not eligible:
        return None
    _, chosen, example = min(eligible, key=lambda r: r[0])
    return chosen, substitute(example, target, chosen.rule)


def evaluate(examples, candidates, task):
    text = task["prompt"]
    selected = {}
    check = cache(run)
    for mode in (*DATA, "joint"):
        hit = retrieve(examples, candidates, text, None if mode == "joint" else mode)
        if hit is None:
            selected[mode] = {"status": "abstain", "correct": False}
            continue
        chosen, program = hit
        value = check(program)
        selected[mode] = {
            **asdict(chosen),
            "program_sha256": digest(program),
            "status": value.status if isinstance(value, Verdict) else "integer",
            "correct": value == int(task["answer"]),
        }
    return {"task_id": task["task_id"], "family": task["family"], "prompt_sha256": digest(text), "arms": selected}


def question_panel(questions, design):
    tasks = [json.loads(row) for row in questions.read_text().splitlines()]
    if "panel" in tasks[0]:
        group = set(json.loads(design.read_bytes())["membership"]["confirmation"]) if design else None
        tasks = [
            {**r, "prompt": r["user"]}
            for r in tasks
            if r["panel"] == "standard" and (group is None or r["task_id"] in group)
        ]
        if len(tasks) != 280:
            raise ValueError("Expected exactly one 280-question A100 panel")
    elif design or len(tasks) != 330:
        raise ValueError("Expected the original H200 panel")
    if len({r["task_id"] for r in tasks}) != len(tasks):
        raise ValueError("Repeated task")
    return tasks


def score(examples, fit_path, questions, design, workers):
    raw = json.loads(fit_path.read_bytes())
    if raw["release"] != release.REVISION:
        raise ValueError("Incompatible training data")
    candidates = [Candidate(**{**row, "rule": Rule(row["rule"])}) for row in raw["qualified"]]
    for item in candidates:
        if item.support < 2 or (item.arm, item.index) not in examples:
            raise ValueError("Ineligible candidate")
    tasks = question_panel(questions, design)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(lambda t: evaluate(examples, candidates, t), tasks))
    usage = {}
    for arm in (*DATA, "joint"):
        rows = [r["arms"][arm] for r in records]
        usage[arm] = {
            "n": len(rows),
            "correct": sum(r["correct"] for r in rows),
            "status": Counter(r["status"] for r in rows),
        }
    return {
        "library_sha256": hashlib.sha256(fit_path.read_bytes()).hexdigest(),
        "questions_sha256": hashlib.sha256(questions.read_bytes()).hexdigest(),
        "summary": usage,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Root of the pinned dataset snapshot")
    parser.add_argument("output", type=Path)
    parser.add_argument("--fit", type=Path, help="Score with a prior fit. Omit to build a library from training data.")
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--design", type=Path, help="Select only confirmation tasks from prospect.jsonl")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if bool(args.fit) != bool(args.questions) or (args.design and not args.questions):
        parser.error("Use --fit and --questions together for evaluation")
    examples = load_examples(args.data)
    if args.fit:
        report = score(examples, args.fit, args.questions, args.design, args.workers)
    else:
        report = {"release": release.REVISION, "qualified": [asdict(x) for x in fit(examples, args.workers)]}
    args.output.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
