"""Emit a Python solution from visible text using a fitted parser and ten stored programs."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from harmony_mirage.eval import EVAL_SPLITS
from harmony_mirage.families import get_split
from harmony_mirage.paired import read_report

from .compiled import Library, replay
from .compiled_stress import BANK
from .score_probe import digest
from .structured_inputs import Column, Format, Literal, Parser, Repetition

ROOT = Path(__file__).resolve().parents[1] / "evidence" / "compiled"
PARSER = "648f6cccda9afcfba1e39274df305fd8bc2652a563546506110635d5b9719986"


def encode(value):
    if value is int:
        return {"type": "integer"}
    if value is str:
        return {"type": "word"}
    raise ValueError("Unsupported marker")


def decode(x):
    if x == {"type": "integer"}:
        return int
    if x == {"type": "word"}:
        return str
    if type(x) in (str, int):
        return x
    raise ValueError("Unknown pattern marker")


def field(x):
    if isinstance(x, list):
        return [field(v) for v in x]
    if x.keys() == {"value"}:
        return Literal(x["value"])
    if x.keys() == {"index"} and type(x["index"]) is int and x["index"] >= 0:
        return Column(x["index"])
    raise ValueError("Unknown parser field")


def archive(parser):
    return json.dumps(asdict(parser), sort_keys=True, separators=(",", ":"), default=encode) + "\n"


def restore(text):
    rules = []
    for item in json.loads(text)["rules"]:
        repeats = tuple(
            Repetition(
                p["key"],
                p["row"],
                p["delimiter"],
                tuple(p["positions"]),
                tuple(p["prefix"]),
                tuple(decode(t) for t in p["body"]),
            )
            for p in item["repeated"]
        )
        rules.append(
            Format(
                item["schema"],
                tuple(item["template"]),
                repeats,
                {k: field(v) for k, v in item["mapping"].items()},
                item["support"],
            )
        )
    return Parser(tuple(rules))


def load(folder):
    book = folder / "programs.json"
    fmt = folder / "parser.json"
    if digest(book) != BANK or digest(fmt) != PARSER:
        raise ValueError("Unexpected solver data")
    return Library(restore(fmt.read_text()), read_report(book)["programs"])


def evaluate(solver, workers):
    questions = [
        {"task_id": r.task_id, "family": r.family, "prompt": r.prompt, "answer": r.answer}
        for name in EVAL_SPLITS
        for r in get_split(name)
    ]
    return replay(solver, questions, workers)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--primary", action="store_true", help="Generate and score all 330 original prompts on CPU")
    modes.add_argument("--refit", type=Path, help="Verify the parser by refitting from the development prompt pairs")
    p.add_argument("--folder", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    solver = load(args.folder)
    if args.refit:
        trained, _ = Library.fit(args.refit, read_report(args.folder / "programs.json"))
        if trained != solver or archive(trained.parser) != (args.folder / "parser.json").read_text():
            raise ValueError("Parser reconstruction changed")
        sys.stdout.write("Development-only refit equals the packaged parser.\n")
    elif args.primary:
        report = evaluate(solver, args.workers)
        expected = read_report(args.folder / "compiled_primary.json.gz")

        def index(rows):
            return {x["task_id"]: x for x in rows["records"]}

        if len(report["records"]) != 330 or index(report) != index(expected):
            raise ValueError("Different results or program hashes")
        sys.stdout.write(json.dumps(report["status"]) + "\n")
    else:
        _, result = solver.respond(sys.stdin.read())
        if result is None:
            raise SystemExit("No recognized input format")
        sys.stdout.write(result + "\n")


if __name__ == "__main__":
    main()
