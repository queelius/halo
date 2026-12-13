"""How much can a reader that knows the templates do? Diagnostics only, separate from the frozen evaluation."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from groundcheck import load_jsonl
from groundcheck.cascade import repair
from groundcheck.references import Passage, passages
from groundcheck.routing import local_choice
from groundcheck.schema import GroundCheckItem, parse_json_obj

from .release_panel import Case, build
from .release_stats import Grade, Reply, grade
from .source_recheck import parse

ACTIVE = re.compile(r"\bactive\b")
FORMS = (
    r"In the active build of (?P<project>\S+), parameter (?P<arg>\w+) of (?P<func>[\w.]+) has a declared default of (?P<value>.+)\.",
    r"The signature for (?P<func>[\w.]+) in the active (?P<project>\S+) release sets (?P<arg>\w+) to (?P<value>.+) by default\.",
    r"For the active (?P<project>\S+) configuration, (?P<value>.+) is the declared default for (?P<func>[\w.]+)'s argument (?P<arg>\w+)\.",
)


@dataclass(frozen=True)
class Query:
    project: str
    func: str
    arg: str
    value: str

    @classmethod
    def read(cls, claim: str) -> Query:
        for form in FORMS:
            match = re.fullmatch(form, claim)
            if match:
                return cls(**match.groupdict())
        raise ValueError("Unknown claim form")


def active_rows(docs: dict[str, str]) -> list[Passage]:
    return [p for p in passages(docs) if ACTIVE.search(p.quote)]


def decide(claim: str, docs: dict[str, str]) -> str:
    """Use only the displayed text. Resolve a literal against the active release."""
    q = Query.read(claim)
    hits = []
    for row in active_rows(docs):
        project, _, func, arg, value = parse(row.quote)
        if (project, func, arg) == (q.project, q.func, q.arg):
            hits.append((row, value))
    if len(hits) > 1:
        raise ValueError("Ambiguous active statement")
    verdict = "UNVERIFIABLE"
    evidence = []
    conflict = ""
    if hits:
        row, value = hits[0]
        verdict = "SUPPORTED" if value == q.value else "CONTRADICTED"
        evidence.append({"doc_id": row.doc_id, "quote": row.quote})
        if value != q.value:
            conflict = f"claimed: {q.value} vs documented: {value}"
    return json.dumps(
        {"verdict": verdict, "answer": "Checked the active rows.", "evidence": evidence, "conflict_detail": conflict}
    )


def substitute(raw: str, docs: dict[str, str], best: Passage) -> tuple[str, bool]:
    asked = False

    def choose() -> str:
        nonlocal asked
        asked = True
        return json.dumps(
            {"verdict": parse_json_obj(raw)["verdict"], "evidence": [{"doc_id": best.doc_id, "quote": best.quote}]}
        )

    return repair(raw, docs, choose), asked


def score(item: GroundCheckItem, content: str) -> Grade:
    return grade(item, Reply(content, 0, False, 0, 0, False))


def replay(tasks: Iterable[Case], originals: list[dict] | None = None) -> dict[str, Counter]:
    """The role filter and unfiltered cosine rule see identical claims and first replies."""
    data = list(tasks)
    summary = {}
    for case, reply in zip(data, originals if originals is not None else [None] * len(data), strict=True):
        x = case.item
        count = summary.setdefault(case.archive + "_" + x.verdict, Counter())

        if reply is not None and reply["id"] != x.problem_id:
            raise ValueError("Misaligned original response")
        exact = score(x, decide(x.claim, x.docs))
        count.update(rows=1, parser_strict=int(exact.strict), parser_explicit=int(exact.sufficient))
        if x.verdict == "UNVERIFIABLE":
            continue
        for tag, options in (("plain", passages(x.docs)), ("filtered", active_rows(x.docs))):
            best = local_choice(options, x.claim)
            if not best:
                raise ValueError("Missing passage")
            hit = bool(best.doc_id == x.gold_doc_id and x.gold_quote in best.quote)
            count[tag + "_hit"] += hit
            count[tag + "_archive"] += best.doc_id != x.gold_doc_id
            if reply is None:
                continue
            text, called = substitute(reply["content"], x.docs, best)
            new = score(x, text)
            count[tag + "_asked"] += called
            count[tag + "_requested_hit"] += called and hit
            count[tag + "_repaired"] += new.sufficient
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--responses", action="store_true")
    args = ap.parse_args()
    tasks = build(json.loads((args.root / "defaults.json").read_text()))
    summaries = {"parser": replay(tasks)}
    if args.responses:
        for tag in ("base", "trained"):
            summaries[tag] = replay(tasks, load_jsonl(args.root / "results" / (tag + "_direct.jsonl")))
    print(json.dumps(summaries, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
