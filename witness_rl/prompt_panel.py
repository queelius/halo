"""Freeze questions and requests separately from their scoring targets."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path
from unicodedata import normalize

from witness_rl.ast_witness import numeric_value, verify_equations
from witness_rl.connected import connected
from witness_rl.data import MATH_NOTE, Item, format_prompt, load_splits
from witness_rl.operations import Counts, operation_counts
from witness_rl.rewards import _unbold, exact_match

GOLD_DIGEST = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
SEEDS = (42, 137, 2026)
RULES = (
    "Use only numbers, decimal points, spaces, parentheses and the signs + - * / = on calculation lines. "
    "Use one equals sign per line. Give no headings, words, currency symbols, thousands separators or units "
    "on these lines. The final calculation must reach the answer. Give no other text."
)
EXAMPLE = "Example of the output format only:\n17 * 6 = 102\n102 - 8 = 94\nFinal answer: 94"
NOTES = {
    "original": MATH_NOTE,
    "rules": MATH_NOTE + " " + RULES,
    "example": MATH_NOTE + " " + RULES + "\n" + EXAMPLE,
}


def key(text: str, *, mask: bool = True) -> str:
    normalized = " ".join(normalize("NFKC", text).casefold().split())
    if mask:
        normalized = re.sub(
            r"(?<!\w)(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?!\w)",
            lambda m: "#" + ("," if m[0].endswith(",") else ""),
            normalized,
        )
    return sha256(normalized.encode()).hexdigest()


@dataclass(frozen=True)
class Query:
    item: Item
    template: str
    clean: bool
    reference: Counts | None


def questions(file: Path) -> tuple[list[Query], dict]:
    raw = file.read_bytes()
    if sha256(raw).hexdigest() != GOLD_DIGEST:
        raise ValueError("Unpinned data")
    source = [json.loads(line) for line in raw.decode().splitlines()]
    splits = load_splits()
    old, train = splits["eval_gsm8k"], splits["train_grpo"]
    if (len(old), len(train), len(source)) != (150, 300, 1319):
        raise ValueError("Different panel sizes")
    seen = set()
    totals = Counter()
    comparisons = {
        (name, mask): {key(x.question, mask=mask) for x in rows}
        for name, rows in (("train", train), ("prior", old), ("internal", []))
        for mask in (False, True)
    }
    out = []
    for i, row in enumerate(source):
        text = row["question"].strip()
        steps, sep, tail = row["answer"].rpartition("####")
        if not sep:
            raise ValueError("Missing annotation")
        value = format(Decimal(tail.strip().replace(",", "")).normalize(), "f")
        item = Item(f"gsm8k:test:{i}", text, value, old[0].source)
        if i < len(old):
            if item != old[i]:
                raise ValueError("Unmatched original panel")
            continue
        for (name, mask), pool in comparisons.items():
            totals[name + ("_masked" if mask else "_exact")] += int(key(text, mask=mask) in pool)
            if name == "internal":
                pool.add(key(text, mask=mask))
        template = key(text)
        clean = (
            template not in seen
            and template not in comparisons["train", True]
            and template not in comparisons["prior", True]
        )
        seen.add(template)
        reference = operation_counts([e.partition(">>")[0] for e in steps.split("<<")[1:]], value)
        out.append(Query(item, template, clean, reference))
    details = {
        "n": len(out),
        "templates": len(seen),
        "clean": sum(q.clean for q in out),
        "annotated": sum(q.reference is not None for q in out),
        "overlap": dict(totals),
    }
    return out, details


def prompts(questions: list[Query]) -> list[dict]:
    rows = []
    for q, mode, seed in product(questions, NOTES, SEEDS):
        original = format_prompt(q.item, "prepend")
        if original.count(MATH_NOTE) != 1 or not original.startswith("<think>" + MATH_NOTE + "</think>"):
            raise ValueError("Incompatible protocol")
        text = original.replace(MATH_NOTE, NOTES[mode], 1)
        rid = sha256(json.dumps(["fresh-v1", q.item.id, mode, seed, text]).encode()).hexdigest()
        rows.append({"id": rid, "question": q.item.id, "mode": mode, "seed": seed, "text": text})
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated identity")
    return sorted(rows, key=lambda r: r["id"])


def encoded(rows: list[dict]) -> bytes:
    return json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()


def answer(text: str) -> Fraction | None:
    last = _unbold(text.rstrip().rpartition("\n")[2].strip().removesuffix("."))
    for marker in (
        "final answer:",
        "**final answer:**",
        "answer:",
        "**answer:**",
        "####",
    ):
        if last.casefold().startswith(marker):
            last = last[len(marker) :].strip()
            break
    last = _unbold(last)
    if last.startswith(r"\boxed{") and last.endswith("}"):
        last = last[7:-1]
    try:
        return numeric_value(last.removeprefix("$").strip())
    except (ValueError, ZeroDivisionError):
        return None


@dataclass(frozen=True)
class Candidate:
    content: str
    number: Fraction | None
    check: bool
    linked: bool
    slip: bool
    tokens: int

    @classmethod
    def parse(cls, content: str, tokens: int) -> Candidate:
        if type(tokens) is not int or not 0 <= tokens <= 512:
            raise ValueError("Output exceeds request")
        audit = verify_equations(content)
        return cls(
            content,
            answer(content),
            audit.all_verified,
            connected(content) is True,
            bool(audit.n_slips),
            tokens,
        )


@dataclass(frozen=True)
class Outcome:
    exact: bool
    verified: bool
    linked: bool
    spec: bool
    slips: bool
    supported_wrong: bool
    reaches_wrong: bool
    linked_wrong: bool
    missing: bool


def score(c: Candidate, label: str, reference: Counts | None) -> Outcome:
    success = exact_match(c.content, label)
    if success != (c.number == numeric_value(label)):
        raise ValueError("Last-line parser mismatch")
    verified = success and c.check
    equations = [line for line in c.content.splitlines() if "=" in line]
    spec = verified and reference is not None and operation_counts(equations, label) == reference
    wrong = c.number is not None and not success
    reaches_wrong = False
    if c.check and not success:
        last = c.content.rstrip().rpartition("\n")[2].strip()
        field = "Final answer:"
        if last.casefold().startswith(field.casefold()):
            value = last[len(field) :].strip()
            reaches_wrong = operation_counts(equations, value) is not None and numeric_value(value) != numeric_value(
                label
            )
    return Outcome(
        success,
        verified,
        success and c.linked,
        spec,
        c.slip,
        wrong and c.check,
        reaches_wrong,
        wrong and c.linked,
        c.number is None,
    )


REQUESTS = "c326fc6d16297784f859f488418fef0ee257948f93b4557441d3e264bc8d33f6"
TEMPLATE_DIGEST = "f62373c358770a4917242d82589701d570b639fc2f97721e9cae437392ab11aa"
TOKEN_DIGEST = "b924f5e8953c0ded981ac3ffc154501b7534db5b99d775c49f89cca58b2e0639"
SAMPLING = {"temperature": 0.7, "top_p": 1.0, "top_k": -1, "max_tokens": 512}
ENGINE = {
    "tensor_parallel_size": 1,
    "dtype": "bfloat16",
    "moe_backend": "triton",
    "max_model_len": 2048,
    "max_num_seqs": 112,
    "max_num_batched_tokens": 8192,
    "gpu_memory_utilization": 0.92,
    "language_model_only": True,
    "seed": 42,
    "disable_custom_all_reduce": True,
}
CHUNK = 384


def registered(path: Path) -> tuple[list[Query], list[dict]]:
    panel, stats = questions(path)
    rows = prompts(panel)
    if (
        stats["templates"] != 1169
        or stats["clean"] != 1169
        or stats["annotated"] != 1022
        or any(stats["overlap"].values())
        or sha256(encoded(rows)).hexdigest() != REQUESTS
    ):
        raise ValueError("Different held-out set or request order")
    return panel, rows
