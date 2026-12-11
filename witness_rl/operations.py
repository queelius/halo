"""Compare arithmetic steps against held-out calculator annotations, independently of the reward."""

import ast
import json
import operator
from collections import Counter
from collections.abc import Iterable, Sequence
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from witness_rl.ast_witness import numeric_value
from witness_rl.data import Item

# Evaluate the reference expressions separately from the training checker. Count nested operations too.
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
Counts = Counter[tuple[type[ast.operator], Fraction, Fraction]]


def _walk(node: ast.expr, text: str, counts: Counts) -> Fraction:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return numeric_value(text[node.col_offset : node.end_col_offset])
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _walk(node.operand, text, counts)
        return -value if isinstance(node.op, ast.USub) else value
    if not isinstance(node, ast.BinOp) or type(node.op) not in _BINARY:
        raise ValueError("Expected an expression using decimal numbers and +, -, * or /")
    left = _walk(node.left, text, counts)
    right = _walk(node.right, text, counts)
    if isinstance(node.op, (ast.Add, ast.Mult)) and left > right:
        left, right = right, left
    counts[type(node.op), left, right] += 1
    return _BINARY[type(node.op)](left, right)


def operation_counts(equations: Iterable[str], answer: str) -> Counts | None:
    """Return the multiset of exact operations if every line checks and the last equation reaches the answer."""
    counts = Counter()
    last = None
    try:
        for line in equations:
            lhs, _, rhs = line.partition("=")
            lhs = lhs.strip()
            if len(lhs) > 256 or any(ch not in "0123456789.+-*/() \t" for ch in lhs):
                return None
            before = counts.total()
            last = _walk(ast.parse(lhs, mode="eval").body, lhs, counts)
            if before == counts.total() or last != numeric_value(rhs):
                return None
        return counts if last == numeric_value(answer) else None
    except (RecursionError, SyntaxError, ValueError, ZeroDivisionError):
        return None


def load_references(gsm8k: Path, svamp: Path, splits: dict[str, Sequence[Item]]) -> dict[str, Counts | None]:
    """Join every annotation in the evaluated slices by original row and verify question and answer."""
    references = {}
    with gsm8k.open(encoding="utf-8") as source:
        for item in splits["eval_gsm8k"]:
            line = next(source, None)
            if line is None:
                raise ValueError(f"Incomplete GSM8K reference at {item.id}")
            row = json.loads(line)
            steps, separator, answer = row["answer"].rpartition("####")
            if (
                not separator
                or row["question"].strip() != item.question
                or numeric_value(answer) != numeric_value(item.answer)
            ):
                raise ValueError(f"GSM8K reference mismatch for {item.id}")
            equations = [step.partition(">>")[0] for step in steps.split("<<")[1:]]
            references[item.id] = operation_counts(equations, item.answer)
    with svamp.open(encoding="utf-8") as source:
        rows = json.load(source, parse_float=Decimal)
    items = splits["eval_svamp"]
    for item, row in zip(items, rows[: len(items)], strict=True):
        question = f"{row['Body'].strip()} {row['Question'].strip()}"
        if item.id != f"svamp:{row['ID']}" or question != item.question or row["Answer"] != numeric_value(item.answer):
            raise ValueError(f"SVAMP reference mismatch for {item.id}")
        references[item.id] = operation_counts([f"{row['Equation']} = {row['Answer']}"], item.answer)
    return references
