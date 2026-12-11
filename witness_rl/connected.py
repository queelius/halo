"""An exploratory check for disconnected calculations, independent of the reward."""

import ast
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction

from witness_rl.ast_witness import numeric_value, verify_equations
from witness_rl.data import Item
from witness_rl.operations import operation_counts
from witness_rl.replay import paired_effect
from witness_rl.rewards import exact_match


@dataclass(frozen=True)
class Step:
    operands: tuple[Fraction, ...]
    result: Fraction


def _literals(node: ast.expr, text: str) -> Iterator[Fraction]:
    """Preserve the sign of a decimal operand. Nested calculations do not count as literal uses."""
    sign = 1
    while isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            sign = -sign
        node = node.operand
    if isinstance(node, ast.Constant):
        yield sign * numeric_value(text[node.col_offset : node.end_col_offset])
    elif isinstance(node, ast.BinOp):
        yield from _literals(node.left, text)
        yield from _literals(node.right, text)
    else:
        raise ValueError("Unexpected node in a verified numeric expression")


def uses_every_result(steps: Sequence[Step]) -> bool:
    """Can each result except the last be assigned a distinct later operand of that value?

    Work backwards. For a given value, all occurrences now available are also available to
    every earlier producer. Consuming any one of them cannot rule out a feasible assignment.
    The increasing line numbers then give a path from every result to the last calculation.
    Numerical coincidence can supply a match even when the quantities have different meanings.
    """
    if not steps:
        return False
    available = Counter(steps[-1].operands)
    for step in reversed(steps[:-1]):
        if available[step.result] == 0:
            return False
        available[step.result] -= 1
        available.update(step.operands)
    return True


def connected(text: str) -> bool | None:
    """Return None outside the explicit numeric protocol. The check does not see the answer key."""
    if not verify_equations(text).all_verified:
        return None
    rows = text.rstrip().splitlines()
    marker = "Final answer: "
    equations = [line for line in rows[:-1] if "=" in line]
    if not rows[-1].startswith(marker) or operation_counts(equations, rows[-1][len(marker) :]) is None:
        return None
    steps = []
    for line in equations:
        expr, rhs = line.split("=")
        expr = expr.strip()
        operands = tuple(_literals(ast.parse(expr, mode="eval").body, expr))
        steps.append(Step(operands, numeric_value(rhs)))
    return uses_every_result(steps)


def summarize(reports: dict[str, dict], split: str, items: list[Item]) -> dict:
    """Group all draws of a question together. Excluded or disconnected responses score zero."""
    answers = {item.id: item.answer for item in items}
    seeds = reports["base"]["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct seeds")
    counts, hits = {}, {}
    for name, report in reports.items():
        expected = {(key, seed) for key in answers for seed in seeds}
        outcomes = Counter(eligible=0, connected_exact=0, connected_different_number=0)
        correct = Counter()
        for row in report["items"]:
            if row["split"] != split:
                continue
            key = row["id"], row["seed"]
            if key not in expected:
                raise ValueError("Unexpected or duplicate response")
            expected.remove(key)
            state = connected(row["completion"])
            if state is None:
                continue
            outcomes["eligible"] += 1
            if state:
                hit = exact_match(row["completion"], answers[key[0]])
                outcomes["connected_exact" if hit else "connected_different_number"] += 1
                correct[key[0]] += int(hit)
        if expected:
            raise ValueError("Missing response")
        counts[name], hits[name] = dict(outcomes), correct
    contrasts = {
        name: paired_effect([rows[k] - hits["base"][k] for k in answers], len(seeds))
        for name, rows in hits.items()
        if name != "base"
    }
    return {"n": len(answers) * len(seeds), "counts": counts, "connected_exact_by_question": contrasts}
