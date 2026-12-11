"""Induce input-to-program numeric bindings using training examples only."""

from __future__ import annotations

import ast
import itertools
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import cache

from harmony_mirage.program_library import Example, Pattern, integer_fields

Term = tuple[int, int, int]
Expression = tuple[Term, ...]
Binding = tuple[tuple[int, Expression], ...]


class Strategy(StrEnum):
    ALGEBRA = "polynomial"
    SEQUENCES = "disjoint_sequences"
    SLOTS = "scalar_bindings"


def apply(expression: Expression, args: Sequence[int]):
    return sum(c * (args[a] if a >= 0 else 1) * (args[b] if b >= 0 else 1) for c, a, b in expression)


def field(index):
    return ((1, index, -1),)


def add(x, y):
    return tuple(a + b for a, b in zip(x, y, strict=True))


def subtract(x, y):
    return tuple(a - b for a, b in zip(x, y, strict=True))


def active(inputs):
    return tuple(i for i, col in enumerate(zip(*inputs, strict=True)) if len(set(col)) > 1)


def polynomials(inputs, outputs):
    """Find a short sparse expression for each observed output column."""
    variables = active(inputs)
    if len(variables) > 12 or len(inputs) < 3:
        return None
    targets = tuple(zip(*outputs, strict=True))
    atom = {}
    products = [(i, -1) for i in variables] + [(-1, -1)] + list(itertools.combinations_with_replacement(variables, 2))
    for coefficient in (1, -1, 2, -2, 3, -3, 4, -4):
        for a, b in products:
            term = (coefficient, a, b)
            values = tuple(apply((term,), row) for row in inputs)
            atom.setdefault(values, term)

    @cache
    def lookup(values):
        if len(set(values)) == 1:
            return ((values[0], -1, -1),)
        if values in atom:
            return (atom[values],)
        for x, t in atom.items():
            if (u := atom.get(subtract(values, x))) is not None:
                return (t, u)
        return None

    result = [lookup(v) for v in targets]
    if any(r is None for r in result) and len(variables) <= 10:
        one = {k: v for k, v in atom.items() if abs(v[0]) <= 2}
        pairs = {}
        for (a, b), (u, v) in itertools.combinations_with_replacement(one.items(), 2):
            pairs.setdefault(add(a, u), (b, v))
        for i, (values, prior) in enumerate(zip(targets, result, strict=True)):
            if prior is not None:
                continue
            for x, t in one.items():
                if (rest := pairs.get(subtract(values, x))) is not None:
                    result[i] = (t, *rest)
                    break
    return tuple(result)


def literal_count(tree):
    return sorted(
        (x for x in ast.walk(tree) if isinstance(x, ast.Constant) and type(x.value) is int),
        key=lambda x: (x.lineno, x.col_offset),
    )


def signature(node):
    if isinstance(node, ast.Constant):
        return "integer"
    if isinstance(node, ast.Dict):
        children = [v for pair in zip(node.keys, node.values, strict=True) for v in pair]
    else:
        children = node.elts
    return type(node).__name__, tuple(signature(child) for child in children)


@dataclass(frozen=True)
class Segment:
    shape: tuple
    slots: tuple[int, ...]
    values: tuple[int, ...]


@dataclass(frozen=True)
class Syntax:
    row: Example
    constants: tuple[int, ...]
    priorities: tuple[int, ...]
    segments: tuple[Segment, ...]


def analyze(row):
    tree = ast.parse(row.program)
    locations = literal_count(tree)
    index = {leaf: i for i, leaf in enumerate(locations)}
    penalties = [4] * len(index)
    groups = []

    def visit(node):
        cells = integer_fields(node)
        if cells and len(cells) >= 2:
            slots = tuple(index[v] for v in cells)
            groups.append(Segment(signature(node), slots, tuple(v.value for v in cells)))
            for i in slots:
                penalties[i] = min(1, penalties[i])
            return
        for child in ast.iter_child_nodes(node):
            if child in index:
                slot = index[child]
                if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is child:
                    penalties[slot] = 0
                elif isinstance(node, (ast.keyword, ast.List, ast.Tuple, ast.Call, ast.Set)):
                    penalties[slot] = 1
                elif isinstance(node, ast.Subscript):
                    penalties[slot] = 8
            visit(child)

    visit(tree)
    groups.sort(key=lambda g: (-len(g.slots), g.slots[0]))
    return Syntax(row, tuple(x.value for x in locations), tuple(penalties), tuple(groups))


def profiles(items):
    observed = defaultdict(list)
    for syntax in items:
        seen = defaultdict(int)
        for group in syntax.segments:
            key = (group.shape, seen[group.shape])
            seen[group.shape] += 1
            observed[key].append((syntax.row.pattern.values, group.values))
    result = {}
    for k, d in observed.items():
        if len({x for x, _ in d}) < 3:
            continue
        inputs, outputs = zip(*d, strict=True)
        expressions = polynomials(inputs, outputs)
        if expressions is None:
            continue
        if sum(e is not None and any(a >= 0 or b >= 0 for _, a, b in e) for e in expressions) >= 1:
            result[k] = expressions
    return result


def map_segments(syntax, columns, algebra):
    source = syntax.row.pattern.values
    bindings = {}
    consumed = set()
    seen = defaultdict(int)
    deferred = []
    for group in syntax.segments:
        key = (group.shape, seen[group.shape])
        seen[group.shape] += 1
        if key in algebra:
            for i, expr in zip(group.slots, algebra[key], strict=True):
                if expr is not None:
                    bindings[i] = expr
                    consumed.update(j for _, a, b in expr for j in (a, b) if j >= 0)
        else:
            deferred.append(group)
    for group in deferred:
        width = len(group.values)
        options = [
            tuple(range(pos, pos + width))
            for pos in range(len(source) - width + 1)
            if source[pos : pos + width] == group.values
        ]
        if not options:
            continue
        # Prioritize unused varying fields before any fixed or already accounted-for fields.
        chosen = max(
            options,
            key=lambda segment: (
                len((set(segment) & set(columns)) - consumed),
                -len(set(segment) & consumed),
            ),
        )
        if not (set(chosen) & set(columns)) - consumed:
            continue
        for slot, idx in zip(group.slots, chosen, strict=True):
            if idx in columns:
                bindings[slot] = field(idx)
                consumed.add(idx)
    for index in columns:
        if source.count(source[index]) == 1 and syntax.constants.count(source[index]) == 1:
            slot = syntax.constants.index(source[index])
            if slot not in bindings:
                bindings[slot] = field(index)
                consumed.add(index)
    return bindings, tuple(j for j in columns if j not in consumed)


def propose(syntax, columns, algebra, limit=64):
    source = syntax.row.pattern.values
    seen = set()
    variants = [(Strategy.SEQUENCES, {})]
    if algebra:
        variants.insert(0, (Strategy.ALGEBRA, algebra))
    for strategy, expressions in variants:
        bindings, unassigned = map_segments(syntax, columns, expressions)
        if not unassigned:
            plan = tuple(sorted(bindings.items()))
            if plan and plan not in seen:
                seen.add(plan)
                yield strategy, plan
            continue
        if len(unassigned) > 8:
            continue
        choices = {}
        for j in unassigned:
            choices[j] = sorted(
                (i for i, v in enumerate(syntax.constants) if v == source[j] and i not in bindings),
                key=lambda i: (syntax.priorities[i], i),
            )
        if any(not v for v in choices.values()):
            continue
        ordered = sorted(unassigned, key=lambda j: len(choices[j]))

        def expand(offset, mapped, ordered=ordered, choices=choices):
            if offset == len(ordered):
                yield tuple(sorted(mapped.items()))
                return
            j = ordered[offset]
            for i in choices[j]:
                if i not in mapped:
                    yield from expand(offset + 1, {**mapped, i: field(j)})

        for plan in itertools.islice(expand(0, bindings), limit):
            if plan not in seen:
                seen.add(plan)
                yield Strategy.SLOTS, plan


def instantiate(example: Example, target: Pattern, plan: Binding):
    if example.pattern.shape != target.shape:
        raise ValueError("Different prompt")
    tree = ast.parse(example.program)
    sites = literal_count(tree)
    for index, expr in plan:
        sites[index].value = apply(expr, target.values)
    return ast.unparse(tree)


def expand_fixed(example, plan: Binding, fixed: dict[int, int]):
    """Extend a contiguous input alignment over positions that never varied in training."""
    bindings = dict(plan)
    for segment in analyze(example).segments:
        slots = segment.slots
        assigned = [(offset, bindings[s]) for offset, s in enumerate(slots) if s in bindings]
        if len(assigned) < 2 or len(assigned) == len(slots):
            continue
        offsets = set()
        for offset, expression in assigned:
            if len(expression) != 1:
                break
            coefficient, a, b = expression[0]
            if coefficient != 1 or b != -1 or a < 0:
                break
            offsets.add(a - offset)
        else:
            if len(offsets) != 1:
                continue
            (start,) = offsets
            if start < 0 or example.pattern.values[start : start + len(slots)] != segment.values:
                continue
            extra = [
                (s, start + i, v)
                for i, (s, v) in enumerate(zip(slots, segment.values, strict=True))
                if s not in bindings
            ]
            if all(fixed.get(index) == value for _, index, value in extra):
                bindings.update((s, field(index)) for s, index, _ in extra)
    return tuple(sorted(bindings.items()))
