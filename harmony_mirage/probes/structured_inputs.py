"""Learn field positions from pairs of plain and structured development prompts."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby

from harmony_mirage.program_library import Pattern


def symbols(line):
    def category(c):
        return int if c.isdecimal() else str if c.isalpha() else None

    for kind, chars in groupby(line, category):
        if kind is None:
            yield from (c for c in chars if not c.isspace())
        else:
            yield kind("".join(chars))


def split(rows, delimiter):
    out = [[]]
    for x in rows:
        if x == delimiter:
            out.append([])
        else:
            out[-1].append(x)
    return out


@dataclass(frozen=True)
class Repetition:
    key: str
    row: int
    delimiter: str
    positions: tuple[int, ...]
    prefix: tuple
    body: tuple

    def extract(self, lines):
        parts = split(symbols(lines[self.row]), self.delimiter)
        if not parts or tuple(parts[0][: len(self.prefix)]) != self.prefix:
            return None
        parts[0] = parts[0][len(self.prefix) :]
        if any(signature(row) != self.body for row in parts):
            return None
        return [[segment[i] for i in self.positions] for segment in parts]


def signature(part):
    return tuple(int if type(x) is int else str if x.isalpha() and len(x) == 1 else x for x in part)


def repeated(key, pairs):
    values = [v[key] for lines, v in pairs]
    if not all(isinstance(v, list) and v and all(isinstance(t, list) for t in v) for v in values):
        return
    if len({len(v) for v in values}) < 2 or len({len(t) for v in values for t in v}) != 1:
        return
    for row in range(min(len(lines) for lines, v in pairs)):
        lines = [tuple(symbols(t[row])) for t, _ in pairs]
        for delimiter in sorted({t for t in lines[0] if isinstance(t, str) and not t.isalpha()}):
            chunks = [split(t, delimiter) for t in lines]
            if any(len(k) != len(v) for k, v in zip(chunks, values, strict=True)):
                continue
            first = chunks[0]
            width = len(first[-1])
            if len(first) < 2 or len(first[0]) < width:
                continue
            prefix = tuple(first[0][: len(first[0]) - width])
            source = [segment[-width:] for group in chunks for segment in group]
            if not source or width == 0 or any(len(s) != width for s in source):
                continue
            target = [t for v in values for t in v]
            columns = list(zip(*source, strict=True))
            wanted = list(zip(*target, strict=True))
            if any(columns.count(v) != 1 for v in wanted):
                continue
            candidate = Repetition(
                key,
                row,
                delimiter,
                tuple(columns.index(v) for v in wanted),
                prefix,
                signature(source[0]),
            )
            if all(candidate.extract(lines) == v[key] for lines, v in pairs):
                yield candidate


@dataclass(frozen=True)
class Column:
    index: int


@dataclass(frozen=True)
class Literal:
    value: int | str | bool


def flatten(obj):
    if isinstance(obj, list):
        for value in obj:
            yield from flatten(value)
    else:
        yield obj


def reshape(template, leaves):
    if isinstance(template, list):
        return [reshape(v, leaves) for v in template]
    return next(leaves)


def infer(values, columns):
    if all(isinstance(v, list) for v in values):
        rows = [tuple(flatten(v)) for v in values]
        if len({len(r) for r in rows}) != 1:
            raise ValueError("Ragged unstructured field")
        if all(type(x) is int for row in rows for x in row):
            span = tuple(zip(*rows, strict=True))
            hits = [i for i in range(len(columns) - len(span) + 1) if columns[i : i + len(span)] == span]
            if len(hits) == 1:
                return reshape(
                    values[0],
                    iter(Column(i) for i in range(hits[0], hits[0] + len(span))),
                )
        return [infer(c, columns) for c in zip(*values, strict=True)]
    if all(type(v) is int for v in values) and columns.count(tuple(values)) == 1:
        return Column(columns.index(tuple(values)))
    if len(set(values)) == 1:
        return Literal(values[0])
    raise ValueError("Missing unique input binding")


def fill(node, values):
    if isinstance(node, list):
        return [fill(x, values) for x in node]
    if isinstance(node, Column):
        return values[node.index]
    if isinstance(node, Literal):
        return node.value
    raise TypeError("Unknown input rule")


def mask(lines, repeats):
    hidden = {r.row for r in repeats}
    return Pattern.parse("\n".join(line if i not in hidden else "⟪field⟫" for i, line in enumerate(lines)))


@dataclass(frozen=True)
class Format:
    schema: str
    template: tuple
    repeated: tuple[Repetition, ...]
    mapping: dict
    support: int

    def parse(self, lines):
        p = mask(lines, self.repeated)
        if p.shape != self.template:
            return None
        try:
            repeated = {r.key: r.extract(lines) for r in self.repeated}
        except IndexError:
            return None
        if any(v is None for v in repeated.values()):
            return None
        return self.schema, {
            **repeated,
            **{k: fill(v, p.values) for k, v in self.mapping.items()},
        }


@dataclass(frozen=True)
class Parser:
    rules: tuple[Format, ...]

    @staticmethod
    def fit(training):
        schemas = defaultdict(list)
        for prompt, schema, payload in training:
            schemas[schema].append((prompt.splitlines(), payload))
        rules = []
        for schema, pairs in schemas.items():
            keys = sorted(pairs[0][1])
            if any(sorted(v) != keys for _, v in pairs):
                raise ValueError("Inconsistent field names")
            repeats = tuple(candidate for key in keys if (candidate := next(repeated(key, pairs), None)) is not None)
            if len({r.row for r in repeats}) != len(repeats):
                raise ValueError("Conflicting list bindings")
            by_form = defaultdict(list)
            for lines, v in pairs:
                p = mask(lines, repeats)
                by_form[p.shape].append((lines, p.values, v))
            for shape, batch in by_form.items():
                if len(batch) < 3:
                    continue
                columns = tuple(zip(*(x[1] for x in batch), strict=True))
                try:
                    fields = {
                        k: infer([x[2][k] for x in batch], columns) for k in keys if k not in {r.key for r in repeats}
                    }
                except ValueError:
                    continue
                rule = Format(schema, shape, repeats, fields, len(batch))
                if any(rule.parse(lines) != (schema, v) for lines, _, v in batch):
                    raise ValueError("Training reconstruction failed")
                rules.append(rule)
        return Parser(tuple(rules))

    def parse(self, prompt):
        lines = prompt.splitlines()
        hits = [parsed for f in self.rules if (parsed := f.parse(lines)) is not None]
        return hits[0] if len(hits) == 1 else None
