"""Regenerate masked requests and the independent compact-identifier control.

This control is intentionally limited to one-word IDs and multiword messages.
Always inspect the local schema first. Multiple interpretations are possible.
"""

from __future__ import annotations

import calendar
import hashlib
import itertools
import json
import random
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from typing import Any

from . import generator, validator
from .local_view import Mode, exercise

SEEDS = (730981, 402767, 687331)
PANELS = ("quotes", "mixed")
BATCH = 96
Row = dict[str, Any]


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def edited(doc: Row, panel: str) -> Row:
    """Render each value anew while leaving the rest of the archive untouched."""
    if panel not in PANELS:
        raise ValueError("Unknown perturbation")
    rng = random.Random(digest("prose-date-v2 " + doc["problem_id"]))
    original = doc["text"]
    cursor = validator.header_end(original)
    output = [original[:cursor]]
    records = []
    for j, row in enumerate(doc["records"]):
        before = row["text"]
        encoded = json.dumps(before, ensure_ascii=False)
        pos = original.index(encoded, cursor)
        pivot = rng.choice([k for k, c in enumerate(before) if c == " "])
        label = rng.choice(["awaiting reply", "reviewed", "schedule changed", "to confirm", "copy requested"])
        if panel == "quotes":
            extra = f' Update {j + 1} reads "{label}".'
        else:
            extra = f' Café {j + 1} | "note: {label}"\nOn disk in ' + chr(92) + "drafts" + chr(92) + "pending."
        text = before[:pivot] + extra + before[pivot:]
        output.extend((original[cursor:pos], json.dumps(text, ensure_ascii=False)))
        cursor = pos + len(encoded)
        records.append(dict(row, text=text))
    output.append(original[cursor:])
    return dict(
        doc,
        text="".join(output),
        records=records,
        base_id=doc["problem_id"],
        split=panel,
        problem_id=panel + "_" + doc["problem_id"],
    )


def view(doc: Row, mode: Mode) -> Row:
    """Keep answer keys, type labels for decoys and registered trial data local."""
    return {
        "domain": "wmc",
        "text": exercise(doc["text"], mode),
        "has_boilerplate": doc["has_boilerplate"],
        "problem_id": doc["problem_id"] + "_" + mode.value,
        "split": mode.value,
        "regime": doc["regime"],
        "mid_record_range": None,
        "records": [],
        "decoy_pii": [],
    }


def sources() -> Iterator[tuple[int, Row]]:
    for seed in SEEDS:
        for doc in generator.load_wmc_split("fresh", seed=seed, max_samples=BATCH):
            yield (seed, doc)


def tasks() -> Iterator[tuple[int, Row]]:
    entries = []
    for seed, doc in sources():
        files = [edited(doc, panel) for panel in PANELS]
        for mode in Mode:
            for_dry = mode in (Mode.COMPACT, Mode.UNIFORM)
            for item in files[:1] if for_dry else files:
                sample = view(item, mode)
                if for_dry and sample["text"] != view(files[1], mode)["text"]:
                    raise ValueError("Matched dummy exercise changed")
                entries.append((seed, sample))
    if len(entries) != len(SEEDS) * BATCH * 6:
        raise ValueError("Missing synthetic archives")
    random.Random(218673).shuffle(entries)
    yield from entries


@dataclass(frozen=True)
class Literal:
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class CalendarEvidence:
    position: int
    style: tuple
    possibilities: dict[tuple[int, int, int], str]


MONTHS = {
    name.casefold(): m for names in (calendar.month_abbr, calendar.month_name) for m, name in enumerate(names) if m
}


def word_spans(line: str):
    start = None
    for i, char in enumerate(line):
        if char.isalnum():
            if start is None:
                start = i
        elif start is not None:
            yield (start, i)
            start = None
    if start is not None:
        yield (start, len(line))


def possible_dates(parts):
    for y, m, d in itertools.permutations(range(3)):
        if not (len(parts[y]) == 4 and parts[y].isdecimal() and parts[d].isdecimal() and (len(parts[d]) <= 2)):
            continue
        month = int(parts[m]) if parts[m].isdecimal() and len(parts[m]) <= 2 else MONTHS.get(parts[m].casefold(), 0)
        try:
            yield ((y, m, d), date(int(parts[y]), month, int(parts[d])).isoformat())
        except ValueError:
            continue


def calendars(line, offset):
    words = list(word_spans(line))
    for i in range(len(words) - 2):
        spans = words[i : i + 3]
        parts = tuple((line[a:b] for a, b in spans))
        if not any(len(p) == 4 and p.isdecimal() for p in parts):
            continue
        sep = tuple((line[b:c] for (_, b), (c, _) in zip(spans, spans[1:], strict=False)))
        if not all(s and len(s) <= 2 and (not any(c in "\n\r" for c in s)) for s in sep):
            continue
        forms = tuple("word" if p.isalpha() else len(p) for p in parts)
        possibilities = dict(possible_dates(parts))
        if possibilities:
            yield CalendarEvidence(offset + spans[0][0], (forms, sep), possibilities)


def evidence(text: str, start: int):
    decoder = json.JSONDecoder()
    literals = []
    dates = []
    i = start
    while i < len(text):
        j = text.find('"', i)
        if j < 0:
            j = len(text)
        dates.extend(calendars(text[i:j], i))
        if j == len(text):
            break
        value, i = decoder.raw_decode(text, j)
        if not isinstance(value, str):
            raise ValueError("Expected a quoted field")
        try:
            iso = date.fromisoformat(value).isoformat()
        except ValueError:
            iso = None
        if value == iso:
            dates.append(CalendarEvidence(j, ("quoted",), {(0, 1, 2): value}))
        else:
            literals.append(Literal(j, i, value))
    return (literals, dates)


def simple_raw(text: str):
    try:
        fields, days = evidence(text, validator.header_end(text))
    except (ValueError, RecursionError):
        return None
    if not days or len(fields) != 2 * len(days):
        return None
    orders = {}
    for day in days:
        orders.setdefault(day.style, set(day.possibilities)).intersection_update(day.possibilities)
    result = []
    for i, day in enumerate(days):
        dates = {day.possibilities[o] for o in orders[day.style]}
        if len(dates) != 1:
            return None
        left, right = fields[2 * i : 2 * i + 2]
        user, body = sorted((left.text, right.text), key=lambda s: len(s.split()))
        if len(user.split()) != 1 or len(body.split()) < 2:
            return None
        result.append({"user": user, "date": dates.pop(), "text": body})
    return result
