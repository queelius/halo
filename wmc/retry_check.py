"""Compare local ways to keep a first parser after a residual alarm.

Only apply this check to files known to contain two JSON string fields and
one supported date per record. A compact identifier and a multiword body
must be part of the schema. An alarm alone says nothing about that schema.
This analysis leaves the evaluation and the two-turn policy unchanged.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from . import validator
from .local_examples import CalendarEvidence, Literal, evidence


@dataclass(frozen=True)
class Checks:
    """Each true value would cancel one planned retry."""

    accepted_local: bool = False
    count: bool = False
    paired: bool = False
    strict: bool = False


def consistent(text: str, records: list[dict[str, str]], fields: list[Literal], days: list[CalendarEvidence]) -> bool:
    """Check values, field order and dates without assuming the identifier is shorter."""
    if len(days) != len(records) or len(fields) != 2 * len(records):
        return False
    orders: dict[tuple, set[tuple[int, int, int]]] = {}
    for day in days:
        orders.setdefault(day.style, set(day.possibilities)).intersection_update(day.possibilities)
    roles: dict[str, bool] = {}
    for i, (rec, day) in enumerate(zip(records, days, strict=True)):
        left, right = fields[2 * i : 2 * i + 2]
        if left.text == right.text or Counter((left.text, right.text)) != Counter((rec["user"], rec["text"])):
            return False
        if {day.possibilities[o] for o in orders[day.style]} != {rec["date"]}:
            return False
        gap = text[left.end : right.start]
        signature = "".join("0" if c.isdigit() else c for c in gap)
        user_first = rec["user"] == left.text
        if roles.setdefault(signature, user_first) != user_first:
            return False
    return True


def compare_rules(text: str, records: list[dict[str, str]], *, action: str, accepted: bool, retry: bool) -> Checks:
    """Inspect the first reply with information the client already has."""
    if not retry or not accepted or action != "KEEP_LOCAL":
        return Checks()
    try:
        validator.validate_records(records, text)
    except validator.RuleFailure:
        return Checks()
    try:
        fields, days = evidence(text, validator.header_end(text))
    except (ValueError, RecursionError):
        return Checks(accepted_local=True)
    count = len(fields) == 2 * len(records)
    paired = count and consistent(text, records, fields, days)
    strict = paired and all(len(r["user"].split()) == 1 and len(r["text"].split()) >= 2 for r in records)
    return Checks(accepted_local=True, count=count, paired=paired, strict=strict)
