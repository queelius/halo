"""Compare predicted edits to a proposed partial update. No I/O or action execution."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass

from lastcall.replay import appears
from lastcall.task import Case


@dataclass(frozen=True)
class Review:
    extra: frozenset[str]
    omitted: frozenset[str]
    unknown: frozenset[str]

    @property
    def agrees_on_fields(self) -> bool:
        return not (self.extra or self.omitted or self.unknown)


def review(current: Mapping[str, str], patch: Mapping[str, str], requested: Collection[str]) -> Review:
    """Only compare exact string changes to existing keys. Never approve replacement values."""
    if not current or any(not isinstance(x, str) for pair in (current, patch) for x in (*pair, *pair.values())):
        raise ValueError("Expected a string-valued record and partial update")
    desired = frozenset(requested)
    if not desired.issubset(current):
        raise ValueError("The prediction uses a field outside the record")
    actual = frozenset(k for k, v in patch.items() if k in current and current[k] != v)
    return Review(actual - desired, desired - actual, frozenset(patch) - current.keys())


def literal_veto(case: Case, row: dict) -> dict:
    """A separate baseline. Repetition need not imply retention, e.g. 'not May, June'."""
    if case.uid != row["id"] or list(case.keys) != row["keys"]:
        raise ValueError("Record and predictions do not correspond")
    return {
        **row,
        "pred": ["No" if appears(case.reply, f.value) else v for f, v in zip(case.fields, row["pred"], strict=True)],
    }


def proposed(case: Case, row: dict, patch: Mapping[str, str]) -> Review:
    if case.uid != row["id"] or list(case.keys) != row["keys"] or any(v not in ("Yes", "No") for v in row["pred"]):
        raise ValueError("Expected one decision per field of the same record")
    return review(
        {f.key: f.value for f in case.fields},
        patch,
        [k for k, v in zip(case.keys, row["pred"], strict=True) if v == "Yes"],
    )
