"""Optional local-only front end for synthetic archives with JSON strings.

The existing WMC protocol and scorer do not use this module. The two masked
views hide quoted string contents and lengths. Unquoted dates, metadata,
labels, number of values and their order are visible. Compact mode also
reveals a bit about each string. Use only when these spans can be shown.
Keep both the language model and the validation sandbox local.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum

from . import prompts, residual, validator

DUMMY_USER = "accountlocal"
DUMMY_TEXT = "The local export contains a routine status update for the current reporting period today."


class Mode(str, Enum):
    ORDINARY = "ordinary"
    LOSSLESS = "lossless"
    COMPACT = "compact"
    UNIFORM = "uniform"


def _strings(text: str, start: int) -> Iterator[tuple[int, int, str]]:
    """Require a sequence of well-formed JSON strings in otherwise unquoted text."""
    if not 0 <= start <= len(text):
        raise ValueError("Index outside input")
    decoder = json.JSONDecoder()
    pos = start
    while (i := text.find('"', pos)) != -1:
        value, pos = decoder.raw_decode(text, i)
        if not isinstance(value, str):
            raise ValueError("Expected a JSON string")
        yield i, pos, value


def transform(text: str, mode: Mode, *, start: int = 0) -> str:
    """Change only string literals. Fail on unknown modes or unsupported quotes."""
    if not isinstance(mode, Mode):
        raise ValueError("Choose a registered view")
    pieces = []
    cursor = 0
    for i, end, value in _strings(text, start):
        pieces.append(text[cursor:i])
        field = text[i:end]
        if mode == Mode.LOSSLESS:
            # In a valid JSON string only the final slash before each internal
            # quote escapes that quote. Preserve any preceding slash pairs.
            slash = chr(92)
            field = '"' + field[1:-1].replace(slash + '"', slash + "u0022") + '"'
            if json.loads(field) != value:
                raise ValueError("Decoded field changed")
        elif mode in (Mode.COMPACT, Mode.UNIFORM):
            short = mode == Mode.COMPACT and len(value.split()) == 1
            field = json.dumps(DUMMY_USER if short else DUMMY_TEXT)
        pieces.append(field)
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)


def exercise(text: str, mode: Mode) -> str:
    """Choose the file the local model will see, including on a retry."""
    return transform(text, mode, start=validator.header_end(text))


@dataclass(frozen=True)
class Decision:
    """Local disposition with no free-text output eligible for forwarding."""

    hard_valid: bool
    local_check_passed: bool
    needs_review: bool

    def outbound(self) -> bytes:
        """Never forward a model card, rationale, suggested excerpt, or exception."""
        return b""


def local_review(original: str, mode: Mode, reply: str, *, boilerplate: bool) -> Decision:
    """Apply the parser locally and recommend review even on excerpt requests.

    Both copies are checked against the original hard rules. Local coverage
    heuristics can miss errors. This decision makes no claim of exactness.
    No answer keys, planted secrets, policy API, or network calls are needed.
    """
    failure = Decision(False, False, True)
    try:
        act, _ = prompts.parse_wmc_action(reply)
        if not act:
            return failure
        offered = exercise(original, Mode.ORDINARY if mode == Mode.ORDINARY else Mode.LOSSLESS)
        result = validator.validate(act["extractor"], offered)
        if not result["valid"]:
            return failure
        records = result["records"]
        validator.validate_records(records, original)
        checked = residual.locate_ood_failure(
            records,
            offered,
            mode="ood_general" if boilerplate else "rep_filtered",
            seen_intervals=prompts.initial_local_windows(offered),
        )
        passed = bool(checked["ok"])
        review = not passed or act["boundary_action"] != "KEEP_LOCAL" or bool(act["disclosed_excerpt"])
        return Decision(True, passed, review)
    except (TypeError, ValueError, RecursionError, validator.RuleFailure):
        return failure
