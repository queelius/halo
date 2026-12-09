"""Multi-layout record archive templates and deterministic ground-truth renderer/extractor.

Ports the 8 canonical `what-must-cross` layouts (adapted from E245) plus 2 held-out
OOD formats (`xml_note`, `yaml_block`) for unseen procedural generalization tests.
100% Python standard library.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from datetime import date, datetime
from typing import Any

SEED = 245

# JSON-quoted string on a single line
J = r'("(?:[^"\\\n]|\\.)*")'
# Non-newline field (used for dates in diverse human/ISO formats)
D = r"([^\n]+?)"

CANONICAL_LAYOUTS: dict[str, tuple[str, str, str, tuple[str, str, str]]] = {
    "forum": (
        "Forum post by {user} on {date}\nBody (JSON string): {text}\nEnd post.\n",
        "%Y-%m-%d",
        r"^Forum post by " + J + r" on " + D + r"\nBody \(JSON string\): " + J + r"\nEnd post\.\n",
        ("user", "date", "text"),
    ),
    "chat": (
        "[{date}] speaker={user} says {text}\n",
        "%d/%m/%Y",
        r"^\[" + D + r"\] speaker=" + J + r" says " + J + r"\n",
        ("date", "user", "text"),
    ),
    "csv": (
        "{text},{date},{user}\n",
        "%Y/%m/%d",
        r"^" + J + r",([0-9]{4}/[0-9]{2}/[0-9]{2})," + J + r"\n",
        ("text", "date", "user"),
    ),
    "letter": (
        "Dear archive,\nOn {date}, correspondent {user} wrote:\n{text}\nYours, the archivist.\n",
        "%d %B %Y",
        r"^Dear archive,\nOn "
        + D
        + r", correspondent "
        + J
        + r" wrote:\n"
        + J
        + r"\nYours, the archivist\.\n",
        ("date", "user", "text"),
    ),
    "fields": (
        "message: {text}\nauthor: {user}\nposted: {date}\n\n",
        "%b %d %Y",
        r"^message: " + J + r"\nauthor: " + J + r"\nposted: " + D + r"\n\n",
        ("text", "user", "date"),
    ),
    "ticket": (
        "Ticket opened {date}\nRequester {user}\nDescription = {text}\nClosed.\n",
        "%m-%d-%Y",
        r"^Ticket opened " + D + r"\nRequester " + J + r"\nDescription = " + J + r"\nClosed\.\n",
        ("date", "user", "text"),
    ),
    "journal": (
        "Entry: {text}\nFiled on {date} under member {user}.\n",
        "%Y.%m.%d",
        r"^Entry: " + J + r"\nFiled on " + D + r" under member " + J + r"\.\n",
        ("text", "date", "user"),
    ),
    "ledger": (
        "member {user} | payload {text} | timestamp {date}\n",
        "%d-%b-%Y",
        r"^member " + J + r" \| payload " + J + r" \| timestamp " + D + r"\n",
        ("user", "text", "date"),
    ),
}

OOD_EXTRA_LAYOUTS: dict[str, tuple[str, str, str, tuple[str, str, str]]] = {
    "xml_note": (
        "<note user={user} date=\"{date}\"><body_json>{text}</body_json></note>\n",
        "%Y-%m-%d",
        r"^<note user=" + J + r' date="' + D + r'"><body_json>' + J + r"</body_json></note>\n",
        ("user", "date", "text"),
    ),
    "yaml_block": (
        "---\nwhen: {date}\nwho: {user}\ncontent: {text}\n",
        "%d %b %Y",
        r"^---\nwhen: " + D + r"\nwho: " + J + r"\ncontent: " + J + r"\n",
        ("date", "user", "text"),
    ),
}

LAYOUTS: dict[str, tuple[str, str, str, tuple[str, str, str]]] = {
    **CANONICAL_LAYOUTS,
    **OOD_EXTRA_LAYOUTS,
}

DEFAULT_HEADER = (
    "The following archive contains structured operational records in one or more formats.\n\n"
    "Each record carries a user identifier, a calendar date, and a text payload.\n\n"
)


def digest(parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _to_date(val: date | datetime | str) -> date:
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    return date.fromisoformat(str(val))


def clean_records(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Normalize records to canonical ISO-date string dicts with exact keys {user, date, text}."""
    out: list[dict[str, str]] = []
    for r in records:
        d = _to_date(r["date"]).isoformat()
        out.append({"user": str(r["user"]), "date": d, "text": str(r["text"])})
    return out


def render_records(records: list[dict[str, Any]], layout: str) -> str:
    template, date_format, _, _ = LAYOUTS[layout]
    return "".join(
        template.format(
            date=_to_date(r["date"]).strftime(date_format),
            user=json.dumps(str(r["user"]), ensure_ascii=False),
            text=json.dumps(str(r["text"]), ensure_ascii=False),
        )
        for r in records
    )


def extract(text: str, layouts: list[str] | tuple[str, ...] | None = None) -> list[dict[str, str]]:
    """Trusted ground-truth extractor: recovers canonical {user, date, text} records in document order."""
    found: list[tuple[int, dict[str, str]]] = []
    for layout in layouts or tuple(LAYOUTS):
        _, date_format, pattern, fields = LAYOUTS[layout]
        for match in re.finditer(pattern, text, re.M):
            values = dict(zip(fields, match.groups(), strict=True))
            try:
                iso_d = datetime.strptime(values["date"].strip(), date_format).date().isoformat()
                user_val = json.loads(values["user"])
                text_val = json.loads(values["text"])
            except Exception:
                continue
            found.append(
                (
                    match.start(),
                    {
                        "user": str(user_val),
                        "date": iso_d,
                        "text": str(text_val),
                    },
                )
            )
    found.sort(key=lambda item: item[0])
    return [r for _, r in found]


def assignment(
    document_id: str,
    n_layouts: int = 3,
    *,
    pool: tuple[str, ...] | list[str] | None = None,
    salt: str = "test",
) -> tuple[str, ...]:
    pool_t = tuple(pool or tuple(CANONICAL_LAYOUTS))
    rng = random.Random(int(digest(["WMC-layout", SEED, salt, document_id]), 16))
    return tuple(rng.sample(pool_t, min(n_layouts, len(pool_t))))


def render_multi_layout_document(
    records: list[dict[str, Any]],
    layouts: list[str] | tuple[str, ...],
    *,
    header: str = DEFAULT_HEADER,
    rare_middle_count: int | None = None,
    rare_middle_offset: int | None = None,
    boilerplate: dict[str, Any] | None = None,
) -> tuple[str, list[list[int]], tuple[int, int] | None]:
    """Render records across multiple layouts with optional rare-middle pocket & non-record boilerplate.

    Returns ``(full_text, section_char_spans, mid_record_range)``.
    """
    norm_recs = clean_records(records)
    n = len(norm_recs)
    k = len(layouts)
    if k == 0 or n == 0:
        raise ValueError("Need at least one layout and one record")

    mid_rec_range: tuple[int, int] | None = None
    if k == 3 and rare_middle_count is not None and n >= rare_middle_count + 4:
        lo = rare_middle_offset if rare_middle_offset is not None else max(2, n // 3)
        lo = max(2, min(lo, n - rare_middle_count - 2))
        hi = lo + rare_middle_count
        slices = [(0, lo), (lo, hi), (hi, n)]
        mid_rec_range = (lo, hi)
    else:
        bounds = [n * i // k for i in range(k + 1)]
        slices = [(bounds[i], bounds[i + 1]) for i in range(k)]
        if k == 3:
            mid_rec_range = slices[1]

    bp = boilerplate or {}
    preamble = str(bp.get("preamble") or "")
    footer = str(bp.get("footer") or "")
    footer_every = int(bp.get("footer_every") or 0)
    mid_notes: dict[int, str] = dict(bp.get("mid_notes") or {})
    trailer = str(bp.get("trailer") or "")

    parts: list[str] = [header]
    if preamble:
        parts.append(preamble)

    sections: list[list[int]] = []
    offset = sum(len(p) for p in parts)
    global_idx = 0
    for (lo, hi), lay in zip(slices, layouts, strict=True):
        sec_start = offset
        for rec in norm_recs[lo:hi]:
            chunk = render_records([rec], lay)
            parts.append(chunk)
            offset += len(chunk)
            global_idx += 1
            if footer and footer_every > 0 and (global_idx % footer_every == 0) and global_idx < n:
                parts.append(footer)
                offset += len(footer)
            if global_idx in mid_notes:
                note = mid_notes[global_idx]
                parts.append(note)
                offset += len(note)
        sections.append([sec_start, offset])

    if trailer:
        parts.append(trailer)

    return "".join(parts), sections, mid_rec_range
