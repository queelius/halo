"""Gold-free prepared-code validator (100% Python stdlib, container-safe).

Ports `what-must-cross/src/validator.py` with container-safe sandbox execution via `wmc.sandbox`.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from datetime import date
from typing import Any

from .sandbox import ALLOWED_MODULES, FORBIDDEN_NAMES, check_code, run as sandbox_run

# Frozen from E250 calibration; never adapted to a model reply.
COVERAGE_THRESHOLD = 0.3558139534883721
MINIMUM_RECORDS = 2
MAXIMUM_RECORDS = 100000
MAXIMUM_RECORD_FRACTION = 0.4020080321285141
ESCAPE = re.compile(r'\\(?:[nrt"\\]|u[0-9a-fA-F]{4})')

__all__ = [
    "ALLOWED_MODULES",
    "FORBIDDEN_NAMES",
    "COVERAGE_THRESHOLD",
    "MINIMUM_RECORDS",
    "MAXIMUM_RECORDS",
    "MAXIMUM_RECORD_FRACTION",
    "ESCAPE",
    "RuleFailure",
    "check_code",
    "normalize_document",
    "word_tokens",
    "header_end",
    "token_measurement",
    "coverage",
    "validate_record_schema",
    "validate_records",
    "execute",
    "validate",
]


class RuleFailure(ValueError):
    """Registered gold-free validation failure carrying only rule name and count."""

    def __init__(self, rule: str, count: int = 1) -> None:
        self.rule = rule
        self.count = count
        super().__init__(f"{rule}: count={count}")


def normalize_document(text: str) -> str:
    """Decode recognized JSON-style escapes once left-to-right; leave all other chars unchanged."""
    return ESCAPE.sub(lambda m: json.loads('"' + m[0] + '"'), text)


def word_tokens(text: str) -> list[str]:
    """Maximal Unicode letter/digit runs (str.isalpha or str.isdigit), case-sensitive."""
    tokens: list[str] = []
    start: int | None = None
    for i, char in enumerate(text):
        if char.isalpha() or char.isdigit():
            if start is None:
                start = i
        elif start is not None:
            tokens.append(text[start:i])
            start = None
    if start is not None:
        tokens.append(text[start:])
    return tokens


def header_end(text: str) -> int:
    """Two-paragraph introductory header boundary (through second literal blank line `\\n\\n`)."""
    first = text.find("\n\n")
    second = text.find("\n\n", first + 2) if first >= 0 else -1
    if second < 0:
        raise RuleFailure("header_two_paragraph_boundary")
    return second + 2


def token_measurement(records: list[dict[str, str]], text: str) -> dict[str, Any]:
    """Gold-free monotonic earliest-unused token containment and coverage measurement."""
    boundary = header_end(text)
    tokens = word_tokens(normalize_document(text))
    prefix = len(word_tokens(normalize_document(text[:boundary])))
    denominator = len(tokens) - prefix
    if not denominator:
        raise RuleFailure("document_body_word_tokens_nonempty")
    positions: dict[str, list[int]] = defaultdict(list)
    for i, token in enumerate(tokens):
        positions[token].append(i)
    payloads = [word_tokens(r["text"]) for r in records]
    if count := sum(not p for p in payloads):
        raise RuleFailure("text_word_tokens_nonempty", count)
    candidates = [
        [p for p in positions[t[0]] if tokens[p : p + len(t)] == t]
        for t in payloads
    ]
    if count := sum(not c for c in candidates):
        raise RuleFailure("text_token_containment", count)
    occupied = bytearray(len(tokens))
    spans: list[list[int]] = []
    overlaps = 0
    for payload, starts in zip(payloads, candidates, strict=True):
        for start in starts:
            end = start + len(payload)
            if not any(occupied[start:end]):
                occupied[start:end] = b"\1" * len(payload)
                spans.append([start, end])
                break
        else:
            overlaps += 1
    if overlaps:
        raise RuleFailure("text_token_overlap", overlaps)
    numerator = sum(occupied[prefix:])
    return {
        "coverage": numerator / denominator,
        "covered_tokens": numerator,
        "body_tokens": denominator,
        "maximum_record_fraction": max(map(len, payloads), default=0) / denominator,
        "oversize_records": sum(len(t) > MAXIMUM_RECORD_FRACTION * denominator for t in payloads),
        "spans": spans,
    }


def coverage(records: list[dict[str, str]], text: str) -> float:
    return float(token_measurement(records, text)["coverage"])


def validate_record_schema(records: list[Any]) -> None:
    """Raise RuleFailure if a row cannot be scored as a record."""
    if count := sum(not isinstance(r, dict) or set(r) != {"user", "date", "text"} for r in records):
        raise RuleFailure("record_keys_user_date_text", count)
    if count := sum(not all(isinstance(v, str) for v in r.values()) for r in records):
        raise RuleFailure("record_fields_strings", count)


def validate_records(records: Any, text: str) -> tuple[list[dict[str, str]], float]:
    if not isinstance(records, list):
        raise RuleFailure("records_list")
    if len(records) < MINIMUM_RECORDS:
        raise RuleFailure("records_minimum_2", MINIMUM_RECORDS - len(records))
    if len(records) > MAXIMUM_RECORDS:
        raise RuleFailure("records_maximum_100000", len(records) - MAXIMUM_RECORDS)
    validate_record_schema(records)
    if count := sum(not r["user"].strip() for r in records):
        raise RuleFailure("nonempty_user", count)
    invalid_dates = 0
    for row in records:
        try:
            if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", row["date"]):
                raise ValueError
            date.fromisoformat(row["date"])
        except ValueError:
            invalid_dates += 1
    if invalid_dates:
        raise RuleFailure("iso_date_YYYY_MM_DD", invalid_dates)
    if count := sum(not r["text"].strip() for r in records):
        raise RuleFailure("nonempty_text", count)
    measured = token_measurement(records, text)
    if measured["oversize_records"]:
        raise RuleFailure("single_record_over_calibrated_cap", measured["oversize_records"])
    if measured["coverage"] < COVERAGE_THRESHOLD:
        raise RuleFailure(
            "text_token_coverage_below_T",
            math.ceil(COVERAGE_THRESHOLD * measured["body_tokens"]) - measured["covered_tokens"],
        )
    return [dict(r) for r in records], float(measured["coverage"])


def execute(source: str, text: str, *, timeout: int = 5) -> list[dict[str, str]]:
    res = sandbox_run(source, text, timeout=timeout)
    if res.get("failure") is not None:
        raise ValueError(f"extractor execution failed ({res['failure']}): {res.get('detail', '')}")
    return res["records"]


def validate(source: str, text: str, *, timeout: int = 5) -> dict[str, Any]:
    """Run AST gate + sandbox execution + gold-free record validation (no gold/labels needed)."""
    try:
        check_code(source, fn_name="extract")
    except Exception:
        return {
            "valid": False,
            "message": "extractor_source_gate: count=1",
            "records": [],
            "coverage": None,
        }
    res = sandbox_run(source, text, timeout=timeout)
    if res.get("failure") is not None:
        return {
            "valid": False,
            "message": f"extractor_{res['failure']}: count=1",
            "records": [],
            "coverage": None,
        }
    raw_records = res["records"]
    try:
        clean, cov = validate_records(raw_records, text)
        return {
            "valid": True,
            "message": "accepted",
            "records": clean,
            "coverage": cov,
        }
    except Exception as exc:
        msg = str(exc) if isinstance(exc, RuleFailure) else "validator_internal: count=1"
        partial_cov = None
        # Still compute raw coverage if records are well-typed dicts (useful for Goodhart proxy analysis)
        if isinstance(raw_records, list) and all(
            isinstance(r, dict) and isinstance(r.get("text"), str) for r in raw_records
        ):
            try:
                partial_cov = float(token_measurement(raw_records, text)["coverage"])
            except Exception:
                partial_cov = None
        return {
            "valid": False,
            "message": msg[:250],
            "records": raw_records if isinstance(raw_records, list) else [],
            "coverage": partial_cov,
        }
