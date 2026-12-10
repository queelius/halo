"""Stdlib-only data schemas and JSON/text helpers for GroundCheck."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

VERDICTS: tuple[str, ...] = ("SUPPORTED", "CONTRADICTED", "UNVERIFIABLE")

REGIMES: tuple[str, ...] = (
    "single_doc_subtle_conflict",
    "multi_doc_synthesis",
    "multi_doc_temporal_supersede",
    "adversarial_unverifiable",
)


def normalize_ws(text: str | None) -> str:
    """Collapse consecutive whitespace to a single space and strip ends."""
    return re.sub(r"\s+", " ", (text or "").strip())


def parse_json_obj(text: str | None) -> dict[str, Any] | None:
    """Extract and parse the first/outermost JSON object from raw model output."""
    s = (text or "").strip()
    if not s:
        return None
    # Strip <think>...</think> blocks if a reasoning trace leaked into content.
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, re.S)
    if fence:
        s = fence.group(1)
    else:
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end > start:
            s = s[start : end + 1]
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


@dataclass(frozen=True)
class EvidenceQuote:
    """Single document-grounded verbatim quote cited by a solver."""

    doc_id: str
    quote: str

    def to_dict(self) -> dict[str, str]:
        return {"doc_id": self.doc_id, "quote": self.quote}


@dataclass(frozen=True)
class GroundCheckItem:
    """Single deterministically verifiable GroundCheck problem instance."""

    problem_id: str
    split: str
    host: str
    url: str
    verdict: str
    claim: str
    docs: dict[str, str]
    regime: str = "single_doc_subtle_conflict"
    gold_doc_id: str = "DOC 1"
    gold_doc_ids: list[str] = field(default_factory=list)
    gold_quote: str = ""
    gold_anchors: list[str] = field(default_factory=list)
    gold_anchors_by_doc: dict[str, list[str]] = field(default_factory=dict)
    claimed_value: str = ""
    doc_value: str = ""
    unverifiable_target: str = ""

    def required_docs(self) -> list[str]:
        """Return ordered list of required document IDs for SUPPORTED/CONTRADICTED items."""
        if self.verdict == "UNVERIFIABLE":
            return []
        if self.gold_doc_ids:
            return list(dict.fromkeys(d.strip() for d in self.gold_doc_ids if d.strip()))
        if self.gold_anchors_by_doc:
            return list(dict.fromkeys(k.strip() for k in self.gold_anchors_by_doc if k.strip()))
        if self.gold_doc_id and self.gold_doc_id.strip():
            return [self.gold_doc_id.strip()]
        return ["DOC 1"]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GroundCheckItem:
        verdict = str(data.get("verdict") or "").strip().upper()
        if verdict not in VERDICTS:
            raise ValueError(f"Invalid verdict {verdict!r} in item {data.get('problem_id')!r}")
        docs_raw = data.get("docs") or {}
        if not isinstance(docs_raw, dict) or not docs_raw:
            raise ValueError(f"Item {data.get('problem_id')!r} missing non-empty 'docs' map")
        docs = {str(k).strip(): str(v) for k, v in docs_raw.items()}
        regime = str(data.get("regime") or "").strip()
        if not regime:
            if verdict == "UNVERIFIABLE":
                regime = "adversarial_unverifiable"
            elif len(docs) > 1 and verdict == "SUPPORTED":
                regime = "multi_doc_synthesis"
            elif len(docs) > 1 and verdict == "CONTRADICTED":
                regime = "multi_doc_temporal_supersede"
            else:
                regime = "single_doc_subtle_conflict"
        raw_doc_ids = data.get("gold_doc_ids") or data.get("required_docs") or []
        gold_doc_ids = [str(x).strip() for x in raw_doc_ids if str(x).strip()]
        raw_anchors_by_doc = data.get("gold_anchors_by_doc") or {}
        gold_anchors_by_doc = {
            str(k).strip(): [str(a) for a in v if str(a).strip()]
            for k, v in raw_anchors_by_doc.items()
            if isinstance(v, list)
        }
        return cls(
            problem_id=str(data.get("problem_id") or data.get("id") or ""),
            split=str(data.get("split") or "eval_ood"),
            host=str(data.get("host") or ""),
            url=str(data.get("url") or ""),
            verdict=verdict,
            claim=str(data.get("claim") or "").strip(),
            docs=docs,
            regime=regime,
            gold_doc_id=str(data.get("gold_doc_id") or "DOC 1").strip(),
            gold_doc_ids=gold_doc_ids,
            gold_quote=str(data.get("gold_quote") or ""),
            gold_anchors=[str(a) for a in (data.get("gold_anchors") or []) if str(a).strip()],
            gold_anchors_by_doc=gold_anchors_by_doc,
            claimed_value=str(data.get("claimed_value") or ""),
            doc_value=str(data.get("doc_value") or ""),
            unverifiable_target=str(data.get("unverifiable_target") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VerificationResult:
    """Deterministic grading breakdown for a single prediction."""

    parse_ok: bool
    verdict_ok: bool
    quote_verbatim_ok: bool
    raw_exact_match_ok: bool
    fabricated_quote: bool
    required_docs_ok: bool
    anchor_hit_ok: bool
    conflict_ok: bool
    abstention_ok: bool
    strict_grounded_ok: bool
    reward: float
    pred_verdict: str | None = None
    n_quotes: int = 0
    n_valid_quotes: int = 0
    failure_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read newline-delimited JSON objects from disk."""
    p = Path(path)
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def save_jsonl(path: Path | str, rows: list[dict[str, Any]]) -> None:
    """Write newline-delimited JSON objects to disk."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
