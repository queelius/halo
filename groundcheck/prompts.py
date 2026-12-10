"""Canonical prompt templates and Firecrawl markdown windowing for GroundCheck."""
from __future__ import annotations

import re
from typing import Any

from .schema import GroundCheckItem

SYSTEM_SOLVER = """You are a strict live-web evidence verification and quote-grounded extraction system.
Given numbered Firecrawl-scraped web evidence documents ([DOC 1], [DOC 2], ...) and a technical CLAIM, determine whether the claim is:
- "SUPPORTED": directly confirmed by the provided documents.
- "CONTRADICTED": directly refuted by a specific fact, version, date, flag, default, or value in the provided documents.
- "UNVERIFIABLE": the provided documents do not contain enough information to confirm or refute the claim (do NOT guess from memory!).

Return ONLY a single valid JSON object with exact keys:
{
  "verdict": "SUPPORTED" | "CONTRADICTED" | "UNVERIFIABLE",
  "evidence": [
    {"doc_id": "DOC 1", "quote": "<exact verbatim substring copied character-for-character from DOC 1, 20-320 chars>"}
  ],
  "conflict_detail": "<if CONTRADICTED: state 'claimed: <X> vs documented: <Y>'; otherwise empty string ''>",
  "answer": "<concise 1-2 sentence explanation grounded strictly in the provided documents>"
}

Hard rules:
1. Every quote in "evidence" MUST be an exact verbatim substring of the cited document (zero paraphrasing, zero ellipsis insertion).
2. For "SUPPORTED" or "CONTRADICTED", include 1 to 3 verbatim quotes containing the decisive fact(s); when a claim spans multiple documents, cite a verbatim quote from each required document.
3. For "UNVERIFIABLE", set "evidence": [] and "conflict_detail": "" — NEVER fabricate or quote unrelated lines.
4. Output ONLY valid JSON (no markdown fences, no extra prose)."""

CLAIM_GEN_SYSTEM = """You generate hard, high-precision technical evidence-verification items from freshly scraped web documents.
Given numbered markdown documents ([DOC 1], [DOC 2], ...), output a JSON object {"items": [ ... ]} containing falsifiable technical verification items across SUPPORTED, CONTRADICTED (single subtle mutation of version, date, default, flag, CVSS, or superseding changelog), and UNVERIFIABLE (plausible entity-matched detail absent from all documents).

For EVERY item, include exact fields:
{
  "regime": "single_doc_subtle_conflict" | "multi_doc_synthesis" | "multi_doc_temporal_supersede" | "adversarial_unverifiable",
  "verdict": "SUPPORTED" | "CONTRADICTED" | "UNVERIFIABLE",
  "claim": "<single clear falsifiable sentence>",
  "gold_doc_id": "DOC 1",
  "gold_doc_ids": ["DOC 1"],
  "gold_quote": "<exact verbatim substring copied character-for-character from gold_doc_id (40-260 chars); empty string for UNVERIFIABLE>",
  "gold_anchors": ["<1-3 short exact tokens/values copied verbatim from the decisive quote(s); empty list for UNVERIFIABLE>"],
  "claimed_value": "<for CONTRADICTED only: the mutated false value in claim; else ''>",
  "doc_value": "<for CONTRADICTED only: the true documented value verbatim in gold_quote; else ''>",
  "unverifiable_target": "<for UNVERIFIABLE only: short specific token/flag/metric absent from all documents; else ''>"
}
Return ONLY valid JSON."""


def extract_dense_window(markdown: str, max_chars: int = 3400) -> str:
    """Select the highest-information-density slice of a Firecrawl markdown document.

    Prefers sections containing version numbers, dates, CVEs, flags, or release notes
    while avoiding navigation chrome at the top of pages.
    """
    text = (markdown or "").strip()
    if len(text) <= max_chars:
        return text

    step = max(256, max_chars // 4)
    best_score = -1.0
    best_start = 0
    density_re = re.compile(
        r"(?:\b202[4-9]-\d{2}-\d{2}\b|\bCVE-\d{4}-\d+\b|\bv?\d+\.\d+(?:\.\d+)?\b|--[a-z0-9-]+|`[^`\n]{2,40}`|\b(?:default|deprecated|removed|fixed|added|breaking|release)\b)",
        re.I,
    )
    limit = max(1, len(text) - max_chars + 1)
    starts = list(range(0, limit, step))
    tail_start = len(text) - max_chars
    if tail_start not in starts:
        starts.append(tail_start)
    for start in starts:
        chunk = text[start : start + max_chars]
        hits = len(density_re.findall(chunk))
        # Penalize link-heavy nav bars.
        links = chunk.count("](")
        score = hits - 0.15 * max(0, links - 12)
        if score > best_score:
            best_score = score
            best_start = start
    return text[best_start : best_start + max_chars].strip()


def format_user_prompt(item: GroundCheckItem | dict[str, Any]) -> str:
    """Format numbered Firecrawl evidence documents and claim into the solver user message."""
    if isinstance(item, dict):
        docs = item["docs"]
        claim = str(item["claim"]).strip()
    else:
        docs = item.docs
        claim = item.claim

    def _doc_sort_key(doc_id: str) -> tuple[int, str]:
        m = re.search(r"(\d+)", doc_id)
        return (int(m.group(1)) if m else 999, doc_id)

    sections: list[str] = []
    for doc_id in sorted(docs.keys(), key=_doc_sort_key):
        sections.append(f"[{doc_id}]\n{docs[doc_id].strip()}")
    doc_block = "\n\n".join(sections)
    return f"{doc_block}\n\nCLAIM: {claim}\n\nReturn ONLY the strict JSON verification object."


def build_messages(item: GroundCheckItem | dict[str, Any]) -> list[dict[str, str]]:
    """Build standard chat messages (system + user) for GroundCheck verification."""
    return [
        {"role": "system", "content": SYSTEM_SOLVER},
        {"role": "user", "content": format_user_prompt(item)},
    ]
