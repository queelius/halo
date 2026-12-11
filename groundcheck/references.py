"""Let a solver point to a passage and have the caller copy the cited source text."""

from __future__ import annotations

import json
from dataclasses import dataclass

from .schema import parse_json_obj

REFERENCE_SYSTEM = """You are a strict live-web evidence verification and quote-grounded extraction system.
Given numbered Firecrawl-scraped web evidence documents and a technical CLAIM, determine whether the claim is:
- "SUPPORTED": directly confirmed by the provided documents.
- "CONTRADICTED": directly refuted by a specific fact, version, date, flag, default, or value in the provided documents.
- "UNVERIFIABLE": the provided documents do not contain enough information to confirm or refute the claim (do NOT guess from memory!).

Return ONLY a single valid JSON object with these exact keys:
{
  "verdict": "SUPPORTED" | "CONTRADICTED" | "UNVERIFIABLE",
  "evidence": ["P001"],
  "conflict_detail": "<if CONTRADICTED: state 'claimed: <X> vs documented: <Y>'; otherwise empty string ''>",
  "answer": "<concise 1-2 sentence explanation grounded strictly in the provided documents>"
}

Hard rules:
1. Each passage starts with its ID in brackets. Select the exact passage IDs and put only the IDs as strings
   in the evidence list. The client will quote the selected passages verbatim. P001 above is only an example.
2. For SUPPORTED or CONTRADICTED, select 1 to 3 passages containing the decisive facts. When the claim spans documents, include evidence from each required document.
3. For UNVERIFIABLE, set "evidence": [] and "conflict_detail": "".
4. Output ONLY valid JSON (no markdown fences, no extra prose)."""


@dataclass(frozen=True)
class Passage:
    ref: str
    doc_id: str
    quote: str


def segments(text: str) -> list[str]:
    """Partition the visible source into short, nonoverlapping substrings with no rewriting."""
    text = text.strip()
    parts = []
    while len(text) > 320:
        stops = [text.rfind(mark, 128, 256) for mark in ("\n", ". ", "? ", "! ")]
        last = max(stops)
        if last < 0:
            last = text.rfind(" ", 128, 256)
        cut = last + 1 if last >= 0 else 256
        parts.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        parts.append(text)
    return parts


def passages(docs: dict[str, str]) -> list[Passage]:
    parts = [(name, s) for name, text in docs.items() for s in segments(text)]
    return [Passage(f"P{i:03d}", name, s) for i, (name, s) in enumerate(parts, 1)]


def messages(claim: str, options: list[Passage], *, reverse: bool = False) -> list[dict[str, str]]:
    blocks = []
    for doc in dict.fromkeys(p.doc_id for p in options):
        section = [f"[{p.ref}] {p.quote}" for p in options if p.doc_id == doc]
        if reverse:
            section.reverse()
        blocks.append(f"[{doc}]\n" + "\n".join(section))
    content = "\n\n".join(blocks) + f"\n\nCLAIM: {claim}\n\nReturn ONLY the strict JSON verification object."
    return [{"role": "system", "content": REFERENCE_SYSTEM}, {"role": "user", "content": content}]


def render(text: str, options: list[Passage]) -> str | None:
    """Resolve user-visible IDs only. Unknown IDs and malformed evidence are invalid responses."""
    parsed = parse_json_obj(text)
    if parsed is None or not isinstance(parsed.get("evidence"), list):
        return None
    lookup = {p.ref: p for p in options}
    refs = parsed["evidence"]
    if any(not isinstance(ref, str) or ref not in lookup for ref in refs):
        return None
    parsed["evidence"] = [{"doc_id": lookup[ref].doc_id, "quote": lookup[ref].quote} for ref in refs]
    return json.dumps(parsed, ensure_ascii=False)
