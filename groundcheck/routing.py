"""Copy the closest sentence when both local readers accept it. Otherwise ask for passage IDs."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Sequence
from math import isfinite, sqrt

from .cascade import repair
from .references import Passage, passages
from .schema import parse_json_obj
from .scripts.overlap import tokens

Vote = Callable[[str, str, str], tuple[float, float]]


def cosine(text: str, claim: str) -> float:
    """Cosine of case-folded alphanumeric term counts. Preserve input order on ties."""
    a, b = (Counter(tokens(t)) for t in (text, claim))
    norm = sqrt(sum(c * c for c in a.values()) * sum(c * c for c in b.values()))
    return sum(c * b[k] for k, c in a.items()) / norm if norm else 0.0


def local_choice(options: list[Passage], claim: str) -> Passage | None:
    return max(options, key=lambda p: cosine(p.quote, claim), default=None)


def use_local(scores: Sequence[float], threshold: float = 0.5) -> bool:
    """Both readers must give this probability to the original verdict on the same passage."""
    if len(scores) != 2 or any(
        type(p) not in (int, float) or not isfinite(p) or not 0 <= p <= 1 for p in (*scores, threshold)
    ):
        raise ValueError("Expected two probabilities and a threshold in [0, 1]")
    return min(scores) >= threshold


def route(raw: str, claim: str, docs: dict[str, str], readers: Vote, selector: Callable[[], str]) -> str:
    """Call readers(premise, hypothesis, verdict) only on a broken citation. Keep the initial verdict."""

    def choose() -> str:
        original = parse_json_obj(raw)
        verdict = original["verdict"].strip().upper()
        best = local_choice(passages(docs), claim)
        if best is None or not use_local(readers(best.quote, claim, verdict)):
            return selector()
        return json.dumps({"verdict": verdict, "evidence": [{"doc_id": best.doc_id, "quote": best.quote}]})

    return repair(raw, docs, choose)
