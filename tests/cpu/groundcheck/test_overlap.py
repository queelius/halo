"""Lexical overlap is measured against individual messages, not concatenated rows."""

from __future__ import annotations

import json

import pytest

from groundcheck import build_messages
from groundcheck.scripts.overlap import nearest, shingles, teacher_quotes, training_claim


def test_exact_shingles_and_coverage() -> None:
    assert shingles("A  BRIGHT, red...pear!", 3) == {("a", "bright", "red"), ("bright", "red", "pear")}
    full = nearest(["a bright red pear", "green grape"], ["a bright red pear"], 3)
    assert full["max_jaccard"] == full["max_coverage"] == 1.0
    assert full["all_ngrams_reused"] == 1
    partial = nearest(["a bright red", "bright red pear"], ["a bright red pear"], 3)
    assert partial["max_jaccard"] == partial["max_coverage"] == 0.5
    assert partial["all_ngrams_reused"] == 0
    with pytest.raises(ValueError):
        nearest(["a b c"], ["a"], 3)
    with pytest.raises(ValueError):
        shingles("first second", 0)


def test_split_claim_roundtrip_and_teacher_provenance() -> None:
    example = {
        "claim": "A claim.",
        "docs": {"DOC 1": "The default scale\n  is thirty points.", "DOC 2": "A second excerpt."},
    }
    prompt = build_messages(example)
    assert training_claim(prompt[1]["content"]) == (example["claim"], example["docs"])
    with pytest.raises(ValueError):
        training_claim("unknown format")
    answer = {
        "verdict": "SUPPORTED",
        "evidence": [{"doc_id": "DOC 1", "quote": "The default scale is thirty points."}],
    }
    rows = [{"messages": [*prompt, {"role": "assistant", "content": json.dumps(answer)}]}]
    out = teacher_quotes(rows)
    assert out["all_literal"] == 0 and out["all_normalized"] == 1 and out["all_in_prompt_range"] == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
