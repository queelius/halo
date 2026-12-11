"""Tests for the frozen evidence intervention."""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import pytest

from groundcheck import VERDICTS, GroundCheckItem, build_messages, verify_prediction
from groundcheck.evidence_missing import build_items as build_missing
from groundcheck.evidence_swap import build_items, summarize_triplets


def _oracle(item: GroundCheckItem) -> str:
    evidence = []
    for doc, anchors in item.gold_anchors_by_doc.items():
        lines = [line for line in item.docs[doc].splitlines() if all(a in line for a in anchors)]
        assert len(lines) == 1
        evidence.append({"doc_id": doc, "quote": lines[0]})
    return json.dumps(
        {
            "verdict": item.verdict,
            "evidence": evidence,
            "conflict_detail": f"claimed: {item.claimed_value} vs documented: {item.doc_value}"
            if item.verdict == "CONTRADICTED"
            else "",
            "answer": "This is the result of the direct lookup.",
        }
    )


@pytest.mark.parametrize("generator", [build_items, build_missing])
def test_intervention_keeps_claim_and_vocabulary_fixed(generator) -> None:
    items = generator()
    groups = defaultdict(list)
    assert len(items) == len({it.problem_id for it in items}) == 360
    assert len({it.claim for it in items}) == 120
    assert len({it.regime for it in items}) == 4
    assert set(Counter(it.regime for it in items).values()) == {90}
    assert items == generator()
    for it in items:
        groups[it.claim].append(it)
        assert it.problem_id not in build_messages(it)[1]["content"]
        assert verify_prediction(_oracle(it), it).strict_grounded_ok
    for triplet in groups.values():
        assert {it.verdict for it in triplet} == set(VERDICTS)
        assert len({tuple(it.docs.values()) for it in triplet}) == 3
        for it in triplet:
            assert {doc: Counter(text.split()) for doc, text in it.docs.items()} == {
                doc: Counter(text.split()) for doc, text in triplet[0].docs.items()
            }
        yes, no, unknown = (next(it for it in triplet if it.verdict == verdict) for verdict in VERDICTS)
        assert no.claimed_value in yes.claim and no.claimed_value in " ".join(unknown.docs.values())
        assert not verify_prediction(_oracle(yes), no).strict_grounded_ok
        assert not verify_prediction(_oracle(no), unknown).strict_grounded_ok


def test_summary_keys_pairs_and_fails_on_partial_or_wrong_data() -> None:
    items = build_items()
    samples = [
        {"problem_id": item.problem_id, "verdict_ok": True, "strict_grounded_ok": True} for item in reversed(items)
    ]
    samples[0]["strict_grounded_ok"] = False
    out = summarize_triplets(items, samples)
    assert out["overall"] == {"claims": 120, "all_verdicts": 120, "all_strict": 119}
    assert sum(v["all_strict"] for v in out["by_regime"].values()) == 119
    with pytest.raises(ValueError):
        summarize_triplets(items, samples[1:])
    with pytest.raises(ValueError):
        summarize_triplets(items, [*samples, samples[0]])
    with pytest.raises(ValueError):
        summarize_triplets(items[:-1], samples[1:])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
