"""The optional second request is lazy, conservative and cannot edit a verdict or its explanation."""

from __future__ import annotations

import json

import pytest

from groundcheck import GroundCheckItem
from groundcheck.cascade import combine, repair, replay, valid_citations

SOURCE = "The number of rows per batch is 512."
ITEM = GroundCheckItem("id", "web", "host", "", "SUPPORTED", "Claim", {"DOC 1": SOURCE})
ANSWER = {"verdict": "SUPPORTED", "answer": "Original answer.", "conflict_detail": "", "evidence": []}
CITATION = {"doc_id": "DOC 1", "quote": SOURCE}
DIRECT = json.dumps(ANSWER)
SELECTED = json.dumps({**ANSWER, "evidence": [CITATION], "answer": "Selector explanation."})


def _row(content: str) -> dict:
    return {
        "content": content,
        "finish_reason": "stop",
        "split": "web",
        "problem_id": "id",
        "completion_tokens": 30,
        "prompt_tokens": 80,
    }


def test_never_select_for_valid_evidence_or_abstention() -> None:
    assert valid_citations([CITATION], ITEM.docs)
    for response in (SELECTED, "invalid", json.dumps({**ANSWER, "verdict": "UNVERIFIABLE"})):
        assert repair(response, ITEM.docs, lambda: pytest.fail("unneeded request")) == response
    for evidence in (
        [CITATION] * 4,
        [{}],
        [{"doc_id": "DOC 2", "quote": SOURCE}],
        [None],
        [],
        [{"doc_id": "DOC 1", "quote": "bad"}],
    ):
        assert not valid_citations(evidence, ITEM.docs)


def test_keep_direct_response_when_selector_disagrees() -> None:
    for candidate in (
        "invalid",
        DIRECT,
        SELECTED.replace("SUPPORTED", "CONTRADICTED"),
        SELECTED.replace("512", "125"),
    ):
        assert repair(DIRECT, ITEM.docs, lambda c=candidate: c) == DIRECT
    result = repair(DIRECT, ITEM.docs, lambda: SELECTED)
    assert json.loads(result) == {**ANSWER, "evidence": [CITATION]}


def test_replayed_request_charges_only_triggered_inputs() -> None:
    direct = _row(DIRECT)
    answer = combine(ITEM, direct, lambda: _row(SELECTED))
    assert answer["requested"] and answer["replaced"] and answer["strict_grounded_ok"]
    assert answer["completion_tokens"] == 60
    assert answer["prompt_tokens"] == 160
    assert replay([ITEM], [direct], [_row(SELECTED)]) == [answer]
    unchanged = replay([ITEM], [_row(SELECTED)], [direct])[0]
    assert not unchanged["requested"] and unchanged["completion_tokens"] == 30
    with pytest.raises(ValueError):
        replay([ITEM], [direct], [])
    with pytest.raises(ValueError):
        combine(ITEM, direct, lambda: {"finish_reason": "error"})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
