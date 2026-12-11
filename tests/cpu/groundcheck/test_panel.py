"""A blinded citation check neither reveals model verdicts nor drops missing votes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from groundcheck import GroundCheckItem
from groundcheck.scripts.label_check import build_request
from groundcheck.scripts.panel_summary import READERS, ordered_votes, summarize
from groundcheck.scripts.quote_panel import archive_runs, quote_inputs

TEXT = "The inaugural release of topic 101 was announced in 2019."
ITEM = GroundCheckItem("x", "split_a", "", "", "SUPPORTED", "Release of topic 101 occurred in 2019.", {"DOC 1": TEXT})


def _response(item: GroundCheckItem = ITEM, evidence: str = TEXT) -> dict:
    payload = {
        "verdict": "SUPPORTED",
        "answer": "Conceal this explanation.",
        "evidence": [{"doc_id": "DOC 1", "quote": evidence}],
    }
    return {"split": item.split, "problem_id": item.problem_id, "content": json.dumps(payload)}


def test_strip_and_deduplicate() -> None:
    item = replace(ITEM, split="split_b", verdict="UNVERIFIABLE")
    row = _response()
    runs = {"first": [row, _response(item)], "second": [_response(item), row]}
    queries, index = quote_inputs([ITEM, item], runs)
    assert len(queries) == 1
    assert len(index) == 2
    assert all(r["quote_key"] == queries[0].problem_id for r in index)
    body = build_request(queries[0], "model")["messages"][1]["content"]
    assert json.loads(body) == {"claim": ITEM.claim, "excerpts": {"Passage 1 (DOC 1)": TEXT}}
    assert not quote_inputs([ITEM], {"first": [_response(evidence="An altered quote is invalid.")]})[0]
    with pytest.raises(ValueError, match="Duplicate"):
        quote_inputs([ITEM, ITEM], runs)
    with pytest.raises(ValueError, match="one prediction"):
        quote_inputs([ITEM], runs)


def test_invalid_vote_is_not_counted_as_agreement() -> None:
    runs = {"base_nothink": [_response(evidence="A fabricated quote.")], "final_nothink": [_response()]}
    votes = {key: {m: [ITEM.verdict] for m in READERS} for key in ("full", "quotes")}
    result = summarize([ITEM], runs, votes)
    assert result["both_readers"]["both_match"] == 1
    assert result["evidence_required"]["strict_and_quote_agreement"]["base_to_final"]["wins"] == 1
    votes["quotes"][READERS[0]][0] = None
    result = summarize([ITEM], runs, votes)
    assert result["evidence_required"]["strict_and_quote_agreement"]["base_to_final"]["wins"] == 0
    votes["full"][READERS[0]][0] = None
    result = summarize([ITEM], runs, votes)
    assert result["both_readers"]["missing_or_invalid"] == 1
    assert result["evidence_required_full_agreement"]["items"] == 0
    assert result["all"]["strict"]["base_to_final"]["wins"] == 1


def test_check_response_provenance(tmp_path: Path) -> None:
    model = READERS[0]
    expected = hashlib.sha256(json.dumps(build_request(ITEM, model), ensure_ascii=False).encode()).hexdigest()
    row = {
        "split": ITEM.split,
        "problem_id": ITEM.problem_id,
        "output": json.dumps({"verdict": ITEM.verdict}),
        "model": model,
        "label": ITEM.verdict,
        "finish": "stop",
        "request_sha256": expected,
    }
    assert ordered_votes([ITEM], [row], model) == ["SUPPORTED"]
    assert ordered_votes([ITEM], [{**row, "finish": "length"}], model) == [None]
    with pytest.raises(ValueError, match="identity"):
        ordered_votes([ITEM], [row], READERS[1])
    with pytest.raises(ValueError, match="Mismatched"):
        ordered_votes([ITEM], [{**row, "label": "CONTRADICTED"}], model)
    bad_file = tmp_path / "fake.tar.gz"
    bad_file.write_bytes(b"test")
    with pytest.raises(ValueError, match="Unexpected prediction archive"):
        archive_runs(bad_file)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
