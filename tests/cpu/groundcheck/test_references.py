"""A renderer copies the selected source exactly and never infers a missing reference."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from groundcheck import GroundCheckItem, load_jsonl, save_jsonl
from groundcheck.reference_eval import evaluate, main
from groundcheck.references import messages, passages, render, segments
from groundcheck.scripts.reference_coverage import coverage, feasible

DOC = "An account's default review period is 45 days."
ITEM = GroundCheckItem(
    "id",
    "test",
    "example",
    "",
    "SUPPORTED",
    "The review period is 45 days.",
    {"DOC 1": DOC},
    gold_anchors_by_doc={"DOC 1": ["45 days"]},
)
RAW = json.dumps(
    {"verdict": "SUPPORTED", "evidence": ["P001"], "answer": "The source says 45 days.", "conflict_detail": ""}
)


def test_copy_invariant_and_presentation_order() -> None:
    docs = {"DOC 1": "α\n  β. " * 160, "DOC 2": "No spaces" + ("x" * 700)}
    choices = passages(docs)
    assert [p.ref for p in choices] == [f"P{i:03d}" for i in range(1, len(choices) + 1)]
    for name, text in docs.items():
        parts = segments(text)
        assert "".join("".join(parts).split()) == "".join(text.split())
        assert parts == [p.quote for p in choices if p.doc_id == name]
        assert all(20 <= len(p) <= 320 and p in text for p in parts)
    for reverse in (True, False):
        request = messages("claim", choices, reverse=reverse)
        content = request[1]["content"]
        assert content.index("[DOC 1]") < content.index("[DOC 2]")
        assert (content.index("[P001]") > content.index("[P002]")) == reverse
        assert all(f"[{p.ref}] {p.quote}" in content for p in choices)
    assert render(RAW, choices) is not None
    out = json.loads(render(RAW, choices))
    assert out["evidence"] == [{"doc_id": "DOC 1", "quote": choices[0].quote}]


def test_invalid_reference_fails_closed() -> None:
    choices = passages(ITEM.docs)
    for evidence in (None, ["wrong"], ["P001", "P999"], [True], [{"ref": "P001"}]):
        assert render(json.dumps({**json.loads(RAW), "evidence": evidence}), choices) is None
    assert render("free text", choices) is None
    assert feasible(ITEM, []) is None
    assert feasible(ITEM, choices) == 1
    report = coverage([ITEM, replace(ITEM, verdict="UNVERIFIABLE")])
    assert report["admit_evidence"] == report["require_evidence"] == 1


def test_eval_inputs_are_blind_and_bad_refs_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []

    def fake(api, model, prompt, **kwargs):
        assert kwargs == {"max_tokens": 1024, "temperature": 0.0, "seed": 42, "enable_thinking": False}
        seen.append(prompt)
        return {"content": RAW, "finish_reason": "stop"}

    monkeypatch.setattr("groundcheck.reference_eval._call_chat_completion", fake)
    args = {"api_base": "api", "model": "model", "seed": 42, "reverse": False, "concurrency": 1}
    changed = replace(ITEM, problem_id="other", host="secret", verdict="CONTRADICTED", gold_doc_ids=["DOC 2"])
    a, b = evaluate([ITEM, changed], **args)
    assert seen[0] == seen[1]
    assert a["strict_grounded_ok"] and not b["strict_grounded_ok"]
    monkeypatch.setattr(
        "groundcheck.reference_eval._call_chat_completion",
        lambda *a, **kw: {"content": RAW.replace("P001", "P100"), "finish_reason": "stop"},
    )
    bad = evaluate([ITEM], **args)[0]
    assert bad["unresolved"] and not bad["strict_grounded_ok"] and bad["content"] == ""
    monkeypatch.setattr(
        "groundcheck.reference_eval._call_chat_completion", lambda *a, **kw: {"finish_reason": "error"}
    )
    with pytest.raises(ValueError):
        evaluate([ITEM], **args)


def test_cli_saves_all_seeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "report.json"
    dataset = tmp_path / "input.jsonl"
    save_jsonl(dataset, [ITEM.to_dict()])
    monkeypatch.setattr(
        "groundcheck.reference_eval._call_chat_completion", lambda *a, **kw: {"content": RAW, "finish_reason": "stop"}
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "reference_eval",
            "--api-base",
            "test",
            "--dataset",
            str(dataset),
            "--reverse",
            "--seeds",
            "42",
            "137",
            "--output",
            str(output),
            "--save-predictions",
            str(tmp_path / "out.jsonl"),
        ],
    )
    main()
    assert set(json.loads(output.read_text())["per_seed"]) == {"42", "137"}
    for seed in (42, 137):
        rows = load_jsonl(tmp_path / f"out_s{seed}.jsonl")
        assert rows[0]["strict_grounded_ok"] and rows[0]["raw_content"] == RAW


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
