"""The follow-up varies only the common instruction, never the labels or decisions."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from groundcheck import build_messages
from groundcheck.evidence_missing import build_items
from groundcheck.recheck import CHECKLIST, messages, score_one


def test_missing_means_no_target_property() -> None:
    for item in build_items():
        assert "unspecified" not in item.claim
        assert "unspecified" not in " ".join(item.docs.values())
        if item.verdict == "UNVERIFIABLE" and item.regime in ("table", "prose"):
            name = item.claim.split()[4]
            assert name.startswith("Orchid-")
            relevant = [line for line in item.docs["DOC 1"].splitlines() if name in line]
            assert len(relevant) == 1 and "request timeout" in relevant[0]
        if item.regime == "table" and item.verdict != "UNVERIFIABLE":
            lines = item.docs["DOC 1"].splitlines()
            selected = [line for line in lines if all(key in line for key in item.gold_anchors_by_doc["DOC 1"])]
            assert len(selected) == 1 and len(selected[0].strip("| ")) >= 20


def test_same_generic_instruction_everywhere(monkeypatch: pytest.MonkeyPatch) -> None:
    item = next(q for q in build_items() if q.verdict == "UNVERIFIABLE")
    pair = build_messages(item)
    assert messages(item)[0]["content"] == pair[0]["content"] + "\n\n" + CHECKLIST
    assert messages(item)[1] == pair[1]
    assert messages(item) == messages(replace(item, problem_id="changed", verdict="CONTRADICTED", gold_quote="hidden"))

    def fake_chat(api, model, prompt, **kwargs):
        assert (api, model, prompt) == ("url", "model", messages(item))
        assert kwargs == {"seed": 42, "temperature": 0.0, "enable_thinking": False, "max_tokens": 1024}
        return {
            "finish_reason": "stop",
            "content": json.dumps({"answer": "No detail.", "verdict": "UNVERIFIABLE", "evidence": []}),
        }

    monkeypatch.setattr("groundcheck.recheck._call_chat_completion", fake_chat)
    assert score_one(item, api_base="url", model="model", seed=42)["strict_grounded_ok"]
    monkeypatch.setattr("groundcheck.recheck._call_chat_completion", lambda *a, **kw: {"finish_reason": "error"})
    with pytest.raises(ValueError):
        score_one(item, api_base="url", model="model", seed=42)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
