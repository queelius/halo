"""Verify the independent label check discloses only the claim and its anonymous excerpts."""

from __future__ import annotations

import io
import json
from dataclasses import replace
from urllib.error import HTTPError

import pytest

from groundcheck import GroundCheckItem
from groundcheck.scripts import label_check
from groundcheck.scripts.label_check import build_request, parse_label


def test_hidden_fields_do_not_change_the_request() -> None:
    item = GroundCheckItem(
        "hidden_id",
        "eval",
        "hidden_host",
        "hidden_url",
        "SUPPORTED",
        "Claim text.",
        {"DOC 1": "Here is a sentence from the relevant source."},
    )
    changed = replace(
        item,
        problem_id="something",
        gold_doc_ids=["DOC 2"],
        regime="anything",
        verdict="CONTRADICTED",
        host="x",
        doc_value="secret",
    )
    payload = build_request(item, "example")
    assert payload == build_request(changed, "example")
    assert json.loads(payload["messages"][-1]["content"]) == {"claim": item.claim, "excerpts": item.docs}


def test_unrecognized_or_malformed_outputs_are_not_agreement() -> None:
    assert parse_label('{"verdict":"SUPPORTED"}') == "SUPPORTED"
    assert parse_label('{"label":"SUPPORTED"}') is None
    assert parse_label('{"verdict":"MAYBE"}') is None
    assert parse_label("not an object") is None


def test_transient_provider_overload_is_retried(monkeypatch):
    calls = []
    response = {
        "model": "reader",
        "choices": [{"message": {"content": '{"verdict":"SUPPORTED"}'}, "finish_reason": "stop"}],
        "usage": {},
    }

    def send(req, timeout):
        calls.append(req)
        if len(calls) == 1:
            raise HTTPError(req.full_url, 529, "Busy", {}, None)
        return io.BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(label_check.urllib.request, "urlopen", send)
    monkeypatch.setattr(label_check.time, "sleep", lambda s: None)
    assert label_check._label(b"{}", "unused")["label"] == "SUPPORTED"
    assert len(calls) == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
