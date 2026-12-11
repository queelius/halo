"""Line restoration cannot choose an answer, edit a value or resolve an ambiguous attribution."""

from __future__ import annotations

import json

import pytest

from groundcheck.scripts.restore_lines import restore, restore_quotes

ROW = "| `Plot-6382` | 3562 |"
SOURCE = "# Defaults\n| Name | Size |\n| --- | --- |\n" + ROW


def test_source_line_match() -> None:
    for text in ("Plot-6382 | 3562", "`Plot-6382` | 3562"):
        assert restore(text, SOURCE) == ROW
        assert restore(text, SOURCE + "\n" + ROW) == text
    for text in ("Plot-6382 | 3563", "Plot-6382 | 35 62", "Plot-6382", "3562", "", ROW):
        assert restore(text, SOURCE) == text


def test_restore_only_quote() -> None:
    quote = "Plot-6382 | 3562"
    response = {
        "verdict": "SUPPORTED",
        "answer": "unchanged",
        "evidence": [{"doc_id": "A", "quote": quote}, {"doc_id": "B", "quote": quote}],
    }
    raw = json.dumps(response)
    assert restore_quotes(raw, {"C": SOURCE}) == raw
    assert restore_quotes("invalid", {"A": SOURCE}) == "invalid"
    fixed = json.loads(restore_quotes(raw, {"A": SOURCE}))
    assert fixed["evidence"][0]["quote"] == ROW
    fixed["evidence"][0]["quote"] = quote
    assert fixed == response


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
