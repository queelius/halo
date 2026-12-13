"""Client-side restoration must not invent a line or change the model's verdict."""

import json
import sys
from pathlib import Path

import pytest

from groundcheck import GroundCheckItem
from groundcheck.whole_line import audit, expand, main

QUOTE = "the default size is four"
FULL = "In the active release, the default size is four bytes."
DOCS = {"DOC 1": FULL, "DOC 2": "In the other release, " + QUOTE}
ANSWER = json.dumps({"verdict": "SUPPORTED", "answer": "A fact.", "evidence": [{"doc_id": "DOC 1", "quote": QUOTE}]})
ITEM = GroundCheckItem(
    "x", "test", "site", "", "SUPPORTED", "Size", DOCS, gold_doc_id="DOC 1", gold_quote=FULL, gold_anchors=["four"]
)
ROW = {"content": ANSWER, "split": "test", "problem_id": "x", "finish_reason": "stop", "completion_tokens": 45}


def test_expand():
    whole = expand(ANSWER, DOCS)
    assert whole != ANSWER
    parsed = json.loads(whole)
    assert parsed["evidence"][0]["quote"] == FULL
    assert expand(whole, DOCS) == whole
    for text in (FULL + "\n" + QUOTE, FULL + "*" * 330, "missing", QUOTE, FULL.replace("size is", "size\nis")):
        assert expand(ANSWER, {"DOC 1": text}) == ANSWER
    for answer in (
        "unknown",
        ANSWER.replace("SUPPORTED", "UNVERIFIABLE"),
        ANSWER.replace("DOC 1", "DOC 3"),
        ANSWER.replace("four", "six"),
    ):
        assert expand(answer, DOCS) == answer


def test_summary():
    r = audit([ITEM], [dict(ROW, id="x")], releases=True)
    assert r["gains_sufficient"] == r["expanded"] == r["lines"] == 1
    assert r["before_chars"] == len(QUOTE)
    assert r["after_chars"] == len(FULL)
    assert r["losses_strict"] == 0
    with pytest.raises(ValueError, match="one response"):
        audit([ITEM], [ROW, ROW])
    with pytest.raises(ValueError, match="Unfinished"):
        audit([ITEM], [dict(ROW, finish_reason="error")])


def test_cli(tmp_path: Path, monkeypatch, capsys):
    items = tmp_path / "items"
    answers = tmp_path / "answers"
    roles = tmp_path / "roles"
    args = ["whole_line", "--items", str(items), "--predictions", str(answers)]
    items.write_text(json.dumps(ITEM.to_dict()))
    answers.write_text(json.dumps(ROW))
    monkeypatch.setattr(sys, "argv", args)
    main()
    assert json.loads(capsys.readouterr().out)["lines"] == 1
    monkeypatch.setattr(sys, "argv", [*args, "--roles", str(roles)])
    roles.write_text(json.dumps({"id": "x", "archive": "control"}))
    with pytest.raises(ValueError, match="Incomplete"):
        main()

    def send(dest, records):
        dest.write_text("".join(json.dumps(x) + "\n" for x in records))

    send(items, [dict(ITEM.to_dict(), problem_id=k) for k in ("x", "y")])
    send(answers, [dict(ROW, id=k) for k in ("x", "y")])
    send(roles, [{"id": "x", "archive": "competing"}, {"id": "y", "archive": "control"}])
    main()
    assert json.loads(capsys.readouterr().out)["competing"]["gains_sufficient"] == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
