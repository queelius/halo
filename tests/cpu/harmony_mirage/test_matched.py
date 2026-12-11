"""Checks for code-only ablations matched to the student training prompts."""

import hashlib
import json
from dataclasses import replace

import pytest

from harmony_mirage import matched
from harmony_mirage.families import ClosureProblem
from harmony_mirage.matched import match


def _example(task, *, answer=None, thinking="A derivation."):
    value = task.answer if answer is None else answer
    code = f"```python\nprint({value})\n```"
    return {"messages": [*task.messages, {"role": "assistant", "thinking": thinking, "content": code}]}


def test_code_only_sources_keep_the_same_prompts_in_the_same_order():
    tasks = [ClosureProblem(str(i), "test", f"Compute {i}", i, None, i, {}) for i in range(3)]
    source = [_example(t) for t in tasks]
    subset = [source[2], source[0]]
    assert match(subset, source, tasks) == [_example(tasks[2], thinking=""), _example(tasks[0], thinking="")]
    assert match(subset, subset, tasks) == match(subset, source, tasks)
    assert source[0]["messages"][-1]["thinking"]


def test_code_only_rejects_unmatched_or_unverified_rows():
    t = ClosureProblem("1", "test", "Compute 1.", 1, None, 1, {})
    source = [_example(t)]
    with pytest.raises(ValueError, match="Duplicate"):
        match(source, source * 2, [t])
    with pytest.raises(ValueError, match="solution for each"):
        match(source, [], [t])
    with pytest.raises(ValueError, match="empty reference"):
        match([], source, [t])
    with pytest.raises(ValueError, match="training task"):
        match(source, [_example(replace(t, prompt="Different instruction"))], [t])
    with pytest.raises(ValueError, match="wrong_answer"):
        match(source, [_example(t, answer=2)], [t])
    with pytest.raises(ValueError, match="unique"):
        match(source, source, [t, t])
    source[0]["messages"][-1]["role"] = "user"
    with pytest.raises(ValueError, match="Invalid response"):
        match(source, source, [t])

    with pytest.raises(ValueError, match="system instruction"):
        match([{"messages": []}], [], [t])


def test_match_cli_checks_digest_and_refuses_overwrite(tmp_path, monkeypatch, capsys):
    task = ClosureProblem("1", "test", "Compute 1.", 1, None, 1, {})
    monkeypatch.setattr(matched, "get_split", lambda name: [task] if name == "train" else [])
    reference = tmp_path / "input.jsonl"
    output = tmp_path / "selected" / "output.jsonl"
    reference.write_text(json.dumps(_example(task)) + "\n")
    argv = ["--reference", str(reference), "--solutions", str(reference), "--output", str(output)]
    matched.main(argv)
    assert json.loads(capsys.readouterr().out) == {
        "rows": 1,
        "by_family": {"test": 1},
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    assert json.loads(output.read_text()) == _example(task, thinking="")
    with pytest.raises(FileExistsError):
        matched.main(argv)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
