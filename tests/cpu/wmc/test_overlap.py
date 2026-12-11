"""Fail closed on changed prompts and exercise the audit on a known duplicate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from wmc import generator, overlap, prompts


def test_segment_boundaries_and_nearest_neighbor() -> None:
    assert overlap.shingles(["a b", "c d"], n=3) == set()
    assert overlap.shingles(["Ab, c D!", "ab-c d"], n=3) == {("ab", "c", "d")}
    with pytest.raises(ValueError, match="positive"):
        overlap.shingles(["a"], n=0)
    neighbors = overlap.Neighbors({"a": ["a b c d e f g h i j"], "b": ["k l m n o p q r s"]})
    assert neighbors.closest(["a b c d e f g h i"]) == 0.5
    assert neighbors.closest(["A B C D E F G H I J"]) == 1
    assert neighbors.closest(["no match"]) == 0


@pytest.mark.parametrize("windows", [[], [{"text": "A", "start": 0, "end": 2}]])
def test_bad_windows(windows: list[dict]) -> None:
    with pytest.raises(ValueError, match="Malformed"):
        overlap.window_texts("prefix\n" + json.dumps({"local_windows": windows}))


def make_input(folder: Path) -> tuple[dict, Path]:
    doc = generator.generate_wmc_split("train", count=1, seed=11973)[0]
    spec = json.loads((Path(overlap.__file__).parent / "artifacts" / "overlap.json").read_text())
    for name in spec["training"]["sources"]:
        (folder / (name + ".jsonl")).write_text("")
    messages = prompts.make_turn1_messages(doc)
    key = doc["problem_id"]
    sft = {"problem_id": key, "messages": messages}
    replay = {"domain": "general_replay", "messages": [{"role": "user", "content": "unrelated"}]}
    (folder / "sft_wmc_arm1.jsonl").write_text(json.dumps(sft) + "\n" + json.dumps(replay) + "\n")
    second = folder / "grpo_arm4b_iter_r1r2_wc.jsonl"
    second.write_text(json.dumps({"problem_id": "r2_" + key, "prompt": messages}) + "\n")
    return doc, second


def test_positive_control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    same, _ = make_input(tmp_path)
    other = generator.generate_wmc_split("fresh", count=1, seed=57613)[0]
    monkeypatch.setattr(overlap, "questions", lambda _: [("a", [same, other]), ("b", [same])])
    report = overlap.audit(tmp_path)
    assert report["training"]["unique"] == 1
    assert report["training"]["rows"]["general_replay"] == 1
    a, b = report["evaluation"].values()
    assert a["distinct"] == a["n"] == 2
    assert a["shared_records"] == len(overlap.triples(same))
    assert a["identical_queries"] == a["identical_archives"] == a["any_exact_window"] == 1
    assert a["max_jaccard"] == 1
    assert a["shared_with_prior_panels"] == 0
    assert b["shared_with_prior_panels"] == 1


def test_changed_generation_and_conflicting_views(tmp_path: Path) -> None:
    _, second = make_input(tmp_path)
    data = json.loads(second.read_text())
    data["prompt"][1]["content"] += "modified"
    second.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Conflicting"):
        overlap.training_documents(tmp_path)
    (tmp_path / "sft_wmc_arm1.jsonl").write_text("")
    with pytest.raises(ValueError, match="generator disagreement"):
        overlap.training_documents(tmp_path)
    data["problem_id"] = "arbitrary"
    second.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Unknown generation"):
        overlap.training_documents(tmp_path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
