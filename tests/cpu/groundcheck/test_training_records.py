"""Validate Nebius SFT alignment and offline conversion of model completions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from groundcheck import GroundCheckItem, build_messages, load_jsonl, save_jsonl
from groundcheck.scripts.prepare_training import align_sft, build_grpo, main


def _group() -> dict:
    item = GroundCheckItem(
        "a",
        "train",
        "example.invalid",
        "",
        "UNVERIFIABLE",
        "The limit is 55.",
        {"DOC 1": "This page has no technical details."},
    )
    reply = {"verdict": "UNVERIFIABLE", "evidence": [], "conflict_detail": "", "answer": "No limit is listed."}
    return {
        "item": item.to_dict(),
        "prompt": build_messages(item),
        "completions": [{"content": json.dumps(reply)}, {"content": "invalid"}],
    }


def test_align_sft_preserves_user_and_replay_without_double_think_tag() -> None:
    msgs = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}]
    msgs[-1]["reasoning_content"] = ""
    aligned = align_sft({"messages": msgs, "source": "replay"})
    assert aligned == {"messages": [msgs[0], {"role": "assistant", "content": "<think></think>world"}]}
    assert msgs[1]["content"] == "world" and align_sft(aligned) == aligned
    with pytest.raises(ValueError, match="thought"):
        align_sft({"messages": [{**msgs[-1], "reasoning_content": "context"}]})
    with pytest.raises(ValueError, match="assistant"):
        align_sft({"messages": msgs[:1]})


def test_build_grpo_keeps_full_group_and_drops_degenerate() -> None:
    group = _group()
    expected = [[{"role": "assistant", "content": c["content"]}] for c in group["completions"]]
    assert build_grpo(group) == {"prompt": group["prompt"], "completions": expected, "rewards": [1.0, 0.0]}
    assert build_grpo({**group, "completions": [group["completions"][0]] * 2}) is None
    with pytest.raises(ValueError, match="prompt"):
        build_grpo({**group, "prompt": [{"role": "user", "content": "other"}]})
    group["item"]["split"] = "eval_ood_hosts"
    with pytest.raises(ValueError, match="train"):
        build_grpo(group)


def test_prepare_cli_creates_halo_records(tmp_path: Path) -> None:
    group = _group()
    source = tmp_path / "source.jsonl"
    output = tmp_path / "training.jsonl"
    save_jsonl(source, [group])
    main(["grpo", str(source), str(output)])
    assert load_jsonl(output) == [build_grpo(group)]
    save_jsonl(source, [{"messages": [{"role": "assistant", "content": "answer"}]}])
    main(["sft", str(source), str(output)])
    assert load_jsonl(output) == [align_sft(load_jsonl(source)[0])]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
