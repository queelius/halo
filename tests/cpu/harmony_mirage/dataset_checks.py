"""Offline, deterministic fixtures for the four-arm dataset pipeline."""

import json
import shutil
from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from harmony_mirage import datasets
from harmony_mirage.families import ClosureProblem
from harmony_mirage.inference import Generation


class _FixtureTokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode())

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict):
        assert tokenize and not add_generation_prompt and not return_dict
        return list(b"".join((m["content"] + m.get("thinking", "")).encode() for m in messages))


def _rows(folder, arm):
    return [json.loads(line) for line in (folder / (arm + ".jsonl")).read_text().splitlines()]


def check_dataset_pipeline(tmp_path, monkeypatch):
    tasks = [
        ClosureProblem(str(i), family, str(i), 17 + i, None, 1, {})
        for i, family in enumerate(["first", "first", "first", "second"])
    ]

    def train(name):
        assert name == "train"
        return tasks

    monkeypatch.setattr(datasets, "get_split", train)
    teacher_calls = Counter()
    student_calls = Counter()

    def teacher(messages, seed):
        i = int(messages[-1]["content"])
        teacher_calls[i] += 1
        content = f"```python\nprint({tasks[i].answer})\n```"
        if i == 2 or (i == 1 and teacher_calls[i] == 1):
            content = "```python\nprint(-1)\n```"
        thinking = "x" * (datasets.SFT_MAX_LENGTH if i == 3 else 1)
        # A length stop can occur after a complete, verified program.
        return datasets.TeacherReply(thinking, content, "length" if i == 0 else "stop")

    def student(messages, seed):
        i = int(messages[-1]["content"])
        student_calls[i] += 1
        truncated = student_calls[i] == 1
        eligible = i != 1 and student_calls[i] == 2
        answer = tasks[i].answer if eligible else -1
        content = "" if truncated else f"```python\nprint({answer})\n```"
        raw = "<|channel|>analysis<|message|>x"
        if not truncated:
            raw += f"<|end|><|start|>assistant<|channel|>final<|message|>{content}<|return|>"
        return Generation(content, "x", 1, (seed,), "length" if truncated else "stop", raw, "")

    cache = tmp_path / "cache"
    output = tmp_path / "datasets"
    datasets.harvest_frontier(cache, attempts=1, generate=teacher, workers=1)
    datasets.harvest_frontier(cache, attempts=2, generate=teacher, workers=1)
    expected_teacher_calls = Counter({0: 1, 1: 2, 2: 2, 3: 1})
    assert teacher_calls == expected_teacher_calls
    partial_calls = 0

    def interrupted(messages, seed):
        nonlocal partial_calls
        partial_calls += 1
        if partial_calls == 3:
            raise ConnectionError("simulated interruption")
        return student(messages, seed)

    with pytest.raises(ConnectionError, match="interruption"):
        datasets.harvest_self(cache, interrupted, workers=1, limit=1)
    with pytest.raises(ValueError, match="Incomplete student group"):
        datasets.build_datasets(cache, output, tokenizer=_FixtureTokenizer())
    with pytest.raises(ValueError, match="Incomplete student group"):
        datasets.build_datasets(cache, output, tokenizer=_FixtureTokenizer(), self_only=True)
    assert not output.exists()
    datasets.harvest_self(cache, student, workers=1)
    datasets.harvest_frontier(cache, generate=teacher, workers=1)
    datasets.harvest_self(cache, student, workers=1)
    assert teacher_calls == expected_teacher_calls
    assert student_calls == dict.fromkeys(range(4), 4)
    with pytest.raises(ValueError, match="Different harvest settings"):
        datasets.harvest_frontier(cache, teacher_model="other", generate=teacher, workers=1)

    stats = datasets.build_datasets(cache, output, tokenizer=_FixtureTokenizer())
    assert stats["grpo"]["groups_by_pass_count"] == {0: 1, 1: 3}
    assert stats["grpo"]["replay_tokenization"]["draws"] == 16
    assert stats["grpo"]["replay_tokenization"]["different_tokenization"] == 16
    assert stats["excluded_tasks"]["frontier/over_length"] == 1
    for scheme, count in (("intersection", 1), ("stratified", 2)):
        folder = output if scheme == "intersection" else output / scheme
        arm1, arm2, arm3 = [_rows(folder, arm) for arm in datasets.SFT_ARMS]
        assert len(arm1) == len(arm2) == len(arm3) == count
        assert stats[scheme]["shared_task_ids"] == ["0"]
        for a, b, c in zip(arm1, arm2, arm3, strict=True):
            assert all(set(row) == {"messages"} for row in (a, b, c))
            assert a["messages"][:-1] == c["messages"][:-1]
            assert a["messages"][-1] == {**c["messages"][-1], "thinking": ""}
            assert c["messages"][-1]["thinking"] and b["messages"][-1]["thinking"]
        for arm in datasets.SFT_ARMS:
            audit = stats[scheme]["arms"][arm]
            assert audit["by_family"] == {"first": count}
            assert audit["total_tokens"]["thinking"] == (0 if arm == datasets.SFT_ARMS[0] else count)
            assert audit["total_tokens"]["row"] > audit["total_tokens"]["content"]
            assert all(row["row"] <= datasets.SFT_MAX_LENGTH for row in audit["tokens_per_row"])
    assert stats["stratified"]["arms"][datasets.SFT_ARMS[0]]["task_ids"] == ["0", "1"]
    assert stats["stratified"]["arms"][datasets.SFT_ARMS[1]]["task_ids"] == ["0", "2"]
    grpo = _rows(output, datasets.GRPO_ARM)
    for row, task in zip(grpo, tasks, strict=True):
        assert set(row) == {"prompt", "completions", "rewards"}
        assert row["prompt"] == task.messages
        assert len(row["completions"]) == len(row["rewards"]) == 4
        assert row["rewards"] == [0.0, float(task.task_id != "1"), 0.0, 0.0]
        assert row["completions"][0][0]["raw_completion"].endswith("<|message|>x")
        assert row["completions"][1][0]["raw_completion"].endswith("<|return|>")
    assert datasets.build_datasets(cache, output, tokenizer=_FixtureTokenizer()) == stats

    self_cache = tmp_path / "self_cache"
    shutil.copytree(cache / "self", self_cache / "self")
    self_output = tmp_path / "self_datasets"
    monkeypatch.setattr(datasets, "load_tokenizer", _FixtureTokenizer)
    self_command = ["build_datasets", "--self-only", "--cache-dir", str(self_cache), "--output-dir", str(self_output)]
    datasets.main(self_command)
    self_arm = datasets.SFT_ARMS[1]
    filename = self_arm + ".jsonl"
    assert (self_output / filename).read_bytes() == (output / "full" / filename).read_bytes()
    self_stats = json.loads((self_output / "dataset_stats.json").read_text())
    assert self_stats["full"]["arms"][self_arm] == stats["full"]["arms"][self_arm]
    assert set(self_stats["sources"]) == {"self"}
    assert {f.name for f in self_output.iterdir()} == {filename, "dataset_stats.json"}
    datasets.main(self_command)
    with pytest.raises(FileExistsError, match="Dataset contents changed"):
        datasets.main([*self_command, "--limit", "1"])
    assert (self_output / filename).read_bytes() == (output / "full" / filename).read_bytes()
    with monkeypatch.context() as subset:
        subset.setattr(datasets, "get_split", lambda name: [tasks[1]])
        empty = tmp_path / "empty_self_datasets"
        with pytest.raises(ValueError, match="No verified student trace"):
            datasets.build_datasets(self_cache, empty, self_only=True)
        assert not empty.exists()

    drafts = [{"reasoning_content": "x"}, {"reasoning": "y"}]
    for fields in drafts:
        message = {"role": "assistant", "content": "answer", **fields}
        payload = json.dumps({"choices": [{"message": message, "finish_reason": "stop"}]})

        def post(request, timeout):
            assert request.full_url == "https://api.tokenfactory.nebius.com/v1/chat/completions"
            assert json.loads(request.data)["max_tokens"] == 4096
            response = SimpleNamespace(read=lambda: payload.encode())
            return nullcontext(response)

        monkeypatch.setenv("NEBIUS_API_KEY", "test")
        monkeypatch.setattr(datasets, "urlopen", post)
        reply = datasets._teacher_chat(tasks[0].messages, 42, model="fixture", max_tokens=4096)
        assert reply.thinking == next(iter(fields.values())) and reply.content == "answer"
