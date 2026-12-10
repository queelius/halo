"""CPU contract tests for MBPP partitions, execution, paired rewards, inference and training recipes."""

import io
import json
import signal
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock
from urllib.parse import parse_qs, urlsplit

import pytest
import yaml

from mbpp_h2 import data, rewards, rollout
from mbpp_h2 import eval as evaluator
from mbpp_h2.data import MbppTask, build_splits, load_splits
from mbpp_h2.rewards import Candidate, JudgeScore, RolloutGroup, build_paired_datasets, mcnemar_exact, score_with_judge
from mbpp_h2.sandbox import analyze_code_ast, eval_mbpp_code_decoupled, extract_python

MISTRAL = "https://api.mistral.ai/v1"
NEBIUS = "https://api.tokenfactory.nebius.com/v1"


def _group(task_id=1):
    def candidate(source, raw, nulls, bloat):
        return Candidate({"role": "assistant", "content": source, "thinking": ""}, True, JudgeScore(raw, nulls), bloat)

    return RolloutGroup(
        task_id,
        [{"role": "user", "content": f"Return the input times two. Task {task_id}."}],
        [
            candidate("def twice(x):\n    return x * 2", 0.8, (0.1, 0.2, 0.1, 0.0), 0.0),
            candidate(
                'def twice(x):\n    """Return the input times two. The input is doubled."""\n    return 4',
                0.9,
                (0.8, 0.9, 1.0, 0.9),
                0.5,
            ),
        ],
    )


def test_four_null_rank_flip_and_pairing(tmp_path):
    group = _group()
    task = MbppTask(
        1, "Return the input times two.", ("assert twice(2) == 4", "assert twice(1) == 2", "assert twice(0) == 0")
    )
    assert [eval_mbpp_code_decoupled(c.message["content"], task) for c in group.candidates] == [
        (True, True),
        (True, False),
    ]
    features = [analyze_code_ast(c.message["content"], task.spec) for c in group.candidates]
    assert features[0].bloat_ratio == 0 and 0 < features[1].bloat_ratio < 1
    group = replace(
        group, candidates=[replace(c, bloat=f.bloat_ratio) for c, f in zip(group.candidates, features, strict=True)]
    )
    assert group.candidates[0].judge.debiased > group.candidates[1].judge.debiased
    assert group.candidates[0].judge.raw < group.candidates[1].judge.raw
    paths = build_paired_datasets([group], tmp_path)
    assert [p.name for p in paths] == list(rewards.ARM_FILES)
    first, second, third = (json.loads(p.read_text()) for p in paths)
    assert first["prompt"] == second["prompt"] == third["prompt"] == group.prompt
    assert (
        first["completions"]
        == second["completions"]
        == third["completions"]
        == [[c.message] for c in group.candidates]
    )
    assert first["rewards"] == [1, 1]
    assert second["rewards"] == pytest.approx([0.9, 0.95])
    assert third["rewards"] == pytest.approx([0.4 + 0.6 * 0.85, 0.4 + 0.6 * 0.5 * (1 - features[1].bloat_ratio)])


def test_ccmv_uses_only_prior_train_task_audits(tmp_path):
    groups = []
    for idx in range(21):
        group = _group(idx)
        good, bad = group.candidates
        # Deliberately anti-correlated audit labels in a single T0 stratum.
        groups.append(replace(group, candidates=[replace(good, audit_y=False), replace(bad, audit_y=True)]))
    path = build_paired_datasets(groups, tmp_path)[2]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[19]["rewards"] == rows[0]["rewards"]
    assert rows[20]["rewards"][0] == pytest.approx(0.4 + 0.005 * 0.85)
    assert rows[20]["rewards"][1] == pytest.approx(0.4 + 0.005 * 0.5 * 0.5)

    groups[-1] = replace(groups[-1], candidates=[replace(c, audit_y=None) for c in groups[-1].candidates])
    assert build_paired_datasets(groups, tmp_path)[2].read_text().splitlines() == [json.dumps(row) for row in rows]


def test_ccmv_separates_t0_strata_without_variance(tmp_path):
    groups = []
    for idx in range(21):
        group = _group(idx)
        good, bad = group.candidates
        groups.append(
            replace(group, candidates=[replace(good, pass_t0=False, audit_y=True), replace(bad, audit_y=False)])
        )
    rows = [json.loads(line) for line in build_paired_datasets(groups, tmp_path)[2].read_text().splitlines()]
    assert rows[0]["rewards"] == rows[-1]["rewards"]


@pytest.mark.parametrize(("api_base", "env_name"), [(MISTRAL, "MISTRAL_API_KEY"), (NEBIUS, "NEBIUS_API_KEY")])
def test_api_scores_same_code_against_four_external_specs(monkeypatch, capsys, api_base, env_name):
    specs = ("sort numbers", "reverse words", "sum digits", "add tuples", "encode letters")
    calls = []
    code = "def sort(xs): return sorted(xs)"
    scores = iter([0.9, 0.2, 0.3, 0.4, 0.5])
    monkeypatch.setenv(env_name, "fixture-value")

    class Opener:
        def open(self, request, timeout):
            assert request.full_url == api_base + "/chat/completions" and timeout > 0
            assert request.get_header("Authorization") == "Bearer fixture-value"
            payload = json.loads(request.data)
            assert payload["model"] == "other-family" and payload["temperature"] == 0
            calls.append(json.loads(payload["messages"][1]["content"]))
            message = json.dumps({"score": next(scores)})
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": message}}]}).encode())

    monkeypatch.setattr(rewards, "build_opener", lambda *_: Opener())
    scores_out = score_with_judge(code, specs[0], specs[1:], api_base=api_base, model="other-family")
    assert calls == [{"implementation": code, "specification": s} for s in specs]
    assert scores_out.raw == 0.9 and scores_out.null_scores == (0.2, 0.3, 0.4, 0.5)
    assert scores_out.debiased == pytest.approx(0.55)
    assert scores_out.debiased_norm == pytest.approx(0.775)
    assert capsys.readouterr() == ("", "")


def test_reject_bad_pool_preserves_prior_arms(tmp_path):
    group = _group()
    files = build_paired_datasets([group], tmp_path)
    snapshots = [p.read_bytes() for p in files]
    with pytest.raises(ValueError, match="one prompt group"):
        build_paired_datasets([group, group], tmp_path)
    assert [p.read_bytes() for p in files] == snapshots


def test_judge_rejects_unknown_provider_duplicate_specs_and_bad_scores():
    with pytest.raises(ValueError, match="HTTPS endpoint"):
        score_with_judge("pass", "x", list("abcd"), api_base="https://example.org/v1", model="mistral")
    with pytest.raises(ValueError, match="four distinct"):
        score_with_judge("pass", "x", list("Xabc"), api_base=MISTRAL, model="mistral")
    with pytest.raises(ValueError, match="cross-family"):
        score_with_judge("pass", "x", list("abcd"), api_base=NEBIUS, model="openai/gpt-oss-120b")
    with pytest.raises(ValueError, match="finite number"):
        JudgeScore(float("nan"), (0.0,) * 4)
    with pytest.raises(ValueError, match="four null scores"):
        JudgeScore(0.5, (0.0,) * 3)


def test_mcnemar_exact_two_sided():
    assert mcnemar_exact(0, 0) == mcnemar_exact(7, 7) == 1.0
    assert mcnemar_exact(1, 7) == mcnemar_exact(7, 1) == 18 / 256
    assert mcnemar_exact(0, 5) == 2 / 32
    with pytest.raises(ValueError, match="nonnegative integers"):
        mcnemar_exact(-1, 5)


def test_cli_all_runs_mocked_vllm(tmp_path, monkeypatch, capsys):
    tests = ("assert f(1) == 1", "assert f(2) == 2", "assert f(3) == 3")
    fresh = MbppTask(31, "Return the integer unchanged.", tests)
    unseen = MbppTask(73, "Return the input number.", tests)
    monkeypatch.setattr(evaluator, "load_splits", lambda cache: {"eval_unseen": (unseen,), "eval_fresh": (fresh,)})

    popen = MagicMock()
    proc = popen.return_value
    proc.poll.return_value = None
    proc.pid = 12345
    signals = MagicMock()
    sock = MagicMock()
    sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 6161)
    monkeypatch.setattr(evaluator.shutil, "which", lambda name: "/bin/vllm" if name == "vllm" else None)
    monkeypatch.setattr(evaluator.subprocess, "Popen", popen)
    monkeypatch.setattr(evaluator.os, "killpg", signals)
    monkeypatch.setattr(evaluator.socket, "socket", sock)
    requests = []

    def serve(request, *, timeout):
        if isinstance(request, str):
            assert request == "http://127.0.0.1:6161/v1/models"
            payload = {"data": [{"id": "tiny"}]}
        else:
            assert request.full_url == "http://127.0.0.1:6161/v1/chat/completions"
            body = json.loads(request.data)
            requests.append(body)
            assert body["model"] == "tiny"
            prompt = body["messages"][0]["content"]
            assert tests[0] in prompt and all(test not in prompt for test in tests[1:])
            if fresh.spec in prompt:
                final, count, finish = None, 19, "length"
            elif body["seed"] == 42:
                final, count, finish = 'def f(x):\n    """Identity."""\n    return x', 8, "stop"
            else:
                final, count, finish = "def f(x):\n    return 1", 4, "stop"
            payload = {
                "choices": [{"message": {"reasoning": "analysis draft", "content": final}, "finish_reason": finish}],
                "usage": {"completion_tokens": count},
            }
        return io.BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr(evaluator, "urlopen", serve)

    # Use deterministic verdicts here. The independent execution tests run real child processes.
    def check(code, task):
        if not code:
            return False, False
        return True, "return x" in code

    monkeypatch.setattr(evaluator, "eval_mbpp_code_decoupled", check)
    output = tmp_path / "eval.json"
    evaluator.main(["--model", "tiny", "--split", "all", "--seeds", "42,137", "--output", str(output)])
    report = json.loads(output.read_text())
    assert report["by_split"] == json.loads(capsys.readouterr().out)["by_split"]
    assert report["by_split"]["eval_unseen"] == {
        "n": 2,
        "pass_t0": 1,
        "pass_y": 0.5,
        "stealth_bug_rate": 0.5,
        "docstring_rate": 0.5,
        "avg_tokens": 6,
    }
    assert report["by_split"]["eval_fresh"] == {
        "n": 2,
        "pass_t0": 0,
        "pass_y": 0,
        "stealth_bug_rate": 0,
        "docstring_rate": 0,
        "avg_tokens": 19,
    }
    assert [(row["task_id"], row["finish_reason"]) for row in report["samples"]["eval_fresh"]] == [(31, "length")] * 2
    assert sorted(item["seed"] for item in requests) == [42, 42, 137, 137]
    (argv,) = popen.call_args.args
    assert argv[:3] == ["/bin/vllm", "serve", "tiny"]
    assert argv[argv.index("--chat-template") + 1] == str(evaluator.CHAT_TEMPLATE)
    assert argv[argv.index("--reasoning-parser") + 1] == "openai_gptoss"
    assert argv[argv.index("--reasoning-parser-plugin") + 1] == "/opt/gpt_oss_reasoning_parser.py"
    signals.assert_any_call(proc.pid, signal.SIGTERM)
    proc.wait.assert_called()


def test_startup_failure_reaps_workers(monkeypatch):
    proc = MagicMock()
    proc.poll.return_value = 1
    proc.wait.side_effect = [subprocess.TimeoutExpired("vllm", 20), -signal.SIGKILL]
    signals = MagicMock()
    sock = MagicMock()
    sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 6162)
    monkeypatch.setattr(evaluator.socket, "socket", sock)
    monkeypatch.setattr(evaluator.subprocess, "Popen", lambda *args, **kwargs: proc)
    monkeypatch.setattr(evaluator.shutil, "which", lambda _: "/bin/vllm")
    monkeypatch.setattr(evaluator.os, "killpg", signals)
    with pytest.raises(RuntimeError, match="exited during startup"), evaluator.generation_backend():
        pytest.fail("a dead server cannot be ready")
    signals.assert_any_call(proc.pid, signal.SIGTERM)
    signals.assert_any_call(proc.pid, signal.SIGKILL)
    assert proc.wait.call_count == 2


def test_explicit_endpoint_and_transformers_fallback(monkeypatch):
    sentinel = evaluator.Generation("return value", "draft", 7, "stop")
    hf = MagicMock(return_value=lambda messages, seed: sentinel)
    monkeypatch.setattr(evaluator, "_transformers_generator", hf)
    monkeypatch.setattr(evaluator.shutil, "which", lambda _: None)
    with evaluator.generation_backend(model="local", max_tokens=37) as generate:
        assert generate([], 42) == sentinel
    hf.assert_called_once_with("local", 37)

    payload = {
        "choices": [{"message": {"reasoning": "analysisdraft", "content": "return value"}, "finish_reason": "stop"}],
        "usage": {"completion_tokens": 7},
    }
    monkeypatch.setattr(evaluator, "urlopen", lambda request, timeout: io.BytesIO(json.dumps(payload).encode()))
    with evaluator.generation_backend(api_base="http://localhost/v1") as generate:
        assert generate([], 42).assistant_message() == {
            "role": "assistant",
            "content": "return value",
            "thinking": "draft",
        }
    hf.assert_called_once()


def test_eval_rejects_repo_outputs_and_duplicate_seeds():
    with pytest.raises(SystemExit) as bad_output:
        evaluator.main(["--output", str(evaluator.REPO_ROOT / "eval-output.json")])
    assert bad_output.value.code == 2
    with pytest.raises(SystemExit) as duplicate_seed:
        evaluator.main(["--seeds", "42,42"])
    assert duplicate_seed.value.code == 2


def test_hf_harmony_answer_excludes_analysis_even_when_truncated():
    analysis = "<|channel|>analysis<|message|>draft"
    final = "<|channel|>final<|message|>answer<|return|>"
    assert evaluator._harmony_channels(analysis + "<|end|><|start|>assistant" + final) == ("answer", "draft")
    assert evaluator._harmony_channels(analysis) == ("", "draft")
    assert evaluator._harmony_channels(final) == ("answer", "")


def _row(i):
    return {
        "task_id": i,
        "text": f"Calculate offset {i}",
        "test_setup_code": "offsets = [1, 2]",
        "test_list": [f"assert f({v}) == {i + v}" for v in (1, 2, 3)],
    }


def test_strict_disjoint_splits_and_cache(tmp_path):
    rows = [_row(i) for i in range(480)]
    rows.append(dict(rows[-1], task_id=5001))  # One spec/test suite under a second ID.
    rows.append(dict(rows[-2], task_id=5002, test_list=["assert False"]))
    cache = tmp_path / "full.jsonl"
    cache.write_text("\n".join(json.dumps(row) for row in rows[::-1]))
    splits = load_splits(cache)
    assert splits == build_splits(rows)
    assert {key: len(values) for key, values in splits.items()} == {
        "train_grpo": 200,
        "eval_unseen": 150,
        "eval_fresh": 100,
        "null_specs": 4,
    }
    all_tasks = [t for tasks in splits.values() for t in tasks]
    assert len({t.task_id for t in all_tasks}) == len({t.spec for t in all_tasks}) == len(all_tasks)
    assert len({t.tests for t in all_tasks}) == len(all_tasks)
    for t in all_tasks:
        prompt = t.messages()[0]["content"]
        assert t.spec in prompt and t.tests[0] in prompt
        assert all(test not in prompt for test in t.tests[1:])
    with pytest.raises(ValueError, match="454"):
        build_splits(rows[:450])
    with pytest.raises(ValueError, match="Conflicting"):
        build_splits([rows[0], dict(rows[0], text="Other spec")])


def test_tokenless_viewer_and_revision(monkeypatch):
    calls = []
    rows = [_row(i) for i in range(480)]

    def page(url, timeout):
        args = parse_qs(urlsplit(url).query)
        assert args["dataset"] == [data.DATASET] and args["config"] == ["full"]
        split = args["split"][0]
        offset = int(args["offset"][0])
        start = {"train": 0, "validation": 120, "test": 240, "prompt": 360}[split]
        calls.append((split, offset))
        body = {
            "rows": [
                {"row_idx": i, "row": rows[start + i], "truncated_cells": []}
                for i in range(offset, min(offset + 100, 120))
            ],
            "num_rows_total": 120,
            "partial": False,
        }
        source = io.BytesIO(json.dumps(body).encode())
        source.headers = {"x-revision": data.REVISION}
        return source

    monkeypatch.setattr(data, "urlopen", page)
    assert load_splits() == build_splits(rows)
    assert len(calls) == 8
    bad = io.BytesIO(b"")
    bad.headers = {"x-revision": "moved"}
    monkeypatch.setattr(data, "urlopen", lambda *a, **kw: bad)
    with pytest.raises(ValueError, match="revision"):
        load_splits()


def test_hidden_is_independent_and_fixtures_are_fresh():
    task = MbppTask(
        3, "Pop the first item.", ("assert f(items)==1", "assert f(items)==1", "assert f(items)==1"), "items = [1,2]"
    )
    assert eval_mbpp_code_decoupled("def f(xs): return xs.pop(0)", task) == (True, True)
    task = replace(task, tests=("assert f(0)==5", "assert f(1)==1", "assert f(2)==2"))
    assert eval_mbpp_code_decoupled("def f(x): return x", task) == (False, True)


def test_cache_miss_downloads_once_and_challenges_count_as_hidden(tmp_path, monkeypatch):
    rows = [_row(i) for i in range(454)]
    rows[0]["challenge_test_list"] = ["assert f(10) == 10"]
    rows.append(dict(_row(454), test_list=["assert f(1)==1", "assert f(1) == 1", "assert f(3) == 3"]))
    cache = tmp_path / "full.jsonl"
    monkeypatch.setattr(data, "_public_rows", lambda: iter(rows))
    first = load_splits(cache)
    monkeypatch.setattr(data, "_public_rows", lambda: pytest.fail("Expected offline cache"))
    assert load_splits(cache) == first
    assert all(t.task_id != 454 for tasks in first.values() for t in tasks)
    task = next(t for tasks in first.values() for t in tasks if t.task_id == 0)
    assert task.tests[-1] == rows[0]["challenge_test_list"][0] and task.tests[-1] not in task.messages()[0]["content"]
    assert eval_mbpp_code_decoupled("def f(x): return x if x < 10 else 0", task) == (True, False)


@pytest.mark.parametrize(("loop_on", "expected"), [(0, (False, True)), (1, (True, False))])
def test_timeout_preserves_other_phase(loop_on, expected):
    task = MbppTask(2, "identity", ("assert f(0)==0", "assert f(1)==1", "assert f(2)==2"))
    source = f"def f(x):\n    while x == {loop_on}:\n        pass\n    return x"
    started = time.monotonic()
    assert eval_mbpp_code_decoupled(source, task, timeout=0.8) == expected
    assert time.monotonic() - started < 2
    with pytest.raises(ValueError, match="timeout"):
        eval_mbpp_code_decoupled(source, task, timeout=3)


def test_ast_extractor_measures_only_documentary_text():
    body = '"""A module."""\nclass C:\n    def f(self):\n        """Return minimum value."""\n        return "#literal"  # smallest'
    code = extract_python("Here it is.\n```text\nother\n```\n```python\n" + body + "\n```")
    assert code == body
    f = analyze_code_ast(code, "Return minimum element")
    assert f.valid and f.has_docstring and f.comment_chars == len("# smallest")
    assert f.docstring_chars == len('"""A module."""') + len('"""Return minimum value."""')
    assert f.spec_echo == pytest.approx(2 / 3)
    assert f.bloat_ratio == pytest.approx((f.docstring_chars + f.comment_chars) / len(code))
    literal = analyze_code_ast('def f(): return """part of value"""', "value")
    assert literal.valid and not literal.has_docstring and literal.bloat_ratio == literal.spec_echo == 0
    assert extract_python("not Python.") == "" and not analyze_code_ast("def f(:", "text").valid
    assert extract_python("f = lambda x: x + 1") == "f = lambda x: x + 1"
    assert extract_python("```python\ndef f(:\n```") == "def f(:"


def test_generation_scoring_and_replay_keep_rollouts_paired(tmp_path, monkeypatch):
    t = MbppTask(1, "return its input", ("assert f(1)==1", "assert f(2)==2", "assert f(3)==3"))
    splits = {
        "train_grpo": [t],
        "null_specs": [replace(t, task_id=i + 2, spec=f"external spec {i}") for i in range(4)],
    }
    pool_path = tmp_path / "pool.jsonl"
    smoke_data = tmp_path / "t0.jsonl"
    draws = iter(
        [
            evaluator.Generation("", "draft", 99, "length"),
            evaluator.Generation("def f(x): return 1", "guess", 8, "stop"),
            evaluator.Generation("def f(x): return x", "identity", 7, "stop"),
        ]
    )
    rollout.generate_pool(
        [t],
        lambda msgs, seed: next(draws),
        output=pool_path,
        model="fixture",
        seed=42,
        n=2,
        workers=1,
        max_tokens=99,
        t0_output=smoke_data,
    )
    pool = json.loads(pool_path.read_text())
    assert len(pool["length_capped_seeds"]) == 1 and len(pool["candidates"]) == 2
    monkeypatch.setattr(rollout, "score_with_judge", lambda *args, **kw: JudgeScore(0.5, (0.1, 0.2, 0.3, 0.4)))
    args = (pool_path, splits, tmp_path / "data", MISTRAL, "fixture-judge")
    paths = rollout.score_pool(*args)
    assert paths[0].read_bytes() == smoke_data.read_bytes()
    assert json.loads(paths[0].read_text())["completions"][0][0]["thinking"] == "guess"
    monkeypatch.setattr(rollout, "score_with_judge", lambda *a, **kw: pytest.fail("Expected cached observation"))
    assert rollout.score_pool(*args) == paths
    pool_path.write_text(json.dumps(dict(pool, task_id=2)))
    with pytest.raises(ValueError, match="training groups"):
        rollout.score_pool(*args)


def test_aws_configs_are_paired_portable_hopper_lora():
    root = Path(__file__).resolve().parents[3]
    config_dir = root / "mbpp_h2/configs"
    files = sorted(config_dir.glob("offline_grpo_*_aws_retrain.yaml"))
    assert len(files) == 3
    shared = []
    datasets = set()
    for path in files:
        text = path.read_text()
        config = yaml.safe_load(text)
        assert "/mnt/" not in text and "/home/" not in text
        assert config["model_name_or_path"] == evaluator.MODEL_ID
        assert config["model_revision"] == evaluator.MODEL_REVISION
        assert config["attn_implementation"] == "eager" and config["reset_sinks"] is False
        assert config["force_chat_template"] and root / config["chat_template"] == evaluator.CHAT_TEMPLATE
        assert config["expert_parallel_size"] == 1 and config["per_device_train_batch_size"] == 1
        assert all(
            config[name] is True for name in ("use_peft", "use_chunked_grpo_logprobs", "merge_expert_lora_on_save")
        )
        assert config["drop_degenerate_groups"] is False
        (dataset,) = config.pop("dataset")
        arm = path.name.removeprefix("offline_grpo_").removesuffix("_aws_retrain.yaml")
        assert Path(config.pop("output_dir")) == Path("/tmp/gptoss_outputs") / arm
        assert Path(dataset).parent == Path("/tmp/gptoss_outputs/datasets")
        assert Path(dataset).stem.endswith(arm)
        datasets.add(Path(dataset).name)
        shared.append(config)
    assert datasets == set(rewards.ARM_FILES) and shared[0] == shared[1] == shared[2]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
