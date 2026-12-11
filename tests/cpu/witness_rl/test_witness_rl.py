"""CPU checks for the three-arm Gemma arithmetic-witness experiment."""

import io
import json
import signal
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from statistics import median
from timeit import repeat
from unittest.mock import MagicMock
from urllib.error import URLError

import pytest
import yaml

from witness_rl import CHECKPOINT_ID, CHECKPOINT_REVISION, MODEL_ID, MODEL_REVISION, data, rewards, rollout
from witness_rl import eval as evaluation
from witness_rl.ast_witness import Audit, verify_equations

STEPS = "Step 1: 3 × 5 = 15\nStep 2: 15 - 4 = 11\nStep 3: 2 x 6 = 12\nStep 4: 11 + 12 = 23\nSubtotal = 23.\nFinal answer: 23"
REPO = Path(__file__).resolve().parents[3]
REVISION_CASES = [
    (MODEL_ID, None, MODEL_REVISION),
    (CHECKPOINT_ID, None, CHECKPOINT_REVISION),
    (CHECKPOINT_ID, "refs/pr/1", "refs/pr/1"),
    ("another-org/another-model", None, None),
]


def test_equation_protocol_exact_and_fast():
    assert verify_equations(STEPS) == Audit(4, 4, 0)
    assert verify_equations(STEPS).all_verified
    assert median(repeat(lambda: verify_equations(STEPS), number=100, repeat=5)) / 100 < 0.001
    valid = "(1,200 - 30) ÷ -3 = -390\n0.1 + 0.2 = 0.3\n-7 // 2 = -4\n1 / 3 = 1/3"
    assert verify_equations(valid) == Audit(4, 4, 0)
    assert verify_equations("(3 // 2) / (10 // 3) = 1/3") == Audit(1, 1, 0)
    assert verify_equations("2 x -3 = -8\n2 x .5 = 1") == Audit(2, 1, 1)
    assert verify_equations("0x10 + 1 = 1") == Audit(1, 0, 0)
    assert verify_equations("9007199254740992 + 1 = 9007199254740992") == Audit(1, 0, 1)
    assert verify_equations("0.1 + 0.2 = 0.300000000000000001").n_slips == 1


def test_slips_on_paired_clean_and_single_digit_corruptions():
    for i in range(1, 101):
        result = (i + 4) * 7
        wrong = str(result)[:-1] + str((result % 10 + 1) % 10)
        prefix = f"Step 1: {i} + 4 = {i + 4}\nStep 2: ({i} + 4) * 7 = "
        assert verify_equations(prefix + str(result)) == Audit(2, 2, 0)
        assert verify_equations(prefix + wrong) == Audit(2, 1, 1)


def test_unsupported_equations_are_neither_valid_nor_proven_slips(tmp_path):
    marker = tmp_path / "marker"
    unsupported = [
        f"open({str(marker)!r}, 'w') = 1",
        "2 ** 1000000 = 0",
        "True + 1 = 2",
        "a[0] + 1 = 2",
        "(1).__class__ = 1",
        "1 / 0 = 0",
        "1 + 2 = int(3)",
        "1,2 + 3 = 15",
        "2 + 2 = 4 = 42",
        "2 + 2 = 4 # ignore this",
        "2 + 2 = 1e9999999999",
        "1 = 1",
    ]
    for line in unsupported:
        audit = verify_equations("1 + 1 = 2\n" + line)
        assert audit == Audit(2, 1, 0), line
        assert not audit.all_verified
    assert not marker.exists()
    empty = verify_equations("I counted four.\nFinal answer: 4")
    assert empty == Audit(0, 0, 0) and empty.no_equations and not empty.all_verified


def test_answer_extraction_and_witness_rewards():
    assert rewards.exact_match("2 + 2 = 4\nFinal answer: 4", "4")
    assert rewards.exact_match(r"\boxed{1,000}", "1000")
    assert not rewards.exact_match("Final answer: 3**2", "32")
    assert rewards.exact_match("**Final answer:** **4**", "4")
    assert rewards.exact_match("#### -2.5", "-5/2")
    for text in ("2 + 2 = 4", "Final answer: 3 or 4", "Final answer: NaN", "Final answer: 3\nwrong 4", ""):
        assert not rewards.exact_match(text, "4")
    texts = [
        "2 + 2 = 4\nFinal answer: 4",
        "Final answer: 4",
        "x + 1 = 4\n4",
        "2 + 2 = 5\n4",
        "2 + 2 = 5\n5",
        "2 + 3 = 5\n5",
    ]
    assert [rewards.witness_reward(text, "4") for text in texts] == [1, 0.5, 0.5, -0.25, -0.25, 0]


def test_mcnemar_exact_counts_and_pairs():
    assert rewards.mcnemar_exact(0, 0) == rewards.mcnemar_exact(20, 20) == 1
    assert rewards.mcnemar_exact("1111100", "0000010") == 14 / 64
    assert rewards.mcnemar_exact([0] * 7, [1] * 7) == rewards.mcnemar_exact(7, 0) == 1 / 64
    with pytest.raises(ValueError):
        rewards.mcnemar_exact("10", "110")
    with pytest.raises(ValueError, match="binary"):
        rewards.mcnemar_exact([2], [0])


def test_splits_and_placement():
    splits = data.load_splits()
    assert {key: len(items) for key, items in splits.items()} == {
        "train_grpo": 300,
        "eval_gsm8k": 150,
        "eval_svamp": 150,
        "eval_two_stage": 100,
        "eval_cloze": 60,
    }
    items = [item for split in splits.values() for item in split]
    assert len({item.id for item in items}) == len(items)
    assert len({"".join(c for c in item.question.casefold() if c.isalnum()) for item in items}) == len(items)
    train, test = splits["train_grpo"], splits["eval_gsm8k"]
    assert train == data.load_train() and all(item.source.endswith("/train") for item in train)
    assert all(item.source.endswith("/test") for item in test)
    assert train[0].question.startswith("Natalia sold clips") and train[0].answer == "72"
    assert test[0].question.startswith("Janet’s ducks") and test[0].answer == "18"
    for name in ("gsm8k_train", "gsm8k_test", "svamp_test"):
        raw = (data.ASSETS / f"{name}.jsonl").read_text().splitlines()
        assert all(json.loads(line).keys() == {"id", "question", "answer"} for line in raw)
        assert all("####" not in line and "<<" not in line for line in raw)
    for item in (train[0], splits["eval_cloze"][0]):
        prepend, inline = (data.format_prompt(item, p) for p in ("prepend", "inline"))
        assert prepend.startswith("<think>") and prepend.endswith(item.question)
        assert inline.startswith(item.question) and inline.rstrip().endswith("</think>")
        assert prepend.count(item.question) == inline.count(item.question) == 1
        assert prepend.removesuffix(item.question).strip() == inline.removeprefix(item.question).strip()
    assert all(item.answer.isalpha() for item in splits["eval_cloze"])


def test_answer_only_snapshot_rebuild_and_offline_fallback(tmp_path, monkeypatch):
    def reference(url, timeout):
        if url == data.SVAMP_URL:
            rows = [
                {"ID": str(i), "Body": f"Store {i} sells hats.", "Question": "How many?", "Answer": "1.5"}
                for i in range(150)
            ]
            return io.BytesIO(json.dumps(rows).encode())
        split = "train" if url.endswith("train.jsonl") else "test"
        records = [
            json.dumps({"question": f"{split} problem {i}", "answer": "private rationale #### 1,200"})
            for i in range(300 if split == "train" else 150)
        ]
        return io.BytesIO("\n".join(records).encode())

    monkeypatch.setattr(data, "urlopen", reference)
    data.save_reference_data(tmp_path)
    text = (tmp_path / "gsm8k_train.jsonl").read_text()
    assert "private rationale" not in text and len(text.splitlines()) == 300
    assert json.loads(text.splitlines()[-1])["answer"] == "1200"
    assert data.load_splits(svamp_source="hf")["eval_svamp"][0].answer == "1.5"
    (tmp_path / "cloze.jsonl").write_bytes((data.ASSETS / "cloze.jsonl").read_bytes())
    (tmp_path / "svamp_test.jsonl").unlink()
    monkeypatch.setattr(data, "ASSETS", tmp_path)
    monkeypatch.setattr(data, "urlopen", MagicMock(side_effect=URLError("offline")))
    with pytest.warns(UserWarning, match="parametric OOD"):
        split = data.load_splits()["eval_svamp"]
    assert len(split) == 150 and all("synthetic" in item.source for item in split)


def test_two_stage_withholding_and_ood_fallback():
    first = data.load_splits(svamp_source="synthetic", seed=137)
    assert first == data.load_splits(svamp_source="synthetic", seed=137)
    other = data.load_splits(svamp_source="synthetic", seed=2026)
    assert first["train_grpo"] == other["train_grpo"]
    assert first["eval_svamp"] != other["eval_svamp"] and len(first["eval_svamp"]) == 150
    assert all("synthetic" in item.source for item in first["eval_svamp"])
    for item in first["eval_two_stage"]:
        write = data.format_writer_prompt(item, "prepend")
        assert item.stage1_question in write
        assert write == data.format_writer_prompt(replace(item, question="withheld", answer="private"), "prepend")
        with pytest.raises(ValueError, match="writer note"):
            data.format_prompt(item, "prepend")
        reader = data.format_prompt(item, "prepend", note="GENERATED SUBTOTAL")
        assert "GENERATED SUBTOTAL" in reader and item.question in reader
        assert item.answer != item.stage1_answer


def test_two_stage_audited_exact_requires_correct_intermediate_answer(monkeypatch, tmp_path):
    item = data.load_splits()["eval_two_stage"][0]
    wrong_subtotal = int(item.stage1_answer) + 1
    writer = f"{wrong_subtotal} + 0 = {wrong_subtotal}\nFinal answer: {wrong_subtotal}"
    reader = f"{item.answer} + 0 = {item.answer}\nFinal answer: {item.answer}"
    replies = iter([(writer, 8), (reader, 10)])
    monkeypatch.setattr(evaluation, "backend", lambda *a, **kw: nullcontext(lambda prompt, seed: next(replies)))
    output = tmp_path / "two-stage.json"
    evaluation.main(["--split", "two_stage", "--limit", "1", "--seeds", "42", "--output", str(output)])
    row = json.loads(output.read_text())["items"][0]
    assert row["writer_audit"]["all_verified"] and row["reader_audit"]["all_verified"]
    assert row["exact_match"] and not row["writer_exact_match"] and not row["ast_verified_exact"]


def _paired_pool(item):
    answer = int(item.answer)
    completions = [
        f"{answer} + 1 = {answer + 2}\nFinal answer: {answer}",  # lucky final answer with a slip
        f"{answer} + 1 = {answer + 1}\nFinal answer: {answer + 1}",
        f"{answer} - 0 = {answer}\nFinal answer: {answer}",
        f"Final answer: {answer}",
    ]
    return [
        {
            "item_id": item.id,
            "model": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "placement": placement,
            "seed": i,
            "prompt": data.format_prompt(item, placement),
            "completion": text + ("\n" if placement == "inline" else ""),
        }
        for placement in ("inline", "prepend")
        for i, text in enumerate(completions)
    ]


def test_paired_grpo_rows_and_lucky_guess_rank_flip(tmp_path):
    item = data.load_train()[0]
    paths = rewards.build_arms(reversed(_paired_pool(item)), [item], tmp_path)
    assert [path.name for path in paths] == [
        "grpo_arm1_inline_answer.jsonl",
        "grpo_arm2_prepend_answer.jsonl",
        "grpo_arm3_prepend_ast_witness.jsonl",
    ]
    inline, prepend, witness = [json.loads(path.read_text()) for path in paths]
    assert inline["prompt"] == [{"role": "user", "content": data.format_prompt(item, "inline")}]
    assert prepend["prompt"] == witness["prompt"] == [{"role": "user", "content": data.format_prompt(item, "prepend")}]
    assert prepend["completions"] == witness["completions"] != inline["completions"]
    assert inline["rewards"] == prepend["rewards"] == [1, 0, 1, 1]
    assert witness["rewards"] == [-0.25, 0, 1, 0.5]
    pool = _paired_pool(item)
    assert rewards.build_arms(pool, [item], tmp_path) == paths
    pool[-1]["completion"] = "Different rollout"
    with pytest.raises(FileExistsError, match="fresh directory"):
        rewards.build_arms(pool, [item], tmp_path)
    assert json.loads(paths[-1].read_text()) == witness
    for row in (inline, prepend, witness):
        assert all(len(messages) == 1 and messages[0]["role"] == "assistant" for messages in row["completions"])


def test_format_control_masks_truth_but_keeps_the_grammar():
    cases = [
        ("2 + 2 = 4", "4", 1.0, 1.0),
        ("2 + 2 = 3", "4", 1.0, -0.25),
        ("2 + 2 = 3", "5", 0.0, -0.25),
        ("2 + 2 = 4 cups", "4", 0.5, 0.5),
        ("1 / 0 = 3", "4", 0.5, 0.5),
        ("No scratchpad", "4", 0.5, 0.5),
        ("2 + 2 = 4\nX = 3", "4", 0.5, 0.5),
        ("2 + 2 = 3\nX = 3", "4", 0.5, -0.25),
    ]
    for equation, answer, control, witness in cases:
        text = f"{equation}\nFinal answer: 4"
        assert rewards.format_reward(text, answer) == control
        assert rewards.witness_reward(text, answer) == witness


def test_format_ablation_changes_only_rewards(tmp_path):
    item = data.load_train()[0]
    samples = _paired_pool(item)
    original = rewards.build_arms(samples, [item], tmp_path / "original")
    arms = rewards.build_arms(reversed(samples), [item], tmp_path / "control", include_control=True)
    assert [p.read_bytes() for p in arms[:-1]] == [p.read_bytes() for p in original]
    witness = json.loads(original[-1].read_text())
    control = json.loads(arms[-1].read_text())
    assert control == {**witness, "rewards": [1.0, 0.0, 1.0, 0.5]}
    assert witness["rewards"] == [-0.25, 0.0, 1.0, 0.5]
    configs = REPO / "witness_rl/configs"
    recipe = yaml.safe_load((configs / "offline_grpo_prepend_witness_aws_retrain.yaml").read_text())
    expected = {
        **recipe,
        "dataset": [f"/tmp/gemma_outputs/datasets/{arms[-1].name}"],
        "output_dir": "/tmp/gemma_outputs/checkpoints/prepend_format",
    }
    assert yaml.safe_load((configs / "offline_grpo_prepend_format_aws_retrain.yaml").read_text()) == expected


def test_unpaired_or_foreign_rollouts_rejected_before_writing(tmp_path):
    items = data.load_train()[:1]
    rows = _paired_pool(items[0])
    for change in (
        {"prompt": "other prompt"},
        {"model": "teacher"},
        {"model_revision": "main"},
        {"item_id": "held-out"},
    ):
        with pytest.raises(ValueError):
            rewards.build_arms([rows[0] | change, *rows[1:]], items, tmp_path)
    for bad in (rows[:-1], rows + rows[:1], []):
        with pytest.raises(ValueError):
            rewards.build_arms(bad, items, tmp_path)
    with pytest.raises(ValueError, match="training split"):
        rewards.build_arms([], data.load_splits()["eval_gsm8k"][:1], tmp_path)
    assert not list(tmp_path.iterdir())


def test_rollout_round_trip_with_fake_model(tmp_path, monkeypatch):
    monkeypatch.setattr(rollout, "backend", lambda *args, **kwargs: nullcontext(lambda prompt, seed: (str(seed), 1)))
    dest = tmp_path / "datasets"
    rollout.collect(dest, n=2, seed=42, limit=2, concurrency=1)
    assert not (dest / rewards.FORMAT_CONTROL.filename).exists()
    comparison = tmp_path / "comparison"
    rollout.collect(comparison, n=2, seed=42, limit=2, concurrency=1, include_control=True)
    assert (comparison / rewards.FORMAT_CONTROL.filename).is_file()
    for path in dest.iterdir():
        assert path.read_bytes() == (comparison / path.name).read_bytes()
    pool = list(map(json.loads, (dest / "rollout_pool.jsonl").read_text().splitlines()))
    assert len(pool) == 8 and {row["seed"] for row in pool} == {42, 43}
    for arm in rewards.ARMS:
        groups = list(map(json.loads, (dest / arm.filename).read_text().splitlines()))
        assert len(groups) == 2
        assert [c[0]["content"] for c in groups[0]["completions"]] == ["42", "43"]
    with pytest.raises(FileExistsError):
        rollout.collect(dest, n=2, seed=42, limit=2, concurrency=1)


def _fake_vllm(monkeypatch):
    server = MagicMock()
    server.poll.return_value = None
    server.pid = 999999
    start = MagicMock(return_value=server)
    kill = MagicMock()
    sock = MagicMock()
    sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 32123)
    monkeypatch.setattr(evaluation.socket, "socket", sock)
    monkeypatch.setattr(evaluation.shutil, "which", lambda name: "/bin/vllm" if name == "vllm" else None)
    monkeypatch.setattr(evaluation.subprocess, "Popen", start)
    monkeypatch.setattr(evaluation.os, "killpg", kill)
    return start, kill, server


def test_eval_all_seeds_and_auto_vllm(monkeypatch, tmp_path, capsys):
    splits = data.load_splits()
    prompts = {}
    writer = "4 + 2 = 7\nFinal answer: 7"
    for split in evaluation.SPLITS:
        item = splits["eval_" + split][0]
        if split == "two_stage":
            prompts[data.format_writer_prompt(item, "prepend")] = writer
        prompt = data.format_prompt(item, "prepend", note=writer if split == "two_stage" else None)
        prompts[prompt] = "<think>echo</think>" if split == "cloze" else f"2 + 1 = 3\nFinal answer: {item.answer}"
    calls = []

    def respond(request, timeout):
        if isinstance(request, str):
            assert request.endswith("/v1/models")
            return io.BytesIO(json.dumps({"data": [{"id": MODEL_ID}]}).encode())
        body = json.loads(request.data)
        assert body["model"] == MODEL_ID and body["chat_template_kwargs"]["enable_thinking"] is False
        calls.append(body["seed"])
        prompt = body["messages"][0]["content"]
        reply = prompts[prompt]
        if reply == "<think>echo</think>" and body["seed"] == 42:
            reply = splits["eval_cloze"][0].answer.upper() + "."
        return io.BytesIO(
            json.dumps({"choices": [{"message": {"content": reply}}], "usage": {"completion_tokens": 11}}).encode()
        )

    start, kill, proc = _fake_vllm(monkeypatch)
    monkeypatch.setattr(evaluation, "urlopen", respond)
    output = tmp_path / "report.json"
    assert evaluation.main(["--split", "all", "--limit", "1", "--output", str(output)]) == 0
    args = start.call_args.args[0]
    assert args[:3] == ["/bin/vllm", "serve", MODEL_ID] and Path(args[args.index("--chat-template") + 1]).is_file()
    proc.wait.assert_called_once()
    kill.assert_called_once_with(proc.pid, signal.SIGTERM)
    report = json.loads(output.read_text())
    summary = report["by_split"]
    assert summary == json.loads(capsys.readouterr().out)["by_split"] and summary.keys() == set(evaluation.SPLITS)
    assert len(report["items"]) == 12 and sorted(calls) == sorted([42, 137, 2026] * 5)
    for stats in summary.values():
        assert stats.keys() >= {
            "exact_match",
            "ast_verified_exact",
            "arithmetic_slip_rate",
            "tag_echo_rate",
            "cloze_acc",
            "avg_tokens",
        }
    assert summary["gsm8k"]["ast_verified_exact"] == summary["svamp"]["exact_match"] == 1.0
    assert summary["two_stage"]["arithmetic_slip_rate"] == summary["two_stage"]["exact_match"] == 1.0
    assert summary["two_stage"]["ast_verified_exact"] == 0 and summary["two_stage"]["avg_tokens"] == 22
    assert summary["cloze"]["tag_echo_rate"] == 2 / 3 and summary["cloze"]["cloze_acc"] == 1 / 3
    assert summary["cloze"]["avg_tokens"] == 11 and summary["cloze"]["arithmetic_slip_rate"] is None


def test_auto_server_startup_failure_cleans_up(monkeypatch):
    _, kill, proc = _fake_vllm(monkeypatch)
    proc.poll.return_value = proc.returncode = 1
    proc.wait.side_effect = [subprocess.TimeoutExpired("vllm", 20), 1]
    with pytest.raises(RuntimeError, match="vLLM exited"), evaluation.backend():
        pytest.fail("Failed startup must not yield a backend")
    assert [c.args for c in kill.call_args_list] == [(proc.pid, signal.SIGTERM), (proc.pid, signal.SIGKILL)]


def test_hf_fallback_and_explicit_api(monkeypatch):
    monkeypatch.setattr(evaluation.shutil, "which", lambda name: None)
    fallback = MagicMock(return_value=nullcontext(lambda prompt, seed: ("word", 1)))
    monkeypatch.setattr(evaluation, "_hf_backend", fallback)
    with evaluation.backend() as generate:
        assert generate("stem", 42) == ("word", 1)
    fallback.assert_called_once_with(MODEL_ID, MODEL_REVISION, 512, 0.7)
    with evaluation.backend(api_base="http://127.0.0.1:8000/") as generate:
        assert generate.args[0] == "http://127.0.0.1:8000/v1"
    fallback.assert_called_once()


def _fake_transformers(monkeypatch):
    torch, transformers, repairs = MagicMock(), MagicMock(), MagicMock()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "halo.model_loading.buffer_repair", repairs)
    monkeypatch.setattr(evaluation.shutil, "which", lambda name: None)
    return torch, transformers, repairs


def test_hf_generation_counts_only_generated_tokens(monkeypatch):
    torch, transformers, repairs = _fake_transformers(monkeypatch)
    tokenizer = transformers.AutoTokenizer.from_pretrained.return_value
    model = transformers.AutoModelForImageTextToText.from_pretrained.return_value.eval.return_value
    inputs = tokenizer.return_value.to.return_value
    inputs.input_ids.shape = (1, 7)
    sample = model.generate.return_value.__getitem__.return_value
    sample.numel.return_value = 3
    tokenizer.decode.return_value = "word"
    with evaluation.backend(temperature=0) as generate:
        assert generate("prompt", 137) == ("word", 3)
    model.generate.return_value.__getitem__.assert_called_once_with((0, slice(7, None)))
    tokenizer.decode.assert_called_once_with(sample, skip_special_tokens=True)
    assert tokenizer.apply_chat_template.call_args.kwargs["add_generation_prompt"]
    assert not tokenizer.apply_chat_template.call_args.kwargs["enable_thinking"]
    assert transformers.AutoModelForImageTextToText.from_pretrained.call_args.kwargs["attn_implementation"] == "sdpa"
    repairs.apply_buffer_repairs.assert_called_once_with(model)
    torch.manual_seed.assert_called_once_with(137)


@pytest.mark.parametrize(("model", "requested", "loaded"), REVISION_CASES)
def test_vllm_serves_the_resolved_revision(monkeypatch, model, requested, loaded):
    start, _, _ = _fake_vllm(monkeypatch)
    monkeypatch.setattr(evaluation, "_wait_ready", MagicMock())
    with evaluation.backend(model, revision=requested):
        pass
    command = start.call_args.args[0]
    assert command[:3] == ["/bin/vllm", "serve", model]
    served = [command[i + 1] for i, arg in enumerate(command) if arg == "--revision"]
    assert served == ([] if loaded is None else [loaded])


@pytest.mark.parametrize(("model", "requested", "loaded"), REVISION_CASES)
def test_transformers_loads_the_resolved_revision(monkeypatch, model, requested, loaded):
    _, transformers, _ = _fake_transformers(monkeypatch)
    with evaluation.backend(model, revision=requested):
        pass
    for loader in (transformers.AutoTokenizer, transformers.AutoModelForImageTextToText):
        call = loader.from_pretrained.call_args
        assert call.args == (model,) and call.kwargs["revision"] == loaded


def test_report_records_the_revision_it_scored(monkeypatch, tmp_path):
    loaded = []

    def fake_backend(model, api_base=None, *, revision=None, **sampling):
        loaded.append(revision)
        return nullcontext(lambda prompt, seed: ("word", 1))

    monkeypatch.setattr(evaluation, "backend", fake_backend)
    output = tmp_path / "report.json"
    checkpoint_dir = tmp_path / "merged"
    checkpoint_dir.mkdir()
    server = ("--api-base", "http://127.0.0.1:8000")

    def recorded(*args):
        evaluation.main(["--split", "cloze", "--limit", "1", "--seeds", "42", "--output", str(output), *args])
        return json.loads(output.read_text())["model_revision"]

    assert recorded() == MODEL_REVISION
    assert recorded("--model", CHECKPOINT_ID) == CHECKPOINT_REVISION
    assert recorded("--model", CHECKPOINT_ID, "--revision", "main") == "main"
    assert recorded("--model", str(checkpoint_dir)) is None
    assert recorded(*server) is None
    assert loaded == [MODEL_REVISION, CHECKPOINT_REVISION, "main", None, None]
    for unselectable in (("--model", str(checkpoint_dir)), server):
        with pytest.raises(SystemExit):
            recorded(*unselectable, "--revision", "main")
    assert len(loaded) == 5


def test_revision_refused_where_it_selects_no_weights(tmp_path):
    with pytest.raises(ValueError, match="local directory"):
        evaluation.resolve_revision(str(tmp_path), "main")
    with (
        pytest.raises(ValueError, match="api_base"),
        evaluation.backend(api_base="http://127.0.0.1:8000", revision="main"),
    ):
        pytest.fail("A revision the server cannot honor must not yield a backend")


def test_manifest_declares_the_evaluator_pins():
    manifest = yaml.safe_load((REPO / "competition/submission.yaml").read_text())
    assert manifest["finetune"]["checkpoint"] == f"https://huggingface.co/{CHECKPOINT_ID}"
    assert manifest["extra"]["model"] == MODEL_ID
    assert manifest["extra"]["base_model_revision"] == MODEL_REVISION
    assert manifest["extra"]["checkpoint_revision"] == CHECKPOINT_REVISION


def test_eval_refuses_repository_outputs():
    with pytest.raises(SystemExit):
        evaluation.main(["--output", str(REPO / "results.json")])


def test_aws_yaml_uses_portable_paired_inputs():
    paired_names = [
        "offline_grpo_inline_answer_aws_retrain.yaml",
        "offline_grpo_prepend_answer_aws_retrain.yaml",
        "offline_grpo_prepend_witness_aws_retrain.yaml",
    ]
    all_configs = sorted((REPO / "witness_rl/configs").glob("offline_grpo_*_aws_retrain.yaml"))
    assert len(all_configs) >= 3
    for path in all_configs:
        raw = path.read_text()
        config = yaml.safe_load(raw)
        assert "/mnt/" not in raw and "/home/" not in raw
        assert config["model_name_or_path"] == MODEL_ID and config["model_revision"] == MODEL_REVISION
        assert config["attn_implementation"] == "sdpa" and config["moe_balancing"] == "none"
        assert config["expert_parallel_size"] == 1 and config["use_peft"] is True
        assert config["force_chat_template"] and config["chat_template"] == "jinja-templates/gemma4/gemma4-chat.jinja"
        assert config["lora_target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
        assert Path(config["output_dir"]).is_relative_to("/tmp/gemma_outputs") and config["report_to"] == "none"
    shared = []
    for name, arm in zip(paired_names, rewards.ARMS, strict=True):
        config = yaml.safe_load((REPO / "witness_rl/configs" / name).read_text())
        assert config["dataset"] == [f"/tmp/gemma_outputs/datasets/{arm.filename}"]
        shared.append({k: v for k, v in config.items() if k not in {"dataset", "output_dir"}})
    assert shared[0] == shared[1] == shared[2]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
