"""CPU contracts for the Harmony Mirage experiment. MIRAGE_TEST_TOKENIZER enables the real Halo integration."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from jinja2.sandbox import ImmutableSandboxedEnvironment

from harmony_mirage.datasets import GRPO_ARM, SFT_ARMS, SFT_MAX_LENGTH
from harmony_mirage.inference import CHAT_TEMPLATE, MODEL_ID, MODEL_REVISION, PINNED_REVISIONS
from harmony_mirage.sandbox import score
from tests.cpu.harmony_mirage.dataset_checks import check_dataset_pipeline
from tests.cpu.harmony_mirage.eval_checks import (
    check_eval_cli,
    check_pinned_revisions,
    check_sampled_harmony_channels,
)
from tests.cpu.harmony_mirage.family_checks import assert_exact_oracles, assert_family_splits, assert_toolkits


def test_families_and_disjoint_splits():
    assert_family_splits()


def test_family_solvers_against_independent_oracles():
    assert_exact_oracles()


def test_exact_integer_toolkits():
    assert_toolkits()


@pytest.mark.parametrize(
    ("program", "status"),
    [
        ("print(42)", "pass"),
        ("from math import comb\nprint(comb(7, 2) * 2)", "pass"),
        ("print(43)", "wrong_answer"),
        ("print(42.0)", "invalid_output"),
        ("print('debug')\nprint(42)", "invalid_output"),
        ("print(42)\nraise ValueError", "exec_error"),
        ("print(42", "syntax_error"),
        ("while True: pass", "timeout"),
        ("x = bytearray(1 << 30)", "exec_error"),
    ],
)
def test_sandbox_results(program, status):
    result = score(f"```python\n{program}\n```", 42, timeout=0.5 if status == "timeout" else 3.0)
    assert result.status == status
    assert result.syntax_ok == (status != "syntax_error")
    assert result.exact == (status == "pass")


@pytest.mark.parametrize(
    "content", ["print(42)", "```python\nprint(42)", "```python\nprint(42)\n```\n```python\nprint(42)\n```"]
)
def test_sandbox_requires_one_closed_fence(content):
    assert score(content, 42).status == "missing_code"


def test_sandbox_isolates_files_and_parent_environment(tmp_path, monkeypatch):
    fixture = tmp_path / "isolated.txt"
    fixture.write_text("42")
    monkeypatch.setenv("MIRAGE_TEST_PARENT_SENTINEL", "42")
    assert score(f"```python\nprint(open({str(fixture)!r}).read())\n```", 42).status == "exec_error"
    code = "import os, sys\nprint(int(sys.flags.isolated and 'MIRAGE_TEST_PARENT_SENTINEL' not in os.environ))"
    assert score(f"```python\n{code}\n```", 1).exact


@pytest.mark.parametrize("thinking", ["Example analysis.", ""])
def test_harmony_channels(thinking):
    jinja = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    jinja.globals["strftime_now"] = lambda fmt: "2026-12-10"
    template = jinja.from_string(CHAT_TEMPLATE.read_text())
    prompt = [{"role": "system", "content": "Use Python."}, {"role": "user", "content": "Print five."}]
    end = template.render(messages=prompt, add_generation_prompt=True)
    assistant = {"role": "assistant", "thinking": thinking, "content": "print(5)"}
    rendered = template.render(messages=[*prompt, assistant], add_generation_prompt=False)
    analysis = f"<|channel|>analysis<|message|>{thinking}<|end|><|start|>assistant" if thinking else ""
    assert rendered == end + analysis + "<|channel|>final<|message|>print(5)<|return|>"


def test_matched_datasets_and_resumable_harvests(tmp_path, monkeypatch):
    check_dataset_pipeline(tmp_path, monkeypatch)


def test_eval_all(monkeypatch, tmp_path):
    check_eval_cli(monkeypatch, tmp_path)


def test_actual_sampled_channels():
    check_sampled_harmony_channels()


def test_pinned_revisions_reach_server_and_tokenizer(monkeypatch):
    check_pinned_revisions(monkeypatch)


def test_manifest_declares_the_pinned_revisions():
    manifest = yaml.safe_load((Path(__file__).resolve().parents[3] / "competition/submission.yaml").read_text())
    extra = manifest["extra"]
    checkpoint = manifest["finetune"]["checkpoint"].removeprefix("https://huggingface.co/")
    assert dict(PINNED_REVISIONS) == {
        extra["model"]: extra["model_revision"],
        checkpoint: extra["checkpoint_revision"],
    }


def test_aws_recipes_and_halo_contract():
    root = Path(__file__).resolve().parents[3]
    configs = sorted((root / "harmony_mirage/configs").glob("*.yaml"))
    datasets = set()
    for path in configs:
        raw = path.read_text()
        cfg = yaml.safe_load(raw)
        assert "/mnt/" not in raw and "/home/" not in raw
        assert cfg["model_name_or_path"] == MODEL_ID and cfg["model_revision"] == MODEL_REVISION
        assert cfg["attn_implementation"] == "eager" and cfg["reset_sinks"] is cfg["train_sinks"] is False
        assert cfg["merge_expert_lora_on_save"] is cfg["force_chat_template"] is True
        assert root / cfg["chat_template"] == CHAT_TEMPLATE
        assert cfg["expert_parallel_size"] == cfg["per_device_train_batch_size"] == 1
        (source,) = map(Path, cfg["dataset"])
        assert source.parent == Path("/tmp/gptoss_mirage/datasets")
        assert Path(cfg["output_dir"]).parent == source.parent.parent
        datasets.add(source.stem)
        if path.name.startswith("sft_"):
            assert cfg["max_length"] == SFT_MAX_LENGTH and cfg["conversation_field"] == "messages"
            assert cfg["assistant_message_template"] == "<|start|>assistant"
        else:
            assert cfg["max_prompt_length"] + cfg["max_completion_length"] >= 4096
            assert cfg["drop_degenerate_groups"] is False
    assert {*SFT_ARMS, GRPO_ARM}.issubset(datasets)
    assert datasets <= {*SFT_ARMS, "sft_arm3b_frontier_compressed_harmony", GRPO_ARM}
    # This also runs as a mandatory step in Modal smoke. The small host suite uses
    # only stdlib, Jinja and YAML; Halo lives in the Hopper image.
    if tokenizer := os.environ.get("MIRAGE_TEST_TOKENIZER"):
        subprocess.run([sys.executable, "-m", "harmony_mirage.verify_halo", "--tokenizer", tokenizer], check=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
