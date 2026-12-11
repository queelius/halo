"""Deterministic evaluator and serving-response checks for the Harmony Mirage benchmark."""

import json
import sys
from contextlib import nullcontext
from types import ModuleType

import pytest

from harmony_mirage import eval as evaluator
from harmony_mirage import inference
from harmony_mirage.families import ClosureProblem
from harmony_mirage.inference import (
    CHAMPION_ID,
    CHAMPION_REVISION,
    MODEL_REVISION,
    PINNED_REVISIONS,
    Generation,
    HarmonyDecoder,
    _build_serve_command,
    _vllm_response,
)

LOCAL_CHECKPOINT = "/data/runs/self_harmony/checkpoint-27"


def check_eval_cli(monkeypatch, tmp_path):
    requested = []

    def split(name):
        requested.append(name)
        family = "tiling" if name == "eval_id" else "walk"
        return [ClosureProblem(name, family, name, 21, None, 8, {})]

    def generate(messages, seed):
        name = messages[-1]["content"]
        if name == "eval_fresh":
            return Generation("", "partial", 1, (0, 1, 2), "length", "", "")
        value = 21 if name == "eval_id" and seed == 42 else 20
        return Generation(f"```python\nprint({value})\n```", "", 0, (0, 1), "stop", "", "")

    monkeypatch.setattr(evaluator, "get_split", split)
    monkeypatch.setattr(evaluator, "generation_backend", lambda *args: nullcontext(generate))
    output = tmp_path / "all.json"
    evaluator.main(["--split", "all", "--seeds", "42,137", "--output", str(output)])
    report = json.loads(output.read_text())
    assert requested == ["eval_id", "eval_ood_family", "eval_fresh"]
    assert set(report["by_split"]) == set(requested)
    id_metrics = report["by_split"]["eval_id"]
    assert id_metrics == {
        "n": 2,
        "n_tasks": 1,
        "exact_acc": 0.5,
        "syntax_ok_rate": 1,
        "truncation_rate": 0,
        "avg_thinking_tokens": 0,
        "avg_completion_tokens": 2,
        "nonempty_thinking_rate": 0,
    }
    assert report["by_family"] == {
        "tiling": id_metrics,
        "walk": {
            "n": 4,
            "n_tasks": 2,
            "exact_acc": 0,
            "syntax_ok_rate": 0.5,
            "truncation_rate": 0.5,
            "avg_thinking_tokens": 0.5,
            "avg_completion_tokens": 2.5,
            "nonempty_thinking_rate": 0.5,
        },
    }
    assert len(report["samples"]) == 6
    assert report["seeds"] == [42, 137]
    assert report["max_tokens"] == 3072
    assert report["max_model_len"] == 6144
    assert report["revision"] == MODEL_REVISION
    for model, revision in ((CHAMPION_ID, CHAMPION_REVISION), (LOCAL_CHECKPOINT, None)):
        evaluator.main(["--model", model, "--split", "pilot", "--seeds", "42", "--output", str(output)])
        report = json.loads(output.read_text())
        assert (report["model"], report["revision"]) == (model, revision)


def check_pinned_revisions(monkeypatch):
    """Each pinned Hub model serves and tokenizes at its commit; a local checkpoint passes no revision."""
    for model, revision in PINNED_REVISIONS.items():
        command = _build_serve_command("vllm", model, 8000)
        for flag in ("--revision", "--tokenizer-revision"):
            assert command[command.index(flag) + 1] == revision
    local = _build_serve_command("vllm", LOCAL_CHECKPOINT, 8000)
    assert "--revision" not in local and "--tokenizer-revision" not in local

    loaded = []

    class Tokenizer:
        def convert_tokens_to_ids(self, token):
            return 0

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(model, revision):
            loaded.append((model, revision))
            return Tokenizer()

    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = AutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    for model in (*PINNED_REVISIONS, LOCAL_CHECKPOINT):
        with inference.generation_backend(model, api_base="http://127.0.0.1:9/v1"):
            pass
    assert loaded == [*PINNED_REVISIONS.items(), (LOCAL_CHECKPOINT, None)]

    monkeypatch.setattr(inference.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="no vllm executable"), inference.generation_backend(backend="vllm"):
        pass


def check_sampled_harmony_channels():
    vocabulary = [
        "<|channel|>",
        "analysis",
        "<|message|>",
        "assistantfinal",
        "<|end|>",
        "<|start|>",
        "assistant",
        "final",
        "example",
        "<|return|>",
        "<|call|>",
    ]

    class Tokens:
        def convert_tokens_to_ids(self, token):
            return vocabulary.index(token)

        def decode(self, ids, **kwargs):
            return "".join(vocabulary[i] for i in ids)

    decoder = HarmonyDecoder(Tokens())
    ids = (0, 1, 2, 3, 4, 5, 6, 0, 7, 2, 8, 9)
    prompt = (5, 6)
    response = {
        "choices": [{"token_ids": ids, "finish_reason": "stop"}],
        "prompt_token_ids": prompt,
        "usage": {"completion_tokens": len(ids)},
    }
    generation = _vllm_response(response, decoder)
    assert generation.content == "example"
    assert generation.thinking == "assistantfinal"
    assert generation.thinking_tokens == 1
    assert generation.completion_tokens == len(ids)
    assert generation.prompt_text == "<|start|>assistant"
    assert generation.raw_completion.endswith("example<|return|>")
    cuts = (0, 1, 2, 3, 8)
    response["choices"] = [{"finish_reason": "length", "token_ids": cuts}]
    del response["prompt_token_ids"]
    response["usage"]["completion_tokens"] = len(cuts)
    truncated = _vllm_response(response, decoder)
    assert truncated.prompt_text is None
    assert truncated.thinking_tokens == 2 and truncated.content == "" and truncated.finish_reason == "length"
    response["usage"]["completion_tokens"] += 1
    with pytest.raises(ValueError, match="completion usage"):
        _vllm_response(response, decoder)
