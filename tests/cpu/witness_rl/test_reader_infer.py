"""Exercise the G4 run protocol without loading GPU packages or fetching a model."""

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from witness_rl import MODEL_ID, MODEL_REVISION, LocalCheckpoint
from witness_rl.reader import CONDITIONS, SEEDS
from witness_rl.reader_stress import CONDITIONS as STRESS_CONDITIONS
from witness_rl.reader_transfer import CONDITIONS as TRANSFER_CONDITIONS
from witness_rl.replication import replicate


def test_reader_studies_use_the_same_model_and_settings(monkeypatch, tmp_path):
    seen = []
    outputs = []

    def snapshot(model, revision, token, allow_patterns):
        assert model == MODEL_ID and revision == MODEL_REVISION
        assert token is False and "*.safetensors" in allow_patterns
        return "local"

    class Tokenizer:
        @classmethod
        def from_pretrained(cls, path):
            assert path == "local"
            return cls()

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is False and kwargs["add_generation_prompt"]
            return messages[0]["content"]

        def encode(self, text, add_special_tokens):
            assert not add_special_tokens
            return [len(text)]

    class Engine:
        def __init__(self, model, **kwargs):
            assert model == "local" and kwargs["dtype"] == "bfloat16"
            seen.append(kwargs)

        def generate(self, prompts, sampling_params, use_tqdm):
            for params in sampling_params:
                assert params.seed in SEEDS and params.max_tokens == 512 and params.temperature == 0.7
            outputs.append(len(prompts))
            sample = SimpleNamespace(text="Final answer: 0", token_ids=[3, 4], finish_reason="stop")
            return [SimpleNamespace(prompt_token_ids=row["prompt_token_ids"], outputs=[sample]) for row in prompts]

    for name, kwargs in (
        ("huggingface_hub", {"snapshot_download": snapshot}),
        ("transformers", {"AutoTokenizer": Tokenizer}),
        ("vllm", {"LLM": Engine, "SamplingParams": SimpleNamespace}),
        ("torch", {"cuda": SimpleNamespace(get_device_name=lambda: "mock")}),
    ):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(__version__="test", **kwargs))
    monkeypatch.setattr(sys, "argv", ["driver", "--model", MODEL_ID, "--output-dir", str(tmp_path)])
    module = runpy.run_module("witness_rl.reader_infer", run_name="__main__")
    assert len(seen) == 1
    assert sum(outputs) == len(SEEDS) * (460 + 100 + 128 * (len(CONDITIONS) + len(STRESS_CONDITIONS)))
    for filename, conditions in (("order", CONDITIONS), ("stress", STRESS_CONDITIONS)):
        report = json.loads((tmp_path / f"{filename}.json").read_text())
        assert report["revision"] == MODEL_REVISION and report["engine"] == seen[0]
        assert len(report["rows"]) == len(SEEDS) * len(conditions) * 128
    with pytest.raises(FileExistsError):
        runpy.run_module("witness_rl.reader_infer", run_name="__main__")

    digest = "42" * 32
    candidate = LocalCheckpoint("candidate", Path("local"), digest)
    engine = module["Generator"](candidate)
    report = replicate(candidate, engine.batch)
    assert report["model"] == engine.metadata["model"] == "candidate"
    assert report["model_revision"] == engine.metadata["revision"] == digest
    assert len(report["items"]) == 460 * len(SEEDS)
    transfer = engine.score_reader("transfer")
    assert len(transfer["rows"]) == len(TRANSFER_CONDITIONS) * 64 * len(SEEDS)
    with pytest.raises(ValueError, match="Unknown reader study"):
        engine.score_reader("missing")
    times = json.loads((tmp_path / "timing.json").read_text())
    assert times["chunk_size"] == 384 and times["heldout_seconds"] >= 0
    with pytest.raises(ValueError, match="distinct name"):
        LocalCheckpoint(MODEL_ID, tmp_path, digest)
    for invalid in ("", "b" * 63, "G" * 64):
        with pytest.raises(ValueError, match="SHA-256"):
            LocalCheckpoint("candidate", tmp_path, invalid)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
