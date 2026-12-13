"""Exercise both inference processes with tiny in-memory records."""

import gzip
import importlib
import json
import sys
from hashlib import sha256
from types import SimpleNamespace as NS

import pytest

from witness_rl import prompt_archive as archive
from witness_rl import prompt_panel as panel
from witness_rl.data import Item


def test_optional_prompt_generation(monkeypatch, tmp_path):
    qs = [panel.Query(Item("gsm8k:test:150", "a", "9", "test"), "template", True, None)]
    requests = panel.prompts(qs)
    ids = {"prompt_token_ids": [1, 2, 3]}
    digest = sha256(json.dumps([ids] * len(requests)).encode()).hexdigest()

    def registered(_):
        return qs, requests

    class Tokenizer:
        @staticmethod
        def from_pretrained(*a, **kwargs):
            return Tokenizer()

        def apply_chat_template(self, messages, **kwargs):
            assert not kwargs["enable_thinking"]
            return messages[0]["content"]

        def encode(self, text, **kwargs):
            return ids["prompt_token_ids"]

    class Mock:
        def __init__(self, model, **kwargs):
            assert kwargs == panel.ENGINE

        def generate(self, prompts, sampling_params, use_tqdm):
            assert [s.seed for s in sampling_params] == [q["seed"] for q in requests]
            return [
                NS(
                    prompt_token_ids=p["prompt_token_ids"],
                    outputs=[NS(token_ids=[7], text="Final answer: 9", finish_reason="stop")],
                )
                for p in prompts
            ]

    def snapshot(name, revision, token, allow_patterns):
        assert token is False
        return tmp_path

    for name, ns in [
        ("transformers", NS(AutoTokenizer=Tokenizer)),
        ("huggingface_hub", NS(snapshot_download=snapshot)),
        ("vllm", NS(LLM=Mock, SamplingParams=NS)),
    ]:
        monkeypatch.setitem(sys.modules, name, ns)
    monkeypatch.setattr(panel, "registered", registered)
    monkeypatch.setattr(panel, "TOKEN_DIGEST", digest)
    monkeypatch.setattr(archive, "registered", registered)
    monkeypatch.setattr(archive, "TOKEN_DIGEST", digest)
    mod = importlib.import_module("witness_rl.prompt_infer")
    try:
        monkeypatch.setattr(mod, "version", lambda _: "v")
        monkeypatch.setattr(mod, "subprocess", NS(check_output=lambda *a, **kwargs: "one gpu"))
        for side in ("base", "trained"):
            monkeypatch.setattr(sys, "argv", ["script", side, "ignored", str(tmp_path)])
            mod.main()
        with pytest.raises(FileExistsError):
            mod.main()
        with pytest.raises(ValueError, match="Record mismatch"):
            mod.record({}, ids, NS(prompt_token_ids=[]))
        with pytest.raises(ValueError, match="Generation error"):
            mod.record({}, ids, NS(prompt_token_ids=[1, 2, 3], outputs=[NS(finish_reason="error")]))
        output = tmp_path / "archive.gz"
        monkeypatch.setattr(sys, "argv", ["script", "ignored", str(tmp_path), str(output)])
        archive.main()
        assert json.loads(gzip.decompress(output.read_bytes()))[0]["cells"]["trained_example"][0]["number"] == 0
    finally:
        sys.modules.pop(mod.__name__, None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
