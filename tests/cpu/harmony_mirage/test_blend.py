import json

import pytest

from harmony_mirage.probes.blend import INDEX, average, produce, revision, tensor_sha256

torch = pytest.importorskip("torch")
safetensors = pytest.importorskip("safetensors.torch")


def test_average_uses_float32_and_tracks_midpoint_rounding():
    first = torch.tensor([4, 0, 1, 1.0078125], dtype=torch.bfloat16)
    second = torch.tensor([4, 2, 1.0078125, 1.015625], dtype=torch.bfloat16)
    result, stats = average(first, second, block=1)
    expected = torch.tensor([4, 1, 1, 1.015625], dtype=torch.bfloat16)
    assert torch.equal(expected, result)
    assert stats == {"elements": 4, "shared": 1, "left_only": 1, "right_only": 1, "interior": 1}
    assert torch.equal(average(first, first)[0], first)
    with pytest.raises(ValueError, match="Mismatched"):
        average(first, second.float())
    with pytest.raises(ValueError, match="dtype"):
        average(first.long(), second.long())
    with pytest.raises(ValueError, match="finite"):
        average(first, second * float("inf"))


def test_streamed_midpoint_resumes_and_detects_changed_sources(tmp_path):
    dirs = (tmp_path / "full", tmp_path / "final")
    for i, folder in enumerate(dirs):
        folder.mkdir()
        shard = f"model_{i}.safetensors"
        weights = {"a": torch.tensor([i + 1.0]), "b": torch.tensor([7])}
        safetensors.save_file(weights, folder / shard)
        (folder / INDEX).write_text(json.dumps({"weight_map": dict.fromkeys(weights, shard)}))
        for name in (
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
        ):
            (folder / name).write_text("mock")
    dst = tmp_path / "midpoint"
    result = produce(dirs, dst, {"full": "A", "final": "B"})
    assert result["verified"] == 2
    tensors = safetensors.load_file(dst / "model_0.safetensors")
    assert tensors["a"].item() == 1.5 and tensors["b"].item() == 7
    assert result["revision"] == revision({k: tensor_sha256(t) for k, t in tensors.items()})
    assert result == produce(dirs, dst, result["sources"])
    with pytest.raises(ValueError, match="prior midpoint"):
        produce(dirs, dst, {"full": "A", "final": "C"})
    with pytest.raises(ValueError, match="overwrite"):
        produce(dirs, dirs[0], {})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
