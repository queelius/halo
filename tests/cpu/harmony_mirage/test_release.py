"""The retraining command must use the exact release rather than a new harvest."""

import hashlib
import io
import json
from pathlib import Path

import pytest
import yaml

from harmony_mirage import release


def test_release_round_trip(monkeypatch, tmp_path, capsys):
    data = b'{"messages": []}\n'
    calls = []

    def fetch(url, timeout):
        calls.append((url, timeout))
        return io.BytesIO(data)

    monkeypatch.setattr(release, "DIGEST", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(release, "urlopen", fetch)
    dest = tmp_path / "data" / "train.jsonl"
    release.main(["--output", str(dest)])
    assert json.loads(capsys.readouterr().out) == {"rows": 1, "sha256": release.DIGEST, "file": str(dest)}
    assert dest.read_bytes() == data and release.stage(dest) == 1
    assert len(calls) == 1 and f"/resolve/{release.REVISION}/{release.SOURCE}" in calls[0][0]


@pytest.mark.parametrize("cached", [True, False])
def test_bad_training_bytes_rejected(monkeypatch, tmp_path, cached):
    monkeypatch.setattr(release, "urlopen", lambda *a, **k: io.BytesIO(b"garbled"))
    output = tmp_path / "train.jsonl"
    if cached:
        output.write_bytes(b"old")
    with pytest.raises(ValueError, match="digest"):
        release.stage(output)
    if cached:
        assert output.read_bytes() == b"old"
    else:
        assert not output.exists()


def test_manifest_uses_released_rows():
    root = Path(__file__).resolve().parents[3]
    manifest = yaml.safe_load((root / "competition/submission.yaml").read_text())
    training = manifest["finetune"]
    recipe = yaml.safe_load((root / training["recipe"]).read_text())
    assert training["dataset"] == f"https://huggingface.co/datasets/{release.DATASET}"
    assert manifest["extra"]["dataset_revision"] == release.REVISION
    assert manifest["extra"]["training_sha256"] == release.DIGEST
    assert recipe["dataset"] == [str(release.DEFAULT_OUTPUT)]
    assert "python3 -m harmony_mirage.release" in training["command"]
    assert "harvest_self" not in training["command"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
