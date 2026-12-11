"""Avoid drifting inputs, partial writes or network calls to verify complete snapshots."""

import hashlib
import io
from urllib import request

import pytest

from groundcheck.eval import DEFAULT_HF_DATASET, PINNED_DATASET_REVISIONS
from groundcheck.scripts.snapshot import materialize


def test_fetch_validate_and_reuse_without_network(tmp_path, monkeypatch):
    contents = b"{}\n"
    manifest = {
        "dataset": DEFAULT_HF_DATASET,
        "dataset_revision": PINNED_DATASET_REVISIONS[DEFAULT_HF_DATASET],
        "input_sha256": {"test.jsonl": hashlib.sha256(contents).hexdigest()},
    }
    calls = []

    def serve(url, timeout):
        calls.append(url)
        return io.BytesIO(contents)

    monkeypatch.setattr(request, "urlopen", serve)
    for _ in range(2):
        materialize(tmp_path, manifest, archive=False)
    assert len(calls) == 1 and manifest["dataset_revision"] in calls[0]
    (tmp_path / "data" / "test.jsonl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Unexpected contents"):
        materialize(tmp_path, manifest, archive=False)
    assert len(calls) == 1
    with pytest.raises(ValueError, match="Invalid input name"):
        materialize(tmp_path, {**manifest, "input_sha256": {"../outside.jsonl": "digest"}}, archive=False)
    assert len(calls) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
