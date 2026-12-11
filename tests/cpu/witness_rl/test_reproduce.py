"""A downloaded cache and every original report must agree with the pinned digests."""

import hashlib
import json
import tarfile
from io import BytesIO
from pathlib import Path

import pytest

from witness_rl.reproduce import Source, archived


def test_input_pins_block_a_changed_cache(tmp_path):
    blob = b"official"
    path = tmp_path / "sample"
    path.write_bytes(blob)
    source = Source(path.name, "unused", hashlib.sha256(blob).hexdigest())
    assert source.fetch(tmp_path) == path
    path.write_bytes(b"unofficial")
    with pytest.raises(ValueError, match="digest"):
        source.fetch(tmp_path)


def test_first_fetch_only_caches_verified_bytes(tmp_path):
    upstream = tmp_path / "upstream"
    payload = b"vetted"
    source = Source("cache", upstream.as_uri(), hashlib.sha256(payload).hexdigest())
    upstream.write_bytes(b"wrong version")
    with pytest.raises(ValueError, match="digest"):
        source.fetch(tmp_path)
    assert not (tmp_path / "cache").exists()
    upstream.write_bytes(payload)
    cached = source.fetch(tmp_path)
    upstream.unlink()
    assert source.fetch(tmp_path) == cached
    assert cached.read_bytes() == payload


def test_archive_rejects_symbolic_links(tmp_path):
    archive = tmp_path / "archive.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        item = tarfile.TarInfo("verified_metrics.json")
        item.type = tarfile.SYMTYPE
        item.linkname = "other"
        tar.addfile(item)
    with pytest.raises(ValueError, match="archive member"):
        archived(archive, tmp_path)


def test_only_the_verified_report_is_copied_from_an_archive(tmp_path):
    paths = tmp_path / "output"
    paths.mkdir()
    archive = tmp_path / "archive.tar.gz"
    report = b'{"model":"experiment"}'
    for digest in (hashlib.sha256(report).hexdigest(), "invalid"):
        metadata = {"evaluations": {"base": {"path": "evals/one.json", "sha256": digest}}}
        with tarfile.open(archive, "w:gz") as tar:
            for name, data in (
                ("verified_metrics.json", json.dumps(metadata).encode()),
                ("evals/one.json", report),
                ("../outside", b""),
            ):
                item = tarfile.TarInfo(name)
                item.size = len(data)
                tar.addfile(item, BytesIO(data))
        if digest == "invalid":
            with pytest.raises(ValueError, match="digest"):
                archived(archive, paths)
        else:
            actual = archived(archive, paths)
            assert actual == {"base": paths / "one.json"}
            assert actual["base"].read_bytes() == report
            assert not Path(tmp_path / "outside").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
