"""Refresh only approved sources and validate a partial crawl before incurring charges."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from groundcheck import load_jsonl, save_jsonl
from groundcheck.scripts import collect_pages


def test_paid_refresh_checks_pin_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest, output = tmp_path / "index.jsonl", tmp_path / "snapshot.jsonl"
    rows = [
        {"doc_id": i, "host": "example.org", "url": f"https://www.example.org/{i}", "split": "train"} for i in range(2)
    ]
    save_jsonl(manifest, rows)
    calls = []

    def scrape(url: str, *, api_key: str) -> str:
        assert api_key == "fake"
        calls.append(url)
        return "word " * 6600 if len(calls) != 2 else "too short"

    monkeypatch.setattr(collect_pages, "scrape_firecrawl_live", scrape)
    with pytest.raises(ValueError, match="manifest"):
        collect_pages.collect(manifest, output, api_key="fake")
    assert not calls
    monkeypatch.setattr(collect_pages, "PAGE_INDEX", hashlib.sha256(manifest.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="too short"):
        collect_pages.collect(manifest, output, api_key="fake")
    assert len(load_jsonl(output)) == 1
    collect_pages.collect(manifest, output, api_key="fake")
    assert calls == [row["url"] for row in rows] + [rows[-1]["url"]]
    assert all(len(row["markdown"]) == 32000 for row in load_jsonl(output))
    save_jsonl(output, [{**rows[0], "split": "test", "markdown": "x"}])
    with pytest.raises(ValueError, match="prefix"):
        collect_pages.collect(manifest, output, api_key="fake")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
