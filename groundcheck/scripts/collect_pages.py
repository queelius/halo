"""Optional paid Firecrawl refresh of the released URL list. Live pages may change."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from groundcheck import load_jsonl
from groundcheck.eval import scrape_firecrawl_live

PAGE_INDEX = "25d5aa50d1ca184db9b859eb168df48253706d265eefb6b901fe10a364b45645"


def collect(index: Path, output: Path, *, api_key: str) -> None:
    """Use only the pinned list and resume a partial snapshot without charging twice for a completed page."""
    if hashlib.sha256(index.read_bytes()).hexdigest() != PAGE_INDEX:
        raise ValueError("Unexpected URL manifest")
    rows = load_jsonl(index)
    previous = load_jsonl(output) if output.exists() else []
    for saved, meta in zip(previous, rows, strict=False):
        if any(saved[k] != meta[k] for k in ("split", "host", "url")) or not saved.get("markdown"):
            raise ValueError("Invalid snapshot prefix")
    if len(previous) > len(rows):
        raise ValueError("Unexpected pages in snapshot")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as target:
        for meta in rows[len(previous) :]:
            page = urlsplit(meta["url"])
            if page.scheme != "https" or (page.hostname or "").removeprefix("www.") != meta["host"]:
                raise ValueError("Unexpected origin")
            text = scrape_firecrawl_live(meta["url"], api_key=api_key)
            if len(text.strip()) < 800:
                raise ValueError(f"Page {meta['doc_id']} is too short. Resolve the change before retrying.")
            row = {k: meta[k] for k in ("split", "host", "url")}
            row.update(markdown=text[:32000], scraped_at=datetime.now(UTC).isoformat())
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
            target.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    collect(args.manifest, args.output, api_key=os.environ["FIRECRAWL_API_KEY"])


if __name__ == "__main__":
    main()
