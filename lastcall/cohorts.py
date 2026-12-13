"""Reconstruct label-blind overlap measurements and literal value matches from source."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lastcall.protocol import holdout, similarity
from lastcall.replay import appears
from lastcall.task import load


def derive(folder: Path) -> dict:
    train = load(folder / "train.jsonl")
    test = load(folder / "test.jsonl")
    corrections = holdout(train, test)
    records = {
        "transfer": load(folder / "transfer.jsonl"),
        "fresh": load(folder / "fresh.jsonl"),
        "contrast": load(folder / "contrast.jsonl"),
    }
    matches = {
        name: {c.uid: [f.key for f in c.fields if appears(c.reply, f.value)] for c in cases}
        for name, cases in records.items()
    }
    digests = {
        stem: hashlib.sha256((folder / (stem + ".jsonl")).read_bytes()).hexdigest()
        for stem in ("train", "dev", "test", "sft", "matched", "transfer", "fresh", "contrast")
    }
    return {"similarity": similarity(train, corrections), "matches": matches, "sha256": digests}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    a.out.write_text(json.dumps(derive(a.sets), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
