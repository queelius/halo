"""Fetch the frozen public inputs. Existing files must match, so offline rechecks make no requests."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path, PurePosixPath

from groundcheck.eval import DEFAULT_HF_DATASET, PINNED_DATASET_REVISIONS
from groundcheck.scripts.quote_panel import ARCHIVE_SHA256


def materialize(output: Path, manifest: dict, *, archive: bool) -> None:
    dataset, rev = manifest["dataset"], manifest["dataset_revision"]
    if dataset != DEFAULT_HF_DATASET or PINNED_DATASET_REVISIONS[dataset] != rev:
        raise ValueError("Dataset revision changed")
    files = {}
    for name, digest in manifest["input_sha256"].items():
        if PurePosixPath(name).name != name or not name.endswith(".jsonl"):
            raise ValueError("Invalid input name")
        files["data/" + name] = digest
    if archive:
        files["results/trajectories.tar.gz"] = ARCHIVE_SHA256
    for filename, digest in files.items():
        path = output / filename
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Unexpected contents of {filename}")
            continue
        url = f"https://huggingface.co/datasets/{dataset}/resolve/{rev}/{filename}"
        with urllib.request.urlopen(url, timeout=120) as source:
            contents = source.read(16 * 1024 * 1024)
        if hashlib.sha256(contents).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {filename}")
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as dest:
            dest.write(contents)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--archive", action="store_true", help="Also fetch the historical predictions")
    args = p.parse_args()
    artifacts = Path(__file__).resolve().parents[1] / "artifacts"
    manifest = json.loads((artifacts / "review.json").read_text())["run_manifest"]
    materialize(args.output, manifest, archive=args.archive)


if __name__ == "__main__":
    main()
