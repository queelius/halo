"""Stage the exact training file and launch Halo SFT on one GPU."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from lastcall.eval import datafile
from lastcall.task import BASE, REV


def stage(folder: Path | None = None, config: Path = Path("lastcall/sft.yaml")) -> Path:
    recipe = yaml.safe_load(config.read_text())
    if recipe["model_name_or_path"] != BASE or recipe["model_revision"] != REV or len(recipe["dataset"]) != 1:
        raise ValueError("Unexpected base or dataset")
    target = Path(recipe["dataset"][0])
    source = datafile("sft.jsonl", folder)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if not target.is_file() or target.read_bytes() != source.read_bytes():
            raise FileExistsError("Different training data at the configured path")
    else:
        with source.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--stage-only", action="store_true")
    args = parser.parse_args()
    config = Path("lastcall/sft.yaml")
    stage(args.data_dir, config)
    if not args.stage_only:
        output = Path(yaml.safe_load(config.read_text())["output_dir"])
        if output.exists() and any(output.iterdir()):
            raise FileExistsError("Nonempty training destination")
        subprocess.run([sys.executable, "scripts/training/sft.py", str(config)], check=True)


if __name__ == "__main__":
    main()
