"""Stage the eight-sample groups from the measured run inside Halo's training image."""

from __future__ import annotations

import json
import sys
from hashlib import sha256
from pathlib import Path

import yaml

from witness_rl.reproduce import ARTIFACTS, HUB, Source

RECIPE = ARTIFACTS.parent / "configs/offline_grpo_prepend_witness_aws_retrain.yaml"


def stage(recipe: Path = RECIPE, logs: Path = ARTIFACTS / "training_steps.json") -> Path:
    record = json.loads(logs.read_bytes())["prepend_witness"]
    raw = recipe.read_bytes()
    if sha256(raw).hexdigest() != record["config_sha256"]:
        raise ValueError("Recipe differs from the measured run")
    config = yaml.safe_load(raw)
    (name,) = config["dataset"]
    target = Path(name)
    for path in (Path(config["output_dir"]), target.parents[1] / "merged/prepend_witness"):
        if path.exists() and any(path.iterdir()):
            raise FileExistsError(f"Use a clean scratch volume, found existing results under {path}")
    target.parent.mkdir(parents=True, exist_ok=True)
    return Source(target.name, f"{HUB}/{target.name}", record["dataset_sha256"]).fetch(target.parent)


if __name__ == "__main__":
    sys.stdout.write(f"{stage()}\n")
