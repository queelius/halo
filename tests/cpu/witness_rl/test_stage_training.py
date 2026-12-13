"""Dataset provenance and clean scratch checks."""

import json
from hashlib import sha256

import pytest
import yaml

from witness_rl.stage_training import ARTIFACTS, RECIPE, stage


def test_stage(tmp_path):
    recipe = tmp_path / "config.yaml"
    steps = tmp_path / "records.json"
    data = tmp_path / "datasets" / "rows.jsonl"
    data.parent.mkdir()
    data.write_text("[]\n")
    ckpt = tmp_path / "ckpt"
    recipe.write_text(yaml.safe_dump({"dataset": [str(data)], "output_dir": str(ckpt)}))
    steps.write_text(
        json.dumps(
            {
                "prepend_witness": {
                    "config_sha256": sha256(recipe.read_bytes()).hexdigest(),
                    "dataset_sha256": sha256(data.read_bytes()).hexdigest(),
                }
            }
        )
    )
    assert stage(recipe, steps) == data
    data.write_text("changed")
    with pytest.raises(ValueError, match="digest"):
        stage(recipe, steps)
    ckpt.mkdir()
    (ckpt / "existing").touch()
    with pytest.raises(FileExistsError):
        stage(recipe, steps)
    recipe.write_text("changed")
    with pytest.raises(ValueError, match="Recipe"):
        stage(recipe, steps)


def test_training_digest_and_recipe():
    logs = json.loads((ARTIFACTS / "training_steps.json").read_bytes())["prepend_witness"]
    assert logs["config_sha256"] == sha256(RECIPE.read_bytes()).hexdigest()
    assert logs["dataset_sha256"] == "9dfc10c9f6c48be1a1c94771bbf66db8aa6acccbdf33021206c9bc9966ed38b8"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
