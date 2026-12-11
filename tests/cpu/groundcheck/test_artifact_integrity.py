"""The replay evidence and command must refer to the same evaluator, inputs and scores."""

import hashlib
import json
import shlex
from pathlib import Path

import yaml

import pytest

from groundcheck.eval import CHAMPION_MODEL, DEFAULT_MODEL, PINNED_MODEL_REVISIONS
from groundcheck.scripts.matched import ARMS, SEEDS

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "groundcheck"
ARTIFACTS = PACKAGE / "artifacts"


def test_audit_binds_artifacts_evaluator_and_command():
    review = json.loads((ARTIFACTS / "review.json").read_text())
    for name, digest in review["audit_sha256"].items():
        assert hashlib.sha256((ARTIFACTS / name).read_bytes()).hexdigest() == digest
    manifest = review["run_manifest"]
    for model in manifest["model_manifests"].values():
        assert PINNED_MODEL_REVISIONS[model["model"]] == model["revision"]
    for study in manifest["studies"].values():
        for name, digest in study["code"].items():
            assert hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest() == digest
    submission = yaml.safe_load((ROOT / "competition" / "submission.yaml").read_text())
    assert all((ROOT / name).is_file() for name in submission["artifacts"])
    assert submission["extra"]["model"] == DEFAULT_MODEL
    cmd = shlex.split(submission["run"]["command"])
    assert cmd[:3] == ["python3", "-B", "-c"]
    compile(cmd[3], "<run.command>", "exec")
    digest = hashlib.sha256(
        b"\0".join(
            (PACKAGE / f"{name}.py").read_bytes() for name in ("__init__", "eval", "schema", "prompts", "verifier")
        )
    ).hexdigest()
    assert digest in cmd[3] and CHAMPION_MODEL in cmd[3]
    assert cmd[cmd.index("--seeds") + 1] == ",".join(map(str, SEEDS))
    assert cmd[cmd.index("--split") + 1] == "all"


def test_headline_matches_frozen_outcome_totals():
    submission = yaml.safe_load((ROOT / "competition" / "submission.yaml").read_text())
    result = submission["result"]
    assert result["repeats"] == len(SEEDS) and result["seed"] == SEEDS[0]
    archive = json.loads((ARTIFACTS / "matched_outcomes.json").read_text())["web"]
    direct = json.loads((ARTIFACTS / "selector_votes.json").read_text())
    for arm, field in zip(ARMS, ("baseline", "value"), strict=True):
        rows = [archive[str(seed)][arm]["strict_grounded_ok"] for seed in SEEDS]
        assert all(len(r) == 360 and all(isinstance(x, bool) for x in r) for r in rows)
        assert rows[0] == direct["arms"][f"{arm}_direct"]["strict"]
        assert result[field] == round(100 * sum(map(sum, rows)) / sum(map(len, rows)), 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
