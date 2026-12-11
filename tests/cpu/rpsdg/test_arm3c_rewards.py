"""Regression for the actual Arm 3c training rewards, including the bare-verdict case."""

import json
from pathlib import Path

import pytest

from rpsdg.circuits import build_deterministic_certificate, format_verdict_box, generate_circuit_split
from rpsdg.scripts.score_arm3c_lex import score_rollouts


def test_lexicographic_rewards_and_channel_filter(tmp_path: Path) -> None:
    spec = generate_circuit_split("train", count=1, seed=77)[0]
    reasoning, certificate = build_deterministic_certificate(
        spec["circuit"], spec["observations"], spec["eliminations"], spec["survivors"]
    )
    verdict = format_verdict_box(spec["survivors"])
    obs = spec["observations"][0]
    invalid = f"ELIMINATE {spec['survivors'][0]} VIA obs {obs['obs_id']}: predicts 000 != observed {obs['outputs']}"
    completions = [
        {"content": "No verdict."},
        {"content": verdict, "reasoning_content": invalid},
        {"content": verdict},
        {"content": certificate, "reasoning_content": reasoning},
        {"content": certificate, "reasoning_content": "From the provided witness we know the surviving fault."},
    ]
    raw = tmp_path / "harvest.jsonl"
    raw.write_text(json.dumps({"domain": "circuits", "problem_spec": spec, "completions": completions}))
    output, stats = tmp_path / "dataset.jsonl", tmp_path / "summary.json"
    score_rollouts(raw, output, stats)
    row = json.loads(output.read_text())
    assert row["rewards"] == [0.0, 0.40, 0.65, 1.0]
    assert len(row["completions"]) == 4
    assert json.loads(stats.read_text())["stats"]["filtered_leaked_comp"] == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
