"""Replay Halo's normalized advantages and compare with logged, accumulated gradients."""

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from witness_rl import training_signal
from witness_rl.training_signal import compare, summarize


def test_normalization_spreads_an_edit_to_its_whole_group():
    rewards = [[0, 0, 0], [0, 1, 1], [1, 1, 1], [1, 1, 1]]
    settings = {"advantage_method": "z_norm", "gradient_accumulation_steps": 2, "data_seed": 42}
    before = summarize(rewards, settings)
    assert before.stats["varying_groups"] == 1
    assert before.stats["nonzero_advantages"] == 3
    assert len(before.by_step) == 6
    after = summarize([*rewards[:2], [-0.25, 1, 1], rewards[3]], settings)
    delta = compare(before, after)
    assert delta["edited_rewards"] == 1 and delta["edited_groups"] == 1
    assert delta["changed_advantages"] == 3
    assert delta["affected_steps"] in (2, 3)
    assert abs(delta["cosine"] - 2**-0.5) < 0.001
    with pytest.raises(ValueError):
        compare(before, summarize(rewards, dict(settings, data_seed=43)))


def test_step_mask_requires_valid_logged_norms_and_complete_steps():
    gradients = [0.0, 0.25]
    settings = {"advantage_method": "z_norm", "gradient_accumulation_steps": 1, "data_seed": 42}
    basis = summarize([[0.5, 0.5], [1.0, 0.5]], settings)
    rows = [
        {"step": i, "grad_norm": gradients[int(active)], "num_unmasked_output_tokens_seen": 10 * i}
        for i, active in enumerate(basis.by_step, 1)
    ]
    assert basis.check_steps(rows)["matched_steps"] == 4
    assert basis.check_steps(rows)["tokens"] == 40
    for change in (
        {"step": 2},
        {"grad_norm": float("nan")},
        {"grad_norm": -1},
        {"grad_norm": float(not rows[0]["grad_norm"])},
    ):
        with pytest.raises(ValueError):
            basis.check_steps([{**rows[0], **change}, *rows[1:]])
    with pytest.raises(ValueError):
        basis.check_steps(rows[1:])


def test_full_signal_replay_checks_recipe_dataset_and_accumulated_token_counts(tmp_path):
    steps = tmp_path / "steps.json"
    records = {}
    for recipe in Path(training_signal.__file__).with_name("configs").glob("*.yaml"):
        cfg = yaml.safe_load(recipe.read_text())
        if cfg["num_train_epochs"] != 1:
            continue
        name = Path(cfg["output_dir"]).name
        data = tmp_path / Path(cfg["dataset"][0]).name
        row = {"prompt": ["q"], "completions": list(range(8)), "rewards": [0, 1] * 4}
        data.write_text(json.dumps(row) + "\n")
        records[name] = {
            "steps": [{"step": 1, "grad_norm": 0.25, "num_unmasked_output_tokens_seen": 8}],
            "config_sha256": hashlib.sha256(recipe.read_bytes()).hexdigest(),
            "dataset_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
        }
    steps.write_text(json.dumps(records))
    report = training_signal.replay_signal(tmp_path, steps)
    assert len(report["runs"]) == 4 and report["format_to_witness"]["affected_steps"] == 0
    log = records["prepend_format"]
    log["steps"][0]["num_unmasked_output_tokens_seen"] = 9
    steps.write_text(json.dumps(records))
    with pytest.raises(ValueError, match="token"):
        training_signal.replay_signal(tmp_path, steps)
    log["steps"][0]["num_unmasked_output_tokens_seen"] = 8
    for key in ("dataset_sha256", "config_sha256"):
        steps.write_text(json.dumps({**records, "prepend_format": {**log, key: "wrong"}}))
        with pytest.raises(ValueError):
            training_signal.replay_signal(tmp_path, steps)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
