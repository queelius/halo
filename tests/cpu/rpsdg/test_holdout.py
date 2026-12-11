"""Audit the release split independently of model outputs."""

from __future__ import annotations

import copy
import json

import pytest

from rpsdg import eval as evaluation
from rpsdg.circuits import generate_circuit_split
from rpsdg.holdout import AUDIT, arithmetic, circuit_key, heldout_integrals, proportional_pairs
from rpsdg.prompts import make_circuit_user_prompt


def test_two_nonlinear_aliases_and_near_miss():
    report = json.loads(AUDIT.read_text())
    table = report["proportional"]
    assert len(table) == 2 and report["formula_pairs"] == 748 * 142
    examples = proportional_pairs(
        [r["train"] for r in table] + ["x**2*exp(x**2)"], [r["test"] for r in table] + ["log(x**2+1)"]
    )
    assert {r["index"]: r["ratio"] for r in examples} == {0: "6*E", 1: "2"}
    assert len(examples) == 2
    with pytest.raises(ValueError):
        arithmetic("x+y")


def test_reference_split_filters_by_audited_content():
    source = evaluation.load_eval_split("ood_integrals")
    expected = heldout_integrals(source)
    assert len(expected) == 140
    heldout = evaluation.load_eval_split("heldout", seed=137)
    assert heldout[:140] == expected
    assert heldout[140:] == evaluation.load_eval_split("circuits_test", seed=137)
    frozen = {row["problem_id"] for row in json.loads(AUDIT.read_text())["proportional"]}
    assert not frozen.intersection(row["problem_id"] for row in heldout)
    bad = copy.deepcopy(source)
    next(x for x in bad if x["problem_id"] in frozen)["integrand_str"] = "x+1"
    with pytest.raises(ValueError, match="Changed"):
        heldout_integrals(bad)
    with pytest.raises(ValueError, match="Missing"):
        heldout_integrals(expected)


def test_circuit_identity_ignores_names_and_observations():
    example = generate_circuit_split("test", seed=42, count=3)
    assert len({circuit_key(make_circuit_user_prompt(item)) for item in example}) == 1
    item = example[0]
    prompt = make_circuit_user_prompt(item)
    gate = item["circuit"]["gates"][0]["name"]
    assert circuit_key(prompt.replace(gate, "renamed")) == item["topology_hash"]
    with pytest.raises(ValueError, match="gate representation"):
        circuit_key(prompt.replace(" = ", " == ", 1))


@pytest.mark.parametrize("visible", [False, True])
def test_live_and_offline_modes_agree_on_scoring_channels(tmp_path, monkeypatch, visible):
    example = evaluation.load_eval_split("heldout", max_samples=1)[0]

    def one(items, **kwargs):
        assert items == [example]
        return [
            {
                "content": "",
                "reasoning_content": "\\boxed{" + example["antiderivative_latex"] + "}",
                "problem_id": example["problem_id"],
                "domain": "calculus",
                "gen_tokens": 26,
            }
        ]

    monkeypatch.setattr(evaluation, "_generate_via_api", one)
    target = tmp_path / "summary.json"
    saved = tmp_path / "raw.jsonl"
    evaluation.main(
        [
            "--api-base",
            "http://localhost",
            "--model",
            "mock",
            "--split",
            "heldout",
            "--max-samples",
            "1",
            "--output",
            str(target),
            "--save-predictions",
            str(saved),
        ]
        + (["--visible-only"] if visible else [])
    )
    outcome = json.loads(target.read_text())
    row = json.loads(saved.read_text())
    replay = evaluation.score_predictions_file(saved, split="heldout", max_samples=1, visible_only=visible)
    assert row["strict_ok"] is (not visible)
    assert outcome["visible_only"] is row["visible_only"] is visible
    assert outcome["strict_accuracy"] == replay["strict_accuracy"] == float(not visible)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
