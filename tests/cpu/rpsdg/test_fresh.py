"""Behavior of the training-screened generator, including comparison failures."""

from __future__ import annotations

import json

import numpy as np
import pytest

from rpsdg import fresh
from rpsdg.eval import load_eval_split, score_predictions_file
from rpsdg.holdout import arithmetic, near_matches, probe, proportional_pairs


def test_registry_and_legacy():
    table = fresh.registry()
    assert len(table["topologies"]) == 1302 and len(table["integrands"]) == 748
    audit = json.loads(fresh.DIAGNOSTIC.read_text())
    assert len({m["problem_id"] for m in audit["proportional"]}) == 15
    assert audit["legacy_seed"] == 999 and audit["legacy_integrals"] == 60


def test_invalid_registry(tmp_path, monkeypatch):
    registry = fresh.registry()
    registry["integrands"][0] = "x"
    p = tmp_path / "modified.json"
    p.write_text(json.dumps(registry))
    monkeypatch.setattr(fresh, "REGISTRY", p)
    with pytest.raises(ValueError, match="registry"):
        fresh.registry()


def test_equivalence_on_the_phase_cut():
    v = probe(arithmetic("sin(2*x)"))
    assert near_matches(np.stack([v]), probe(arithmetic("-3*sin(2*x)"))).tolist() == [0]
    changed = v.copy()
    changed[:, 1] += 2 * np.pi
    assert near_matches(np.stack([v]), changed).tolist() == [0]
    changed[7, 0] += 0.001
    assert len(near_matches(np.stack([v]), changed)) == 0


def test_filter_earlier_selected_and_training(monkeypatch):
    def build(_, sizes, **kwargs):
        tier = next(iter(sizes))
        values = ["2*asinh(x)", "log(x + sqrt(x**2+1))", "x**2", "4*x**2", f"x**{tier}"]
        return [{"integrand_str": x} for x in values]

    monkeypatch.setattr(fresh, "generate_calculus_split", build)
    assert [x["integrand_str"] for x in fresh.screened(2, 3, ["asinh(x)"])] == ["x**2", "x**4", "x**5"]
    with pytest.raises(ValueError, match="Insufficient"):
        fresh.screened(2, 3, ["asinh(x)", "x**2", "x**3"])
    assert fresh.screened(1, 0, []) == []


def test_end_to_end_judge_path(monkeypatch):
    table = fresh.registry()
    # Keep this unit test fast. Full regeneration is checked in the integration audit.
    sample = dict(table, integrands=table["integrands"][:2])
    monkeypatch.setattr(fresh, "registry", lambda: sample)
    monkeypatch.setattr(fresh, "load_ood_integrals", lambda: [])
    with pytest.raises(ValueError, match="positive"):
        fresh.generate_fresh(42, 0)
    small = load_eval_split("fresh", seed=999, max_samples=2)
    assert len(small) == 2 and small[0]["problem_id"].startswith("calc_screened_s999")
    assert small[1]["topology_hash"] not in table["topologies"]
    assert not proportional_pairs(sample["integrands"], [small[0]["integrand_str"]])


def test_joint_screen_stable_across_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(fresh, "registry", lambda: {"topologies": [], "integrands": ["2*x"]})
    monkeypatch.setattr(fresh, "load_ood_integrals", lambda: [])

    def generate(_, sizes, **kwargs):
        return [{"integrand_str": s, "domain": "calculus"} for s in ("x**2", "3*x**2", "x**3")]

    monkeypatch.setattr(fresh, "generate_calculus_split", generate)
    with pytest.raises(ValueError, match="distinct"):
        fresh.fresh_panels([1, 1])
    panels = fresh.fresh_panels([9, 2], total=1)
    assert panels == fresh.fresh_panels([2, 9], total=1)
    assert [panels[k][0]["integrand_str"] for k in (2, 9)] == ["x**2", "x**3"]
    preds = tmp_path / "partial.jsonl"
    data = {
        "seed": 9,
        "problem_id": panels[9][0]["problem_id"],
        "content": "",
        "fresh_panel": {"seeds": [2, 9], "size": 1},
    }
    preds.write_text(json.dumps(data) + "\n")
    result = score_predictions_file(preds, split="fresh", visible_only=True)
    assert result["missing"] == 0 and result["correct"] == 0
    with pytest.raises(ValueError, match="count"):
        score_predictions_file(preds, split="fresh", max_samples=3)
    preds.write_text(json.dumps(data) + "\n" + json.dumps(dict(data, fresh_panel=None)))
    with pytest.raises(ValueError, match="Mixed"):
        score_predictions_file(preds, split="fresh")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
