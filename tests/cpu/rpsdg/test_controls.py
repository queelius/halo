"""The stronger prompt and new integrals must survive replay without model access."""

from __future__ import annotations

import copy

import pytest

from rpsdg import controls


@pytest.fixture(scope="module")
def data():
    return controls.load()


@pytest.fixture(scope="module")
def report(data):
    return controls.analyze(data, draws=100)


def test_circuit_conditions(report):
    for panel, expected in {
        "original": (430, 338, 103, 220),
        "protocol": (437, 330, 379, 223),
        "low": (421, 335, 45, 213),
        "reverse": (417, 255, 75, 125),
    }.items():
        metrics = report["circuits"][panel]
        assert tuple(metrics[k][name] for k in ("verdict", "strict") for name in ("control", "treatment")) == expected
        assert metrics["strict"]["units"] == 150
        assert metrics["strict"]["observations"] == 450
    guided = report["circuits"]["protocol"]
    assert guided["checked"] == guided["strict"]
    assert (guided["whole"]["control"], guided["whole"]["treatment"]) == (89, 50)
    assert guided["tokens"]["base"]["at_cap"] == guided["tokens"]["trained"]["at_cap"] == 0


def test_math_units_and_refusals(report):
    for panel, expected in {
        "new": (480, 480, 354, 390, 351, 387),
        "unchanged": (420, 138, 273, 329, 271, 327),
        "affine": (417, 138, 162, 237, 152, 228),
    }.items():
        r = report["calculus"][panel]
        assert (r["strict"]["observations"], r["strict"]["units"]) == expected[:2]
        assert tuple(r[k][n] for k in ("strict", "checked") for n in ("control", "treatment")) == expected[2:]
    lengths = report["calculus"]["new"]["at_limit"]
    assert lengths["neither"] == {"n": 379, "base": 336, "trained": 370}
    assert sum(r["n"] for r in lengths.values()) == 480
    assert sum(r["trained"] - r["base"] for r in lengths.values()) == 36
    assert report["tiers"][5]["delta_pp"] < 0
    both = report["matched"]["both"]
    assert (both["control"], both["treatment"], both["units"]) == (132, 202, 138)
    assert report["sensitivity"]["pool_four_pairs"]["affine"]["units"] == 136
    assert report["sensitivity"]["exclude_flagged_edits"]["observations"] == 407


def test_order_keeps_labels_and_drops_witnesses():
    item = {
        "observations": [{"obs_id": 1, "outputs": "01?"}, {"obs_id": 2, "outputs": "10?"}],
        "circuit": {"outputs": ["a", "b", "c"]},
        "compact_witness": ["irrelevant"],
    }
    original = copy.deepcopy(item)
    flipped = controls.reversed_view(item)
    assert flipped["observations"] == [{"obs_id": 1, "outputs": "?01"}, {"obs_id": 2, "outputs": "?10"}]
    assert flipped["circuit"]["outputs"] == ["c", "b", "a"]
    assert "compact_witness" not in flipped
    assert item == original
    del original["compact_witness"]
    assert controls.reversed_view(flipped) == original


def test_wrong_archive(data, tmp_path, monkeypatch):
    monkeypatch.setattr(controls, "DATA", tmp_path)
    (tmp_path / "controls.json.gz").write_bytes(controls.gzip.compress(b"{}"))
    with pytest.raises(ValueError, match="checksum"):
        controls.load()


def test_bad_math_outcome_or_request(data):
    row = data["calculus"][0]
    q = {"domain": "calculus", **row["question"]}
    for variant, reason in (
        ({"prompt_hash": ""}, "prompt"),
        ({"base": {**row["base"], "n_tokens": 1601}}, "length"),
        ({"base": {**row["base"], "public_strict": 1}}, "Boolean"),
        ({"base": {**row["base"], "public_strict": True, "numerical": "rejected"}}, "derivative"),
    ):
        with pytest.raises(ValueError, match=reason):
            controls.check_request({**row, **variant}, q, "calculus")


def test_bad_proof_and_guidance(data):
    row = data["protocol"][0]
    item = next(q for ref, q in controls.reference("long") if ref["problem"] == row["problem"])
    with pytest.raises(ValueError, match="prompt"):
        controls.check_request(row, item, "low")
    wrong = {**row["base"], "public_ok": False, "public_strict": True}
    with pytest.raises(ValueError, match="proof"):
        controls.check_request({**row, "base": wrong}, item, "protocol")


def test_no_dropped_or_duplicated_math(data, monkeypatch):
    # Reuse the exact pinned questions while exercising invalid archives.
    original = [(r, q) for r, q in controls.reference("heldout") if r["split"] == "ood_integrals" and r["seed"] == 42]
    monkeypatch.setattr(controls, "reference", lambda _: iter(original))
    by_split = {r["split"]: r for r in data["calculus"]}
    for split, row in by_split.items():
        with pytest.raises(ValueError, match="Invalid"):
            controls.math_rows({**data, "calculus": [row, row]})
        with pytest.raises(ValueError, match="Incomplete"):
            controls.math_rows({**data, "calculus": [r for r in data["calculus"] if r["split"] != split]})
    with pytest.raises(ValueError, match="exclusion"):
        controls.math_rows({**data, "excluded": []})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
