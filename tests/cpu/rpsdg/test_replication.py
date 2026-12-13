"""The published comparisons are recomputable without inference or model downloads."""

from __future__ import annotations

import copy
import itertools
import json
import re

import pytest

from rpsdg import audit_answers, replication, structure
from rpsdg.circuits import Circuit, build_deterministic_certificate, generate_circuit_split
from rpsdg.holdout import arithmetic
from rpsdg.paired import Trial, compare, sign_p


@pytest.fixture(scope="module")
def heldout():
    return replication.verified("heldout")


def test_paired_counts(heldout):
    values = replication.analyze(heldout, 1600, draws=800)
    primary = values["headline"]["strict"]
    assert (primary["control"], primary["treatment"]) == (282, 528)
    assert primary["units"] == 290 and primary["observations"] == 870
    assert primary["gains"] - primary["losses"] == 246
    assert primary["ci95_pp"][0] > 20
    assert values["merge_proportional"]["units"] == 288
    assert values["drop_later_alias"]["observations"] == 864
    assert values["unseen_shapes"]["units"] == 134
    assert values["combined_sensitivity"]["treatment"] == 496
    assert values["accepted_integrals"] == {
        "base": {"corroborated": 276, "conflict": 2},
        "trained": {"corroborated": 325, "conflict": 1},
    }


def test_long_counts():
    values = replication.analyze(replication.verified("long"), 4096, draws=500)
    test = values["circuits_test"]
    assert test["whole_strict"]["units"] == 150
    assert test["strict"]["treatment"] == 220
    assert test["verdict"]["control"] == 430
    assert test["verdict"]["treatment"] == 338
    assert values["circuits_extrap"]["strict"]["observations"] == 270


def test_fail_closed(heldout):
    with pytest.raises(ValueError, match="No release"):
        replication.verified("other")
    for key, value in [("public_ok", 0), ("n_tokens", 2000), ("numerical", "unknown")]:
        row = copy.deepcopy(heldout[0])
        row["base"][key] = value
        with pytest.raises(ValueError):
            replication.validate("heldout", [row])
    with pytest.raises(ValueError, match="reference"):
        replication.validate("heldout", heldout[::-1])
    with pytest.raises(ValueError, match="triplet"):
        replication.contrast(heldout[:2], "strict", whole=True)


def test_zero_and_nonzero_block_signs():
    weights = [1, 0, -2, 2, 3, 3]
    exact = sum(
        abs(sum(a * b for a, b in zip(pattern, weights, strict=True))) >= abs(sum(weights))
        for pattern in itertools.product((-1, 1), repeat=len(weights))
    ) / 2 ** len(weights)
    assert sign_p(weights) == exact
    assert sign_p([0] * 3) == 1
    assert compare([Trial("one", True, False)] * 3, draws=100)["p_exact"] == 1
    with pytest.raises(ValueError):
        compare([])
    with pytest.raises(TypeError):
        compare([Trial("one", 0, True)])
    with pytest.raises(ValueError):
        compare([Trial(1, True, False, "a"), Trial(1, False, True, "b")])


def test_parallel_proof_check_detects_wrong_predictions():
    item = generate_circuit_split("test", count=3, seed=42)[0]
    circuit = Circuit.from_dict(item["circuit"])
    assert structure.signatures(circuit)["topology"] == item["topology_hash"]
    _, answer = build_deterministic_certificate(circuit, item["observations"], item["eliminations"], item["survivors"])
    row = {"content": answer, "gen_tokens": 355, "visible_only": True, "verified_ok": True, "strict_ok": True}
    assert audit_answers.checked(item, row)["fully_consistent"]
    bad = re.sub(r"predicts ([01])", lambda m: "predicts " + str(1 - int(m[1])), answer, count=1)
    report = audit_answers.proof(item, bad)
    assert report["visible_verdict_ok"] and not report["independent"] and report["invalid"]["prediction"] == 1
    row["content"] = ""
    with pytest.raises(ValueError, match="score"):
        audit_answers.checked(item, row)
    assert not audit_answers.proof(item, answer + "\nELIMINATE ???")["independent"]


def test_numerical_derivative_checks_both_sides():
    f = arithmetic("1/(x*sqrt(x**2-1))")
    partial = arithmetic("acos(1/x)")
    result = audit_answers.verify(f, partial)
    assert result["result"] == "conflict"
    assert result["observations"]["mismatch"] > 0
    assert audit_answers.verify(arithmetic("2*x"), arithmetic("x**2"))["result"] == "corroborated"
    assert audit_answers.verify(arithmetic("sqrt(-x**2-1)"), arithmetic("x"))["result"] == "insufficient"


def test_duplicate_and_changed_prompt(tmp_path):
    row = {"problem_id": "e", "seed": 42}
    p = tmp_path / "replies.jsonl"
    p.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        audit_answers.read_file(p)
    with pytest.raises(ValueError, match="prompt"):
        audit_answers.assess(({"prompt_hash": "1"}, {}, {"base": {"prompt_hash": "2"}}))
    with pytest.raises(ValueError, match="Unknown"):
        list(audit_answers.reference("bad"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
