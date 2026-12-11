"""Check expression induction, blinded transfer and program eligibility."""

import ast
import json

import pytest

from harmony_mirage.probes import binding_library
from harmony_mirage.probes.binding_library import invariants, predict, screen, violates
from harmony_mirage.probes.binding_stress import tilings_available
from harmony_mirage.probes.bindings import active, analyze, apply, expand_fixed, field, instantiate, profiles, propose
from harmony_mirage.probes.library_report import Library, library, stress_extension
from harmony_mirage.program_library import Candidate, Example, Pattern, Rule


def test_training_program_polynomial_abstracts_matrix_slots():

    rows = []
    for i, (a, b, n) in enumerate(((1, 2, 51), (2, 3, 72), (4, 1, 99), (3, 2, 101), (3, 3, 77))):
        text = f"a={a}, b={b}, n={n}"
        program = f"m=[[{a * a + b},{a * b}],[{a},1]]\nn={n}\nprint(m[0][0]+n)"
        rows.append(analyze(Example("self", i, text, Pattern.parse(text), program)))
    columns = active([r.row.pattern.values for r in rows])
    algebra = profiles(rows)
    result = list(propose(rows[0], columns, algebra))
    _, plan = result[0]
    values = (5, 6, 201)
    assert [apply(expr, values) for _, expr in plan] == [31, 30, 5, 1, 201]
    code = instantiate(rows[0].row, Pattern.parse("a=5,b=6,n=201"), plan)
    assert ast.literal_eval(ast.parse(code).body[0].value) == [[31, 30], [5, 1]]


def test_disjoint_windows_resolve_repeated_short_input():

    prompt = "edges=[(1,2,3),(2,3,4)], targets=[1,2], N=55"
    source = Example("self", 0, prompt, Pattern.parse(prompt), "x=[(1,2,3),(2,3,4)]\ny={1,2}\nn=55")
    row = analyze(source)
    _, plan = next(propose(row, tuple(range(9)), {}))
    target = Pattern.parse("edges=[(4,3,1),(1,3,4)], targets=[2,3], N=99")
    generated = instantiate(source, target, plan)
    assert [ast.literal_eval(r.value) for r in ast.parse(generated).body] == [
        [(4, 3, 1), (1, 3, 4)],
        {2, 3},
        99,
    ]
    with pytest.raises(ValueError, match="Different prompt"):
        instantiate(source, Pattern.parse("unknown"), plan)


def test_field_shift_marks_only_differences_on_fixed_training_coordinates():
    fixed = invariants(["x=1, y=10", "x=1, y=11"])
    assert not violates("x=1, y=99", fixed)
    assert violates("x=2, y=10", fixed)
    assert violates("x=2, y=77, z=11", fixed) is None


def test_search_accepts_exact_rule_and_rejects_one_exception():
    text = "n=11"
    source = Example("self", 0, text, Pattern.parse(text), "n=11\nprint(n)")
    group = [(Pattern.parse(f"n={n}"), n) for n in range(11, 14)]
    syntax = analyze(source)
    winner = screen((syntax, (0,), {}, group, 64))
    assert winner["support"] == 3
    group[1] = (group[1][0], 12345)
    assert screen((syntax, (0,), {}, group, 64)) is None


def test_selection_prioritizes_literal_and_uses_one_program(monkeypatch):
    programs = []

    def run(code):
        programs.append(code)
        return 0

    monkeypatch.setattr(binding_library, "run", run)
    text = "n=11"
    pool = {(arm, 0): Example(arm, 0, text, Pattern.parse(text), "n=11\nprint(n)") for arm in ("self", "teacher")}
    prior = [Candidate("teacher", 0, Rule.MAX, 2)]
    extra = [{"arm": "self", "index": 0, "plan": [[0, [[1, 0, -1]]]], "strategy": "scalar_bindings", "support": 3}]
    result, value = predict("n=40", (pool, prior, extra))
    assert len(programs) == 1 and result["stage"] == "original" and value == 0
    result, value = predict("n=50", (pool, [], extra))
    assert result["stage"] == "extension" and value == 0 and "50" in programs[-1]
    result, value = predict("other=50", (pool, [], extra))
    assert result["status"] == "abstain" and value is None and len(programs) == 2


def test_extend_numeric_container_only_across_fixed_training_positions():
    prompt = "m=(4,2,8)"
    example = Example("self", 0, prompt, Pattern.parse(prompt), "m=(4,2,8)")
    plan = ((0, field(0)), (2, field(2)))
    assert expand_fixed(example, plan, {}) == plan
    assert expand_fixed(example, plan, {1: 5}) == plan
    new = expand_fixed(example, plan, {1: 2})
    assert new == ((0, field(0)), (1, field(1)), (2, field(2)))
    assert instantiate(example, example.pattern, new) == instantiate(example, example.pattern, plan)
    assert "4, 7, 8" in instantiate(example, Pattern.parse("m=(4,7,8)"), new)
    assert expand_fixed(example, plan[:1], {1: 2, 2: 8}) == plan[:1]


def test_paired_prediction_does_not_expose_heldout_answer(monkeypatch):
    seen = []

    def dummy(value, loaded):
        seen.append((value, loaded))
        return {
            "arm": "teacher",
            "index": 15,
            "stage": "extension",
            "status": "integer",
            "program_sha256": str(loaded),
            "plan": str(loaded),
        }, loaded

    monkeypatch.setattr(binding_library, "predict", dummy)
    data = (12, invariants(["m=11", "m=11"]), 13)
    result = binding_library.score({"prompt": "m=12", "task_id": "x", "family": "f", "answer": 13}, data)
    assert seen == [("m=12", 12), ("m=12", 13)]
    assert not result["correct"] and result["aligned_correct"]
    seen.clear()
    binding_library.score({"prompt": "m=11", "task_id": "x", "family": "f", "answer": 0}, data)
    assert seen == [("m=11", 12)]


def test_extension_replay_checks_literal_program_preservation(monkeypatch):
    from harmony_mirage.probes import library_report  # noqa: PLC0415

    shared = {"task_id": "t", "family": "f", "prompt_sha256": "same"}
    literal = {**shared, "arms": {"joint": {"correct": True, "status": "integer", "index": 4}}}
    new = {
        **shared,
        "correct": True,
        "status": "integer",
        "index": 4,
        "stage": "original",
        "aligned_correct": True,
        "aligned_status": "integer",
    }

    def read(name):
        if name.name.startswith("extension_"):
            return {"fit": binding_library.BINDINGS, "records": [new], "summary": binding_library.report([new])}
        return {"library_sha256": binding_library.FIT, "records": [literal]}

    monkeypatch.setattr(library_report, "read_report", read)
    from pathlib import Path  # noqa: PLC0415

    assert library(Path("."), "first", Library.ALIGNED)["t"]["arms"]["joint"]["correct"]
    new["correct"] = False
    with pytest.raises(ValueError, match="Changed first-stage"):
        library(Path("."), "first", Library.BINDINGS)


def test_stress_detects_wrong_domain_repeated_functions_or_impossible_success(tmp_path):
    path = tmp_path / "stress.json"
    row = {
        "status": "integer",
        "aligned_status": "integer",
        "function": "f",
        "correct": True,
        "aligned_correct": True,
        "shift": False,
        "stage": "extension",
    }
    group = {"records": [row], "summary": binding_library.describe([row])}
    data = {"fit": binding_library.BINDINGS, "excluded": 1246, "families": {"test": group}}
    path.write_text(json.dumps(data))
    assert stress_extension(path)["test"]["correct"] == 1
    group["records"].append(row)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Repeated"):
        stress_extension(path)
    row["status"] = "abstain"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Impossible"):
        stress_extension(path)


def test_available_tiling_functions_are_deduplicated():
    unique = tilings_available(set())
    assert 0 < len(unique) <= 243
    assert not tilings_available(unique)


def test_walk_counterexample_only_restricts_two_edge_paths():
    from harmony_mirage.independent_oracle import solve  # noqa: PLC0415
    from harmony_mirage.probes.walk_diagnostic import WALK, phantom  # noqa: PLC0415

    params = {"edges": [(0, 0, 3)], "start_node": 0, "target_nodes": [0], "forbidden_triples": [(0, 0, 0)]}
    assert solve(WALK, 1, params) == 3
    assert phantom(1, **params) == 0
    assert solve(WALK, 2, params) == phantom(2, **params) == 0
    params["forbidden_triples"] = []
    assert solve(WALK, 10**12, params) == phantom(10**12, **params)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
