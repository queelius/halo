import ast
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from harmony_mirage import program_library
from harmony_mirage.probes.library_stress import GAMES, draw, fresh, games_available
from harmony_mirage.program_library import (
    Candidate,
    Example,
    Pattern,
    Rule,
    evaluate,
    qualify,
    retrieve,
    score,
    substitute,
)


def toy(arm="self", i=0):
    user = "M=[(1,2), (2,3)] and N=101"
    return Example(arm, i, user, Pattern.parse(user), "M=[(1,2),(2,3)]\nN=101\nB=2\nprint(N)")


def test_transfer_matches_contiguous_integer_fields_without_global_replacement():
    row = toy()
    target = Pattern.parse("M=[(4,9),(7,8)] and N=506")
    for method in Rule:
        program = ast.parse(substitute(row, target, method))
        numbers = [ast.literal_eval(r.value) for r in program.body[:3]]
        assert numbers[0] == ([(1, 2), (2, 3)] if method == Rule.MAX else [(4, 9), (7, 8)])
        assert numbers[1:] == [506, 2]
    with pytest.raises(ValueError, match="Different prompt"):
        substitute(row, Pattern.parse("plain words"), Rule.SCALAR)


def test_transfer_requires_all_other_training_questions():
    item = toy()
    sample = {item.text: 101, "M=[(2,3),(4,5)] and N=102": 102}
    assert qualify(item, sample) == []
    sample["M=[(7,3),(4,5)] and N=103"] = 103
    fit = qualify(item, sample)
    assert len(fit) == 3 and all(c.support == 2 for c in fit)
    sample["M=[(7,3),(4,5)] and N=103"] = 104
    assert qualify(item, sample) == []
    with pytest.raises(ValueError, match="verification"):
        qualify(item, {})


def test_query_uses_no_answer_and_breaks_ties_by_library_then_index():
    rows = [toy("teacher"), toy("self", 1), toy("self", 0)]
    examples = {(row.arm, row.index): row for row in rows}
    candidates = [Candidate(e.arm, e.index, Rule.MAX, 6) for e in rows]
    target = {"task_id": "one", "family": "toy", "prompt": "M=[(8,9),(3,6)] and N=107", "answer": 107}
    chosen, _ = retrieve(examples, candidates, target["prompt"])
    assert chosen.arm == "self" and chosen.index == 0
    assert retrieve(examples, candidates, "no match") is None
    good = evaluate(examples, candidates, target)["arms"]["joint"]
    bad = evaluate(examples, candidates, dict(target, answer=999))["arms"]["joint"]
    assert good["correct"] and not bad["correct"]
    assert good["program_sha256"] == bad["program_sha256"]


def test_cached_evaluation_rejects_wrong_coverage_or_fit(tmp_path, monkeypatch):
    fit = tmp_path / "fit.json"
    questions = tmp_path / "tasks.jsonl"
    item = {"task_id": 1, "family": "test", "prompt": "Unrelated.", "answer": 0}
    questions.write_text(json.dumps(item) + "\n")
    fit.write_text(json.dumps({"release": program_library.release.REVISION, "qualified": []}))
    with pytest.raises(ValueError, match="original"):
        score({}, fit, questions, None, 1)
    questions.write_text("".join(json.dumps(dict(item, task_id=i)) + "\n" for i in range(330)))
    monkeypatch.setattr(program_library, "run", lambda _: pytest.fail("unexpected program"))
    report = score({}, fit, questions, None, 1)
    assert report["summary"]["joint"]["status"] == {"abstain": 330}
    fit.write_text(json.dumps({"release": "new", "qualified": []}))
    with pytest.raises(ValueError, match="Incompatible"):
        score({}, fit, questions, None, 1)


def test_library_stress_excludes_existing_functions():
    first = draw((GAMES, 0))[2]
    rest = games_available({first})
    assert first not in rest
    with ThreadPoolExecutor(max_workers=1) as pool:
        chosen = list(fresh(pool, GAMES, 3, {first}))
    assert len({r[2] for r in chosen}) == 3 and all(r[2] in rest for r in chosen)


def test_library_fallback_charges_failed_programs_and_all_seeds():
    from harmony_mirage.paired import TaskPair  # noqa: PLC0415
    from harmony_mirage.probes.library_report import Cost, compare_against_fallback  # noqa: PLC0415

    rows = [TaskPair("split", "f", "a", 3, 0, 1), TaskPair("split", "f", "b", 3, 2, 3)]
    costs = {"a": Cost(100, 5), "b": Cost(240, 9)}
    programs = {
        "a": {"family": "f", "arms": {"joint": {"status": "integer", "correct": True}}},
        "b": {"family": "f", "arms": {"joint": {"status": "timeout", "correct": False}}},
    }
    x = compare_against_fallback(rows, costs, costs, programs)
    assert x["hybrid"]["trained_correct"] == 6
    assert x["hybrid"]["baseline_correct"] == 5
    assert x["residual"]["tasks"] == 1
    assert x["usage"]["trained"] == {"model_calls": 3, "model_generated": 240, "model_prompts": 9}
    programs["b"]["arms"]["joint"]["correct"] = True
    with pytest.raises(ValueError, match="Invalid"):
        compare_against_fallback(rows, costs, costs, programs)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
