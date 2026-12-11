"""Focused checks for the distinct, development-trained program library."""

import ast
import itertools

import pytest

from harmony_mirage.probes.bank_choice import acquire, outcomes, random_order, success
from harmony_mirage.probes.compiled import Library, replay
from harmony_mirage.probes.embedded import MARKER, normalize, program
from harmony_mirage.probes.extraction import MODELS, fits, panel
from harmony_mirage.probes.rediscover import certify, compare_bank
from harmony_mirage.probes.structured_inputs import Parser
from harmony_mirage.sandbox import extract_python, score


def test_learn_nested_lists_without_question_labels():
    def text(row):
        return "terms = " + " + ".join(f"{v}*{letter}(n-{d})" for letter, d, v in row)

    cases = [
        [["A", 1, 3], ["B", 2, 5]],
        [["B", 3, 6], ["B", 1, 8], ["A", 1, 1]],
        [["A", 1, 1], ["B", 1, 2], ["B", 2, 2], ["B", 3, 3]],
    ]
    examples = [(f"n={n}\n" + text(r), "s", {"n": n, "rules": r, "flag": False}) for n, r in enumerate(cases, 10)]
    parser = Parser.fit(examples)
    new = [["C", 2, 99], ["B", 1, 6]]
    assert parser.parse("n=91\n" + text(new)) == ("s", {"n": 91, "rules": new, "flag": False})
    assert parser.parse("n=91\nother") is None
    assert Parser.fit(examples[:2]).parse(examples[0][0]) is None


def test_contiguous_fields_share_values_with_unrelated_numbers():
    examples = [(f"n={x} values [{x}, {x + 1}]", "s", {"v": [x, x + 1]}) for x in range(10, 13)]
    parser = Parser.fit(examples)
    assert parser.parse("n=55 values [6,7]") == ("s", {"v": [6, 7]})
    assert not parser.parse("other=55 values [6,7]")
    assert not Parser.fit(examples + [(s, "other", v) for s, _, v in examples]).parse(examples[0][0])


@pytest.mark.parametrize("reader", ["json.load(sys.stdin)", "json.loads(sys.stdin.read())"])
def test_concrete_value_replacement_keeps_output_inside_the_checker(reader):
    src = f"import json, sys\n\ndef f():\n    'private string'\n    return {reader}['n']\nprint(f()+2)\n"
    generic = normalize(src)
    assert "private string" not in generic and "json" not in generic and "stdin" not in generic
    code = program(generic, {"n": 13, "other": "'\nprint(999)\n'"})
    assert MARKER not in code
    assert score(code, 15).exact
    assert not score(code, 999).exact
    assert len(ast.parse(extract_python(code)).body) == 3


def test_compiler_rejects_ambiguous_or_unsupported_reads():
    raw = "json.load(sys.stdin)"
    for code in ("print(3)", f"a={raw}\nb={raw}", f"a={raw}\nb=input()", f"a={raw}\nx=sys.stdin", f"x={MARKER}"):
        with pytest.raises(ValueError):
            normalize(code)
    with pytest.raises(ValueError):
        program("print(0)", {"n": 1})


def test_text_response_is_independent_of_labels_and_abstentions_count():
    parser = Parser.fit([(f"N={i}", "k", {"n": i}) for i in (23, 24, 25)])
    library = Library(parser, {"k": {"template": normalize("print(json.load(sys.stdin)['n'])")}})
    tasks = [
        {"prompt": prompt, "task_id": str(k), "answer": answer, "family": "test"}
        for k, (prompt, answer) in enumerate([("N=4", 4), ("N=4", 5), ("x", 0)])
    ]
    result = replay(library, tasks, 1)
    assert result["status"] == {"abstain": 1, "pass": 1, "wrong_answer": 1}
    records = result["records"]
    assert records[0]["program_sha256"] == records[1]["program_sha256"]
    assert records[2]["program_sha256"] is None


def attempts():
    training = {str(k): "group" for k in range(4)}
    rows = []
    for (arm, draw), uid in itertools.product(itertools.product(MODELS, (0, 1)), training):
        solved = uid == "0" and draw
        rows.append(
            {
                "id": uid,
                "arm": arm,
                "draw": draw,
                "group": "group",
                "seed": draw,
                "prompt_sha256": "p",
                "prompt": 15,
                "completion": 20,
                "program": arm if solved else None,
                "passed": 4 if solved else 0,
                "checked": 4 if solved else 0,
                "support": 4,
                "status": "pass" if solved else "missing_code",
            }
        )
    return training, rows


def test_extraction_retries_count_all_samples_and_use_hash_order():
    train, records = attempts()
    result = fits(records, train)
    assert result["half-0"]["models"] == {"base": 2, "harmony": 2}
    assert result["base-0"]["groups"] == 0
    assert result["base-both"]["groups"] == 1
    assert result["union-1-1"]["selected"] == {"group": "base"}
    assert result["base-both"]["completion_tokens"] == 160
    assert result["union-1-1"]["completion_tokens"] == 160
    tasks = [{"task_id": "x", "family": "t", "group": "group", "answers": {"base": "pass", "harmony": "wrong_answer"}}]
    output = panel(result, tasks)
    assert output["union-1-1"]["status"] == {"pass": 1}
    assert output["harmony-both"]["status"] == {"wrong_answer": 1}
    assert output["union-0-0"]["status"] == {"abstain": 1}
    tasks[0]["answers"].pop("harmony")
    with pytest.raises(ValueError, match="Mismatch"):
        panel(result, tasks)


def test_extraction_refuses_changed_protocol_or_partial_checks():
    train, records = attempts()
    with pytest.raises(ValueError, match="Missing"):
        fits(records[:-1], train)
    for field, value in [
        ("seed", 0),
        ("prompt", 16),
        ("prompt_sha256", "other"),
        ("checked", 1),
        ("completion", 9000),
    ]:
        changed = [{**r, field: value} if r["passed"] and r["arm"] == "base" else r for r in records]
        with pytest.raises(ValueError):
            fits(changed, train)


def test_stored_parser_round_trip_and_changed_file(tmp_path):
    from harmony_mirage.probes.frozen_solver import archive, load, restore  # noqa: PLC0415

    prompts = []
    for x in range(3, 8):
        items = [[i + 1, i * x] for i in range(1, x)]
        line = " + ".join(f"{u}*{v}" for u, v in items)
        prompts.append((f"a={x}\nx={line}", "group", {"n": x, "pairs": items, "fixed": True}))
    parser = Parser.fit(prompts)
    encoded = archive(parser)
    assert parser.rules and parser.rules[0].repeated
    assert restore(encoded) == parser
    assert restore(encoded).parse(prompts[0][0]) == prompts[0][1:]
    (tmp_path / "programs.json").write_text("{}")
    with pytest.raises(ValueError, match="Unexpected solver"):
        load(tmp_path)


def test_program_luck_exact_distribution_when_one_program_serves_many_questions():
    programs = {
        "a": {"eligible": ["1", "2"], "candidate_sha256": "1"},
        "b": {"eligible": ["3", "4", "5"], "candidate_sha256": "3"},
    }
    records = [
        {"task_id": "q", "group": "a", "answers": {"1": "pass", "2": "wrong_answer"}},
        {"task_id": "r", "group": "a", "answers": {"1": "pass", "2": "pass"}},
        {"task_id": "s", "group": "b", "answers": {"3": "pass", "4": "wrong_answer", "5": "wrong_answer"}},
    ]
    result = outcomes(programs, records)
    assert result["distribution"] == {1: 2, 2: 3, 3: 1}
    assert result["banks"] == 6
    assert result["selected_correct"] == 3
    assert result["perfect_programs"] == 2
    assert result["perfect_fraction"] == 1 / 6
    assert result["expected_correct"] == 11 / 6
    with pytest.raises(ValueError, match="Duplicate"):
        outcomes(programs, records + [records[0]])
    records[0]["answers"].pop("1")
    with pytest.raises(ValueError, match="missing program"):
        outcomes(programs, records)


def test_acquisition_uses_one_fully_qualified_first_draw_per_group():
    training, rows = attempts()
    assert not acquire(rows, training)["base"]["groups"]
    for row in rows:
        if row["arm"] == "harmony" and not row["draw"]:
            row.update(passed=4, checked=4, status="pass", program="h")
    plans = acquire(rows, training)
    expected = random_order(rows)
    assert expected["draws"] == 1 + 4 / 5
    assert expected["completion_tokens"] == 36
    assert expected["verified_inputs"] == 4
    assert plans["base"]["draws"] == 4
    assert plans["harmony_first"]["draws"] == 1
    assert plans["base_first"]["draws"] == 2
    assert plans["base_first"]["verified_inputs"] == 4
    assert plans["alternating_0"]["completion_tokens"] == 40
    assert plans["alternating_1"]["completion_tokens"] == 20
    answers = success(plans, [{"group": "group", "answers": {"h": "pass"}}])
    assert answers["base"]["abstain"] == 1
    assert answers["base_first"]["pass"] == 1
    with pytest.raises(ValueError, match="Missing"):
        acquire(rows[1:], training)


def test_standalone_rediscovery_uses_siblings_and_the_original_checker():
    data = {"a": ({"n": 4}, 5), "b": ({"n": 8}, 9)}
    assert certify("a", None, data) == ("missing_code", 0, None)
    assert certify("a", "print(5)", data) == ("unsupported", 0, None)
    raw = "v=json.load(sys.stdin)['n']\n"
    assert certify("a", raw + "print(v)", data) == ("own_failure", 1, None)
    assert certify("a", raw + "print(5)", data) == ("transfer_failure", 2, None)
    status, tested, template = certify("a", raw + "print(v + 1)", data)
    assert status == "pass" and tested == 2 and len(template) == 64
    fields = {"task_id": "a", "source": "model", "template_sha256": template}
    reference = {"k": {**fields, "candidate_sha256": "1", "eligible": ["1", "2"]}}
    rows = [{**fields, "group": "k", "status": status, "program": code} for code in ("2", "1")]
    assert compare_bank(reference, rows)["k"]["same_selected"]
    assert compare_bank(reference, rows)["k"]["same_eligible_set"]
    assert not compare_bank(reference, rows[:1])["k"]["same_selected"]
    assert not compare_bank(reference, [])["k"]["same_eligible_set"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
