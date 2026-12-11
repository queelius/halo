import hashlib
import json
from collections import Counter
from dataclasses import asdict
from itertools import product

import pytest

from witness_rl import CHECKPOINT_ID, MODEL_ID, PINNED_REVISIONS, reader_score
from witness_rl.ast_witness import verify_equations
from witness_rl.eval import TEMPLATE
from witness_rl.operations import operation_counts
from witness_rl.reader import SEEDS, Condition, cases
from witness_rl.reader_stress import CHECK, CONDITIONS, StressCondition, stress_cases
from witness_rl.rewards import exact_match


def test_corruption_conditions_are_matched_one_factor_at_a_time():
    tasks = stress_cases()
    assert len(tasks) == len({x.task.question for x in tasks}) == 128
    assert not {x.task.question for x in tasks}.intersection(x.question for x in cases())
    assert Counter((x.index // 4 % 4, x.index % 4) for x in tasks) == Counter(
        {ij: 8 for ij in product(range(4), repeat=2)}
    )
    assert len(set(CONDITIONS)) == 10
    for case in tasks:
        a, b = case.task, case.companion
        assert a.answer != b.answer and a.subtotal != b.subtotal
        assert a.question.splitlines()[-1] == b.question.splitlines()[-1]
        assert sum(x != y for x, y in zip(a.question.split(), b.question.split(), strict=True)) == 1
        for item in (a, b):
            assert operation_counts(item.writer, str(item.subtotal))
            assert operation_counts(item.reader, str(item.answer)).total() == 2
            assert item.answer > 0
        clean = Condition("prepend", True, True).prompt(a)
        assert StressCondition("clean", False).prompt(case) == clean
        for variant in CONDITIONS:
            text = variant.prompt(case)
            assert text.endswith(a.question)
            assert variant.check == (CHECK in text)
            if variant.treatment == "omitted":
                assert "scratchpad:\n<note>" not in text
                continue
            note = text.split("<note>\n")[1].split("\n</note>")[0]
            if variant.treatment == "clean":
                assert note == a.note
                continue
            assert exact_match(note, str(b.subtotal))
            assert verify_equations(note).n_slips == int(variant.treatment == "slip")
            if variant.treatment == "scalar":
                assert note.splitlines()[:-1] == list(a.writer)
            if variant.treatment == "slip":
                assert note.splitlines()[:-2] == list(a.writer[:-1])
            if variant.treatment == "coherent":
                assert note == b.note
                assert verify_equations(note).all_verified


def test_wrong_companion_answer_can_still_have_verified_arithmetic():
    item = stress_cases()[0]
    alt = item.companion
    solution = "\n".join([*alt.reader, f"Final answer: {alt.answer}"])
    metrics = reader_score.reader_metrics(item, solution)
    assert not metrics["exact_match"] and not metrics["ast_verified_exact"]
    assert metrics["companion_answer"] and metrics["companion_verified"]
    assert metrics["companion_label"] and metrics["companion_operations"]
    assert not metrics["slip"] and not metrics["operation_match"]


def test_corruption_replay_requires_every_prompt(tmp_path, monkeypatch):
    item = stress_cases()[0]
    monkeypatch.setattr(reader_score, "stress_cases", lambda: [item])
    paths = []
    for model, answer in [(MODEL_ID, item.companion.answer), (CHECKPOINT_ID, item.task.answer)]:
        rows = []
        for condition, seed in product(CONDITIONS, SEEDS):
            question = condition.prompt(item)
            rows.append(
                {
                    "index": item.index,
                    "seed": seed,
                    **asdict(condition),
                    "completion": f"Final answer: {answer}",
                    "tokens": 5,
                    "finish": "stop",
                    "prompt_sha256": hashlib.sha256(question.encode()).hexdigest(),
                }
            )
        report = {
            "model": model,
            "revision": PINNED_REVISIONS[model],
            "template_sha256": hashlib.sha256(TEMPLATE.read_bytes()).hexdigest(),
            "sampling": {},
            "engine": {},
            "rows": rows,
        }
        path = tmp_path / f"{len(paths)}.json"
        path.write_text(json.dumps(report))
        paths.append(path)
    result = reader_score.replay_reader(*paths, stress=True)
    assert len(result["cells"]) == len(CONDITIONS) * 2
    assert result["contrasts"]["base_coherent"]["companion_answer"]["delta"] == 0
    assert result["contrasts"]["witness_check_coherent"]["exact_match"]["delta"] == 0
    assert result["contrasts"]["checkpoint_coherent"]["companion_answer"]["delta"] == -1
    assert result["contrasts"]["checkpoint_clean"]["exact_match"]["delta"] == 1
    report["rows"][0]["check"] = 0
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        reader_score.replay_reader(*paths, stress=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
