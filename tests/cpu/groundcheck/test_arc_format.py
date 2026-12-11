"""Enforce a narrow bare-letter sensitivity analysis."""

from __future__ import annotations

import pytest

from groundcheck.scripts.arc_format import Answer, extract, strip_answers, summarize


def test_bare_letter_rule() -> None:
    assert extract(" C \n") == Answer("C", False)
    assert extract(r"Conclusion: \boxed{C}.") == Answer("C", True)
    for bad in ("choice A", "A)", "C.", "", r"\boxed{C}\boxed{D}", r"\boxed{AB}", "E"):
        with pytest.raises(ValueError):
            extract(bad)


def test_separate_answer_and_format() -> None:
    benchmark = [
        {"category": "arc_challenge", "gold": {"letter": letter}, "problem_id": n}
        for n, letter in enumerate(["A", "B", "C"])
    ]
    preds = [
        {"category": "arc_challenge", "problem_id": n, "content": text}
        for n, text in enumerate([r"\boxed{A}", "B", "D"])
    ]
    answers = strip_answers(benchmark, preds[::-1])
    assert summarize(benchmark, answers) == {
        "n": 3,
        "boxed": 1,
        "boxed_correct": 1,
        "bare_correct": 1,
        "answer_correct": 2,
    }
    with pytest.raises(ValueError):
        strip_answers(benchmark, [*preds, preds[0]])
    with pytest.raises(ValueError):
        summarize(benchmark, answers[:-1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
