from itertools import product

import pytest

from witness_rl.connected import Step, connected, summarize, uses_every_result
from witness_rl.data import Item


def _exhaustive(steps):
    possible = [
        [(j, k) for j, row in enumerate(steps) for k, n in enumerate(row.operands) if j > i and n == prior.result]
        for i, prior in enumerate(steps[:-1])
    ]
    return any(len(set(assignment)) == len(assignment) for assignment in product(*possible))


def test_backward_matching_agrees_with_exhaustive_assignment():
    assert not uses_every_result([])
    actions = [Step((a, b), c) for a, b, c in product(range(2), repeat=3)]
    for size in range(1, 5):
        for steps in product(actions, repeat=size):
            assert uses_every_result(steps) == _exhaustive(steps)


def test_consumers_are_explicit_signed_occurrences_after_the_result():
    assert connected("3 + 4 = 7\n2 + 5 = 7\n7 + 7 = 14\nFinal answer: 14")
    assert connected("3 + 4 = 7\n2 + 5 = 7\n7 + 1 = 8\nFinal answer: 8") is False
    assert connected("3 + 4 = 7\n1 + 6 = 7\nFinal answer: 7") is False
    assert connected("1 - 3 = -2\n(-2 + .5) * 2 = -3\nFinal answer: -3")
    assert connected("1 - 3 = -2\n2 + 1 = 3\nFinal answer: 3") is False
    assert connected("1 + 1 = 2\n--2 + 1 = 3\nFinal answer: 3")
    assert connected("2 + 1 = 4\nFinal answer: 4") is None
    assert connected("2 + 1 = 3\nFinal answer: 4") is None
    assert connected("2 + 1 = 3\n3") is None


def test_paired_effect_uses_all_draws_including_unreadable_traces():
    def row(answer):
        return {"split": "gsm8k", "id": "one", "seed": 42, "completion": answer}

    base = {"items": [{"split": "svamp"}, row("2 + 2 = 4\nFinal answer: 4")], "seeds": [42]}
    items = [Item("one", "Two plus two?", "4", "test")]
    reports = {
        "base": base,
        "other": {"items": [row("3 + 1 = 4\n2 * 4 = 8\nFinal answer: 8")]},
        "excluded": {"items": [row("4")]},
    }
    result = summarize(reports, "gsm8k", items)
    assert result["counts"]["other"]["connected_different_number"] == 1
    assert result["counts"]["excluded"]["eligible"] == 0
    assert result["connected_exact_by_question"]["excluded"]["delta"] == -1
    for change in ({"seeds": []}, {"items": []}, {"items": [row("4"), row("4")]}):
        with pytest.raises(ValueError):
            summarize({"base": {**base, **change}}, "gsm8k", items)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
