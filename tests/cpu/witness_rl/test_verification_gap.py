"""Distinguish a real disagreement with gold from an unreadable final line."""

import pytest

from witness_rl.data import Item
from witness_rl.verification_gap import Outcome, classify, collect, compare


def test_joint_outcomes_are_disjoint_and_require_a_calculation_reaching_the_claim():
    for text, status in (
        ("2 + 2 = 4\nFinal answer: 4", Outcome.HIT),
        ("2 apples + 2 apples = 4 apples\nFinal answer: 4", Outcome.UNSUPPORTED),
        ("2 + 2 = 5\n4 apples = 4\nFinal answer: 4", Outcome.SLIP),
        ("Final answer: 4", Outcome.NO_EQUATIONS),
        ("2 + 2 = 5\nFinal answer: 5", Outcome.MISS),
        ("2 + 3 = 5\nFinal answer: 5", Outcome.DIFFERENT),
        ("2 + 3 = 5\nFinal answer: 6", Outcome.OTHER),
        ("2 + 2 = 4\nFinal answer: 4%", Outcome.PERCENT),
        ("2 + 2 = 4\nFinal answer: 5%", Outcome.OTHER),
        ("2 + 2 = 4\nFinal answer: 1/0", Outcome.OTHER),
        ("2 + 2 = 4\n5", Outcome.OTHER),
    ):
        assert classify(text, "4") == status


def test_collection_rejects_incomplete_or_inconsistent_reports():
    items = {"id": Item("id", "Two plus two?", "4", "fixture")}
    row = {"id": "id", "split": "gsm8k", "seed": 42, "completion": "2+2=4\n4", "ast_verified_exact": True}
    report = {"items": [{"split": "svamp"}, row], "seeds": [42], "placement": "prepend"}
    assert collect(report, items) == {("id", 42): Outcome.HIT}
    for change in (
        {"seeds": [42, 42]},
        {"items": [row, row]},
        {"items": []},
        {"items": [{**row, "ast_verified_exact": False}]},
        {"placement": "inline"},
    ):
        with pytest.raises(ValueError):
            collect({**report, **change}, items)


def test_seed_transitions_keep_questions_together():
    base = {(item, seed): Outcome.UNSUPPORTED for item in ("one", "two") for seed in (42, 137, 2026)}
    arm = {key: Outcome.DIFFERENT if key[0] == "one" else Outcome.HIT for key in base}
    result = compare(base, arm)
    effect = result["different_number_by_question"]
    assert effect["items"] == 2 and effect["p"] == 1
    assert effect["increased"] == 1 and effect["decreased"] == 0
    assert effect["delta"] == 0.5
    assert [row["count"] for row in result["matched_seeds"]] == [3, 3]
    with pytest.raises(ValueError, match="Unmatched"):
        compare(base, {})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
