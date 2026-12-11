"""Cross-policy contrasts use the same aligned questions and all seeds."""

import pytest

from groundcheck import GroundCheckItem
from groundcheck.scripts.matched import ARMS, SEEDS
from groundcheck.scripts.policy_stability import compare


def test_compares_policy_pairs_including_base_with_fallback():
    x = GroundCheckItem("id", "eval", "host", "page", "SUPPORTED", "claim", {"DOC 1": "example"})
    scores = {
        f"{study}_{arm}": [
            [
                {
                    "split": x.split,
                    "problem_id": x.problem_id,
                    "strict_grounded_ok": arm == "final" or study == "cascade",
                }
            ]
            for _ in SEEDS
        ]
        for arm in ARMS
        for study in ("matched", "references", "cascade")
    }
    report = compare([x], scores, jobs=1, draws=20)
    assert report["matched_base_to_matched_final"]["all"]["bootstrap"]["item_weighted_95"] == [1.0, 1.0]
    assert report["cascade_base_to_matched_final"]["all"]["bootstrap"]["item_weighted_95"] == [0.0, 0.0]
    assert report["cascade_base_to_matched_final"]["all"]["pairs"] == 3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
