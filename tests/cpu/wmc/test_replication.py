"""Independent invariants on the paired evidence, including the denominator of a retry."""

import json
from pathlib import Path

import pytest

from wmc.replication import compare, exact_p, report, summarize


def test_repeats_share_their_sign() -> None:
    rows = [{"sha": name, "arms": {"a": {"solved": False}, "b": {"solved": True}}} for name in ("x", "x", "y")]
    result = compare(rows, "a", "b", "solved")
    assert result["gains"] == 3
    assert result["documents"] == 2
    assert result["p"] == 0.5
    assert exact_p([0, 0]) == 1
    assert exact_p([1, -1]) == 1


def test_incomplete_pair_is_an_error() -> None:
    with pytest.raises(ValueError, match="missing"):
        summarize([{"seed": 42, "sha": "x", "arms": {}}], {"a", "b"})
    with pytest.raises(ValueError, match="binary"):
        compare([{"sha": "y", "arms": {"a": {"k": 1}, "b": {"k": False}}}], "a", "b", "k")


def test_released_replication() -> None:
    file = Path(__file__).resolve().parents[3] / "wmc" / "artifacts" / "paired_trials.json"
    data = json.loads(file.read_text())
    scores = report(data)
    mixed = scores["official"]["mixed_fresh"]
    assert (mixed["n"], mixed["comparisons"]["clean"]["documents"]) == (192, 64)
    assert (mixed["totals"]["base"]["clean"], mixed["totals"]["round2"]["clean"]) == (0, 90)
    follow = scores["confirmation"]
    assert (follow["n"], follow["gold_verified"]) == (480, 360)
    for c in follow["totals"].values():
        assert c["retry"] == c["retry_exact"] + c["retry_wrong"]
        assert c["repeat"] == c["copy_exact"] + c["copy_wrong"]
    proxy = follow["totals"]["proxy"]
    assert proxy["copy_wrong"] == 107 and proxy["copy_exact"] == 93
    before = follow["comparisons"]["proxy_to_round1"]
    assert (before["clean"]["gains"], before["clean"]["losses"]) == (71, 10)
    assert before["wrong_first_both_retry"]["exact"]["gains"] == 20
    assert before["exact_first_both_retry"]["exact"]["losses"] == 26


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
