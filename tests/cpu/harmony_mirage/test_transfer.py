"""Verify the held-out family breakdown without any model calls."""

import pytest

from harmony_mirage.probes.transfer import group, report


def test_confirmation_breakdown() -> None:
    result = report()
    plan = result["single/plan"]
    for name, n, x, y in (
        ("all", 280, 122, 138),
        ("same_two", 80, 41, 52),
        ("other_five", 200, 81, 86),
        ("high_order_recurrence", 40, 6, 16),
        ("non_linear_count", 40, 35, 36),
    ):
        exact = plan[name]["exact"]
        assert (exact["tasks"], exact["baseline_correct"], exact["trained_correct"]) == (n, x, y)
        assert sum(r[-1] for r in plan[name]["states"]) == n
    assert plan["same_two"]["generated"] == [83213, 94861]
    same = plan["same_two"]["exact"]
    assert (same["more_correct"], same["less_correct"]) == (15, 4)
    assert result["single/standard"]["same_two"]["exact"]["trained_correct"] == 48
    assert result["single/direct"]["same_two"]["exact"]["trained_correct"] == 45


def _task(family: str, status: str = "integer") -> dict:
    return {
        "family": family,
        "signature": family,
        "seed": 2,
        "prompts": {},
        "policies": {"single/plan": {"correct": True, "calls": [{"status": status, "prompt": 3, "generated": 7}]}},
    }


def test_fail_closed() -> None:
    rows = {"a": _task("A"), "b": _task("B")}
    for other, reason in (
        ({}, "Unmatched"),
        (dict(rows, b=_task("C")), "Changed"),
        (dict(rows, a=_task("A", "error")), "Invalid"),
    ):
        with pytest.raises(ValueError, match=reason):
            group(rows, other, {"A"}, "single/plan")
    with pytest.raises(ValueError, match="Missing"):
        group(rows, rows, {"C"}, "single/plan")
    repeated = dict(rows, c=_task("B"))
    with pytest.raises(ValueError, match="duplicate"):
        group(repeated, repeated, {"A"}, "single/plan")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
