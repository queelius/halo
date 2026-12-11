"""Group repeated measurements by primary source instead of inflating sample size."""

from __future__ import annotations

from dataclasses import replace

import pytest

from groundcheck import GroundCheckItem
from groundcheck.scripts.stability import bootstrap, paired_hosts


def _item(i: int) -> GroundCheckItem:
    return GroundCheckItem(str(i), "split", f"host{i}", "", "UNVERIFIABLE", "claim", {"DOC 1": "source"})


def _rows(*values: bool) -> list[dict]:
    return [{"split": "split", "problem_id": str(i), "strict_grounded_ok": b} for i, b in enumerate(values)]


def test_keep_items_and_repeats_in_host() -> None:
    items = [_item(0), _item(1), replace(_item(2), host="host1", docs={"DOC 1": "first", "DOC 2": "second"})]
    pairs = [
        (_rows(False, False, True), _rows(True, True, False)),
        (_rows(False, False, True), _rows(True, False, False)),
    ]
    report = paired_hosts(items, pairs, draws=50)
    assert report["all"]["items"] == 3
    assert report["all"]["clusters"]["groups"] == 2
    assert report["all"]["clusters"]["item_weighted"] == pytest.approx(1 / 6)
    assert report["all"]["base_unstable_items"] == 0
    assert report["all"]["final_unstable_items"] == 1
    assert report["one_excerpt"]["items"] == 2
    assert report["one_excerpt"]["clusters"]["item_weighted"] == 0.75
    with pytest.raises(ValueError):
        paired_hosts(items, [(_rows(True, True), pairs[0][1])])
    assert report == paired_hosts(items, pairs, draws=50)


def test_preserve_split_counts() -> None:
    out = bootstrap([[(2, 1)], [(3, -1)]], draws=100)
    assert out["item_weighted_95"] == [0, 0]
    with pytest.raises(ValueError):
        bootstrap([[]])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
