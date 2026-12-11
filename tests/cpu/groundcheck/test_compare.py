"""Checks for paired field attribution and host dependence."""

from __future__ import annotations

import json
from itertools import product

import pytest

from groundcheck import GroundCheckItem
from groundcheck.compare import cluster_differences, compare_predictions, nearest_substring, repair_quote


def _distance(a: str, b: str) -> int:
    cells = list(range(len(b) + 1))
    for i, x in enumerate(a):
        last, cells = cells, [i + 1]
        for j, y in enumerate(b):
            cells.append(min(cells[-1] + 1, last[j + 1] + 1, last[j] + (x != y)))
    return cells[-1]


def test_nearest_span_matches_brute_force() -> None:
    docs = ["".join(row) for row in product("ab", repeat=5)]
    for query in ("a", "b", "ab", "aaaa", "bcba", "aaaabbbb"):
        for doc in docs:
            result, distance = nearest_substring(query, doc)
            assert distance == _distance(query, result)
            assert result in doc
            assert _distance(query, result) == min(
                _distance(query, doc[left:right]) for left in range(6) for right in range(left, 6)
            )


def test_alignment_rejects_changes_to_numbers_and_large_edits() -> None:
    src = "The current value is set to 12340. This is the default."
    punctuation = "The current value is set to 12340!"
    assert repair_quote(punctuation, src) in src
    for quote in ("The current value is set to 12342.", "Another thing entirely about 12340"):
        assert repair_quote(quote, src) == quote
    assert repair_quote(src, src) == src


def test_cluster_sign_flips_and_host_sensitivity() -> None:
    observed = cluster_differences({"large": (10, 6), "small": (1, -1)})
    assert observed["positive"] == observed["negative"] == 1
    assert observed["item_weighted"] == pytest.approx(5 / 11)
    assert observed["host_weighted"] == pytest.approx(-0.2)
    assert observed["leave_one_out"] == [-1.0, 0.6]
    assert observed["sign_flip_p"] == 1.0
    assert cluster_differences({"a": (1, 1), "b": (1, 1), "c": (1, 1)})["sign_flip_p"] == 0.25


def test_pairs_use_split_and_id_and_reject_lost_predictions() -> None:
    quote = "Twelve charging slots are available."
    item = GroundCheckItem(
        "same",
        "test",
        "p.example",
        "",
        "SUPPORTED",
        "Are there twelve slots?",
        {"DOC 1": quote},
        gold_anchors=["Twelve"],
    )
    other = GroundCheckItem("same", "fresh", "q.example", "", "UNVERIFIABLE", "Is it blue?", {"DOC 1": quote})

    def prediction(it, text):
        return {
            "split": it.split,
            "problem_id": it.problem_id,
            "finish_reason": "stop",
            "content": json.dumps(
                {
                    "verdict": it.verdict,
                    "evidence": [{"doc_id": "DOC 1", "quote": text}] if text else [],
                    "answer": "Evidence checked.",
                    "conflict_detail": "",
                }
            ),
        }

    base = [prediction(item, quote[:-1] + "?"), prediction(other, "")]
    final = [prediction(other, ""), prediction(item, quote)]
    report = compare_predictions([item, other], base, final)
    assert report["left"]["strict"] == 1 and report["right"]["strict"] == 2
    assert report["left"]["absent_text"] == 1 and report["right"]["absent_text"] == 0
    assert report["left"]["aligned_strict"] == 2
    assert report["strict"]["wins"] == 1 and report["strict"]["losses"] == 0
    for invalid in (base[:1], base + base[:1], [*base[:1], dict(base[1], finish_reason="error")]):
        with pytest.raises(ValueError):
            compare_predictions([item, other], invalid, final)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
