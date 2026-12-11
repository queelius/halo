"""Check the fallback's budget and grade invariants on the blinded replay table."""

import pytest

from groundcheck import GroundCheckItem
from groundcheck.scripts.live_check import summarize
from groundcheck.scripts.matched import FIELDS, fingerprint


def test_repair_cannot_change_scores_without_a_call():
    items = [GroundCheckItem("i", "a", "h", "u", "SUPPORTED", "claim", {"DOC 1": "source"})]
    direct = {k: [False] for k in FIELDS}
    direct.update(prompt_tokens=[12], completion_tokens=[19], cited_chars=[10], verdict_ok=[True])
    repair = {
        **direct,
        "requested": [True],
        "replaced": [True],
        "strict_grounded_ok": [True],
        "completion_tokens": [28],
    }
    saved = {"items_sha256": fingerprint(items), "direct": direct, "repair": repair}
    assert summarize(items, saved)["strict_pairs"]["wins"] == 1
    votes = {"direct": [None], "repair": [None]}
    report = summarize(items, {**saved, "votes": votes})["readers"]
    assert report["direct"]["unrated"] == 0
    assert report["repair"] == {"items": 1, "confirmed": 0, "unrated": 1, "upper": 1}
    with pytest.raises(ValueError, match="untouched"):
        summarize(items, {**saved, "repair": {**repair, "replaced": [False]}})
    with pytest.raises(ValueError, match="fallback"):
        summarize(items, {**saved, "repair": {**repair, "requested": [False]}})
    with pytest.raises(ValueError, match="token budget"):
        summarize(items, {**saved, "repair": {**repair, "completion_tokens": [18]}})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
