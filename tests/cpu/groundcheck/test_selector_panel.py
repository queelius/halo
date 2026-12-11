"""No disagreement or missing rating counts as full support from both readers."""

import pytest

from groundcheck import GroundCheckItem
from groundcheck.scripts.matched import ARMS, fingerprint
from groundcheck.scripts.panel_summary import READERS
from groundcheck.scripts.selector_panel import summarize


def test_validates_votes_and_preserves_denominators():
    items = [
        GroundCheckItem(str(i), "web", "example", "page", "SUPPORTED", "Example", {"DOC 1": "Source."})
        for i in range(3)
    ]
    votes = {m: ["SUPPORTED", "SUPPORTED", None] for m in READERS}
    arms = {
        f"{arm}_{method}": {"strict": [True, arm == "final", True], "votes": votes}
        for arm in ARMS
        for method in ("direct", "references", "cascade")
    }
    saved = {"items_sha256": fingerprint(items), "arms": arms}
    report = summarize(items, saved, votes)
    assert report["all_evidence"]["items"] == 3
    assert report["full_agreement"]["items"] == 2
    assert report["all_evidence"]["passed"]["base_direct"] == 1
    assert report["all_evidence"]["passed"]["final_direct"] == 2
    assert report["all_evidence"]["policy_pairs"]["direct"]["when_both_strict"] == {"items": 2, "base": 1, "final": 1}
    with pytest.raises(ValueError, match="reader votes"):
        summarize(items, saved, {READERS[0]: ["SUPPORTED"] * 3})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
