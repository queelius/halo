"""A parser for the generated prose must use the active record and the complete signature."""

import json

import pytest

from groundcheck.releases import release_panel as panel
from groundcheck.releases import shortcut
from groundcheck.schema import parse_json_obj

SOURCE = panel.Source("site", ("2.1", "2.2"), 0)
FACTS = [panel.Fact("site.data", f"feature{i}", "n", str(i), str(i + 1)) for i in range(9)]


@pytest.mark.parametrize("style", range(3))
@pytest.mark.parametrize("claimed", (0, 1))
def test_roles(style: int, claimed: int):
    cases = panel.make(
        panel.Source(SOURCE.project, SOURCE.releases, style), FACTS, FACTS[0], claimed, 1 - claimed, claimed
    )
    panel.check(cases)
    direct = []
    for case in cases:
        x = case.item
        out = shortcut.decide(x.claim, x.docs)
        assert shortcut.score(x, out).strict
        assert parse_json_obj(out)["verdict"] == x.verdict
        direct.append({"id": x.problem_id, "content": json.dumps({"verdict": x.verdict, "evidence": []})})
    totals = shortcut.replay(cases, direct)
    assert sum(c["parser_strict"] for c in totals.values()) == 6
    assert sum(c["plain_asked"] for c in totals.values()) == 4
    assert sum(c["filtered_asked"] for c in totals.values()) == 4
    assert sum(c["filtered_archive"] for c in totals.values()) == 0
    assert sum(c["parser_explicit"] for c in shortcut.replay(cases).values()) == 6
    with pytest.raises(ValueError, match="Misaligned"):
        shortcut.replay(cases, list(reversed(direct)))


def test_unreadable_or_ambiguous():
    with pytest.raises(ValueError, match="claim"):
        shortcut.Query.read("Missing")
    line = SOURCE.sentence(FACTS[0], True, 1)
    with pytest.raises(ValueError, match="Ambiguous"):
        shortcut.decide(SOURCE.claim(FACTS[0], 0), {"a": line, "b": line})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
