"""The caller can route on observed evidence, never on a label or host."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from groundcheck import GroundCheckItem
from groundcheck.references import passages
from groundcheck.routing import cosine, local_choice, route, use_local
from groundcheck.scripts import reader_audit
from groundcheck.scripts.paired import Trial, compare, sign_p

CLAIM = "How long is a lease?"
DOCS = {"DOC 1": "By default, clients use the reverse proxy.", "DOC 2": "A lease is valid for three days."}
RAW = json.dumps({"verdict": "SUPPORTED", "evidence": [], "answer": "unchanged"})
DIRECT = {"verdict_ok": True, "strict_grounded_ok": False, "completion_tokens": 23}
SELECTOR = {**DIRECT, "strict_grounded_ok": True, "requested": True, "completion_tokens": 51}


def forbidden(*_args):
    raise AssertionError("This action should have been skipped")


def test_lazy_route():
    assert route("invalid", CLAIM, DOCS, forbidden, forbidden) == "invalid"
    assert cosine("!!", "a") == 0
    assert cosine("ABC abc", "abc") == 1
    assert local_choice([], CLAIM) is None
    assert local_choice(passages(DOCS), "") == passages(DOCS)[0]
    calls = []

    def vote(text, claim, verdict):
        calls.append((text, claim, verdict))
        return 0.9, 0.5

    first = route(RAW, CLAIM, DOCS, vote, forbidden)
    assert calls == [(DOCS["DOC 2"], CLAIM, "SUPPORTED")]
    assert json.loads(first) == {**json.loads(RAW), "evidence": [{"doc_id": "DOC 2", "quote": DOCS["DOC 2"]}]}
    assert route(first, CLAIM, DOCS, forbidden, forbidden) == first
    assert route(RAW, CLAIM, DOCS, lambda *_: (0.49, 1), lambda: first) == first
    assert route(RAW, CLAIM, DOCS, lambda *_: (0.49, 1), lambda: first.replace("SUPPORTED", "CONTRADICTED")) == RAW
    assert route(RAW, CLAIM, {}, forbidden, lambda: "{}") == RAW


@pytest.mark.parametrize("scores", [(0, 0, 0), (1,), (-0.1, 0.5), (True, 1.0), (float("nan"), 0.1), (1, "oops")])
def test_bad_scores(scores):
    with pytest.raises(ValueError):
        use_local(scores)


def test_policy_counts():
    results = reader_audit.decode(DIRECT, SELECTOR, [-1, 2, 3, 1, 1.0, 0.5], True)
    local = results["routed"]
    assert local.useful and local.both and local.comparisons == 2 and not local.extra and local.tokens == 23
    fallback = results["0.70"]
    assert fallback.strict and not fallback.useful and fallback.extra and fallback.tokens == 51
    same = reader_audit.decode(DIRECT, {**DIRECT, "requested": False}, [-1, -1, -1, 0], True)
    assert len(set(same.values())) == 1
    bad = [(-1, 3, 3, 1), (-1, 3, 4, 1, 0.5, 0.5), (True, 3, 3, 1, 0.5, 0.5), (-1, 3, 3, 2, 0.5, 0.5)]
    for row in bad:
        with pytest.raises(ValueError):
            reader_audit.decode(DIRECT, SELECTOR, list(row), True)
    with pytest.raises(ValueError):
        reader_audit.decode(DIRECT, SELECTOR, [3, -1, -1, 0, 0.5, 0.5], False)
    with pytest.raises(ValueError):
        reader_audit.decode(DIRECT, {**SELECTOR, "verdict_ok": False}, [-1, 3, 3, 1, 0.5, 0.5], True)
    with pytest.raises(ValueError):
        reader_audit.decode(DIRECT, {**DIRECT, "requested": False}, [-1, 3, -1, 0], True)


def test_reader_resampling(tmp_path: Path):
    item = GroundCheckItem("x", "web", "site", "", "SUPPORTED", CLAIM, DOCS)
    with pytest.raises(ValueError, match="panel"):
        reader_audit.load([item])
    (tmp_path / "reader_checks.json").write_text("{}")
    with pytest.raises(ValueError, match="archive"):
        reader_audit.load([item], tmp_path)
    cases = []
    for seed in reader_audit.SEEDS:
        scores = {}
        for arm, code in zip(reader_audit.ARMS, (2, 3), strict=True):
            methods = reader_audit.decode(DIRECT, SELECTOR, [-1, code, 3, 1, 0.0, 1.0], True)
            scores.update({(arm, k): v for k, v in methods.items()})
        cases.append(reader_audit.Case(item, seed, True, scores))
    data = reader_audit.report(cases, draws=10)
    pair = data["paired_decisive"]["selector"]["both"]
    assert (pair["gains"], pair["losses"], pair["units"]) == (3, 0, 1)
    assert pair["p_exact"] == 1
    assert data["all"]["routed"]["base"]["encoder_pairs"] == 6
    assert data["by_seed"]["42"]["routed"]["final"]["useful"] == 1
    assert sign_p([1, 1, 1]) == 0.25
    t = Trial("site", True, False, "a")
    with pytest.raises(TypeError):
        compare([replace(t, treatment=0)])
    with pytest.raises(ValueError):
        compare([t, replace(t, stratum="b")])
    with pytest.raises(ValueError):
        compare([])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
