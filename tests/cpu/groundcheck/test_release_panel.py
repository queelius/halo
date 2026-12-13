"""Offline end-to-end test with deterministic predictions and genuine prompt assembly."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("groundcheck", reason="Set PYTHONPATH to the GroundCheck competition checkout")
from groundcheck.references import passages, render
from groundcheck.releases import release_panel as panel
from groundcheck.releases import release_run, source_recheck
from groundcheck.releases import release_stats as stats
from groundcheck.releases.readers import stamp


def synthetic() -> list[panel.Case]:
    src = []
    for task in range(2):
        name = f"project{task}"
        data = {"project": name, "releases": [{"release": ver} for ver in ("1.0", "2.0")]}
        data["facts"] = [
            {
                "file": f"{name}/math.py",
                "qualname": f"method_{i}",
                "argument": "width",
                "a": {"value": str(i)},
                "b": {"value": str(i + 1 if i < 3 else i)},
            }
            for i in range(14)
        ]
        src.append(data)
    return panel.build(src)


def reply(x, *, broken=False, partial=False):
    doc = x.gold_doc_id
    text = x.gold_quote
    if partial:
        text = text.split(" ", 4)[-1]
    p = next(
        (opt for opt in passages(x.docs) if opt.doc_id == doc and x.gold_quote in opt.quote),
        None,
    )
    if broken:
        text = "A made-up source quote that never appeared."
    fields = {"verdict": x.verdict, "answer": "done", "conflict_detail": x.doc_value}
    raw = json.dumps(dict(**fields, evidence=[p.ref] if p else []))
    return (
        {
            "content": json.dumps(dict(**fields, evidence=[{"doc_id": doc, "quote": text}] if p else [])),
            "completion_tokens": 20,
        },
        {"raw_content": raw, "content": render(raw, passages(x.docs)), "completion_tokens": 32},
    )


def samples(x, confidence):
    return {
        reader: {stamp(opt.quote, x.claim): {x.verdict: confidence} for opt in passages(x.docs)}
        for reader in ("A", "B")
    }


def test_pair_structure():
    data = synthetic()
    assert len(data) == 36
    for row in data:
        assert set(panel.blank(row)) == {"id", "docs", "claim"}
        assert row.overview()["id"] == row.item.problem_id
        assert len(row.item.docs) == 2
        for text in row.item.docs.values():
            for line in text.splitlines():
                package, v, _, arg, val = source_recheck.parse(line)
                assert package == row.source.project and v in row.source.releases and arg == "width" and val.isdigit()
    with pytest.raises(ValueError, match="Duplicate"):
        panel.check(data + [data[0]])
    with pytest.raises(ValueError, match="one claim"):
        panel.check(data[:-1])
    row = next(c for c in data if c.item.gold_quote)
    with pytest.raises(ValueError, match="evidence key"):
        panel.check([replace(row, item=replace(row.item, gold_quote="wrong"))])
    assert not panel.Fact("lib", "call", "x", "1", "1.0").changed
    assert panel.Fact("lib", "call", "x", "1", "True").changed


def test_selector_call_accounting():
    q = next(c.item for c in synthetic() if c.item.verdict == "CONTRADICTED")
    d, s = reply(q, broken=True)
    r = stats.policy(q.claim, q.docs, d, s, samples(q, 0.49))
    assert r["selector"] == replace(r["routed"], compared=0)
    assert r["routed"].tokens == 52 and r["routed"].calls == 2 and r["routed"].compared == 2
    assert stats.grade(q, r["selector"]).sufficient
    assert not stats.grade(q, r["direct"]).sufficient
    local = stats.policy(q.claim, q.docs, d, s, samples(q, 0.5))
    assert local["local"] == replace(local["routed"], compared=0)
    d, s = reply(q, partial=True)
    subset = stats.policy(q.claim, q.docs, d, s, {})
    assert not stats.grade(q, subset["direct"]).sufficient
    assert stats.grade(q, subset["direct"]).verdict
    assert not subset["selector"].extra
    with pytest.raises(ValueError, match="ID resolution"):
        stats.policy(q.claim, q.docs, d, dict(s, content="invented"), {})


def test_full_replay():
    result = []
    for c in synthetic():
        x = c.item
        sides = {}
        for name in stats.MODELS:
            d, s = reply(x, broken=name == "base")
            policies = stats.policy(x.claim, x.docs, d, s, samples(x, 0.1))
            sides[name] = {m: stats.grade(x, r) for m, r in policies.items()}
        result.append(
            stats.Scored(
                x.host,
                c.target.module,
                c.family,
                c.source.style,
                c.archive,
                x.verdict,
                sides,
            )
        )
    report = stats.report(result, draws=10)
    primary = report["primary"]["sufficient"]["by_project"]
    assert primary["control"] == primary["treatment"] == 12 and primary["units"] == 2
    assert report["summaries"]["competing"]["overall"]["base"]["direct"]["triples"]["sufficient"] == 0
    assert report["secondary"]["direct_sufficient"]["by_project"]["gains"] == 12
    with pytest.raises(ValueError, match="Incomplete triple"):
        stats.totals(result[:1], "trained", "selector")


def test_render(monkeypatch, tmp_path: Path):
    c = synthetic()[0]
    q = panel.blank(c)
    path = tmp_path / "tmp.json"
    path.write_text(json.dumps(q))
    with pytest.raises(ValueError):
        release_run.load_inputs(path)

    def query(*args, **kwargs):
        assert kwargs["seed"] == 42
        return {"finish_reason": "stop", "content": "ok", "reasoning_content": "omit"}

    monkeypatch.setattr(release_run, "_call_chat_completion", query)
    monkeypatch.setattr(release_run, "predict", query)
    for method in ("direct", "references"):
        assert release_run.query(q, method, "gem", "local") == {
            "id": q["id"],
            "finish_reason": "stop",
            "content": "ok",
        }
    with pytest.raises(ValueError):
        release_run.query(q, "other", "gem", "local")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
