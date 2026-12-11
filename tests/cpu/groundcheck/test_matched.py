"""Check that compact files retain all outcomes without claims, quotes or question IDs."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from groundcheck import GroundCheckItem, verify_prediction
from groundcheck.evidence_swap import build_items
from groundcheck.references import passages, render
from groundcheck.scripts.matched import (
    ARMS,
    Study,
    Task,
    compare_triplets,
    fingerprint,
    restore,
    rotate,
    strip_rows,
    summarize,
    tasks,
)
from groundcheck.scripts.panel_summary import READERS
from groundcheck.scripts.selector_panel import summarize as summarize_panel

ITEM = GroundCheckItem(
    "private",
    "a",
    "host-a",
    "",
    "SUPPORTED",
    "Claim",
    {"DOC 1": "The constant is exactly 45 units.\n" + "This is another source line.\n" * 28},
    gold_anchors_by_doc={"DOC 1": ["45 units"]},
)
RAW = json.dumps(
    {"verdict": "SUPPORTED", "answer": "The passage gives this value.", "evidence": ["P001"], "conflict_detail": ""}
)


def _row(item: GroundCheckItem) -> dict:
    content = render(RAW, passages(item.docs))
    return {
        "content": content,
        "split": item.split,
        "problem_id": item.problem_id,
        "finish_reason": "stop",
        "prompt_tokens": 123,
        "completion_tokens": 35,
        **verify_prediction(content, item).to_dict(),
    }


def test_strip_outcomes_without_leaking_text() -> None:
    second = replace(ITEM, split="b", host="host-b", verdict="CONTRADICTED")
    items = [ITEM, second]
    stripped = strip_rows(items, [_row(second), _row(ITEM)])
    assert stripped["strict_grounded_ok"] == [True, False]
    assert "private" not in json.dumps(stripped)
    records = restore(items, stripped)
    assert records[0]["strict_grounded_ok"] and not records[1]["strict_grounded_ok"]
    with pytest.raises(ValueError, match="per item"):
        strip_rows(items, [_row(second), _row(second)])
    with pytest.raises(ValueError, match="disagrees"):
        strip_rows([ITEM], [{**_row(ITEM), "strict_grounded_ok": False}])
    with pytest.raises(ValueError, match="outcome"):
        restore([ITEM], stripped)
    with pytest.raises(ValueError, match="Inconsistent"):
        restore(items, {**stripped, "fabricated_quote": [True, False]})
    with pytest.raises(ValueError, match="count"):
        restore(items, {**stripped, "cited_chars": [0, -1]})
    with pytest.raises(ValueError, match="Boolean"):
        restore(items, {**stripped, "truncated": [0, 0]})


def test_rotation_stays_within_sources() -> None:
    choices = passages({**ITEM.docs, "DOC 2": "A second, single-passage document."})
    shifted = rotate(choices)
    assert shifted[0].quote == choices[1].quote and shifted[-1] == choices[-1]
    row = {**_row(ITEM), "unresolved": False, "raw_content": RAW}
    out = strip_rows([ITEM], [row])
    assert out["strict_grounded_ok"] == [True] and out["rotated_strict"] == [False]
    with pytest.raises(ValueError, match="Renderer"):
        strip_rows([ITEM], [{**row, "unresolved": True}])


def test_triplet_pairs_and_schedules() -> None:
    items = build_items(per_layout=1)
    sample = [{"problem_id": it.problem_id, "verdict_ok": True, "strict_grounded_ok": True} for it in items]
    a, b = sample, [{**r, "strict_grounded_ok": False} for r in sample]
    tally = compare_triplets(items, b, a)
    assert tally["strict_pairs"]["wins"] == 4
    assert tally["base"]["overall"]["all_verdicts"] == 4
    assert tasks(Study.FOLLOWUP, [ITEM])["missing"].seeds == (42, 137)
    assert tasks(Study.REFERENCES, [ITEM])["reverse"].seeds == (42,)
    assert tasks(Study.PAIRED, [ITEM])["web"].seeds == (42, 137, 2026)
    compact = strip_rows([ITEM], [_row(ITEM)])
    saved = {"web_check": {"items_sha256": fingerprint([ITEM]), "42": dict.fromkeys(ARMS, compact)}}
    result = summarize({"web_check": Task([ITEM], (42,))}, saved)
    assert result["web_check"]["pooled"]["final"]["strict_grounded_ok"] == 1
    by_label = result["web_check"]["by_verdict"]["SUPPORTED"]
    assert by_label["n"] == 1 and by_label["strict_grounded_ok"]["final"] == 1
    assert by_label["verdict_ok"]["by_primary_host"]["groups"] == 1
    with pytest.raises(ValueError, match="ordering"):
        summarize({"web_check": Task([replace(ITEM, claim="changed")], (42,))}, saved)


def test_blinded_panels_use_paired_denominators() -> None:
    full = {m: [ITEM.verdict, ITEM.verdict] for m in READERS}
    vote = {m: [ITEM.verdict, None] for m in READERS}
    items = [ITEM, replace(ITEM, split="b")]
    saved = {
        "items_sha256": fingerprint(items),
        "arms": {
            f"{arm}_{mode}": {"strict": [True, True], "votes": vote if mode == "direct" else full}
            for arm in ARMS
            for mode in ("direct", "references", "cascade")
        },
    }
    out = summarize_panel(items, saved, full)
    assert out["all_evidence"]["items"] == 2
    assert out["full_agreement"]["direct_to_references"]["base"]["wins"] == 1
    assert out["full_agreement"]["passed"]["final_direct"] == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
