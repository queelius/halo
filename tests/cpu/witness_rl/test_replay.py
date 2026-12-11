"""Offline checks for operation agreement and paired replay of saved generations."""

import json
from itertools import product

import pytest

from witness_rl import MODEL_ID, MODEL_REVISION
from witness_rl import replay as audit
from witness_rl.data import Item
from witness_rl.eval import SPLITS
from witness_rl.operations import operation_counts
from witness_rl.replay import paired_effect, reader_diagnostics


def test_reference_requires_a_full_exact_program():
    expected = operation_counts(["16 - 3 - 4 = 9", "9 * 2 = 18"], "18")
    assert expected is not None and expected.total() == 3
    assert operation_counts(["16 - 3 = 13", "13 - 4 = 9", "2 * 9 = 18"], "18") == expected
    assert operation_counts(["9 * 2 = 18"], "18") != expected
    assert operation_counts(["(16 - 3 - 4) * 2 = 18"], "18") == expected
    assert operation_counts(["2 * 9 = 18", "2 * 9 = 18"], "18") != operation_counts(["2 * 9 = 18"], "18")
    assert operation_counts(["2 * 9 = 18", "3 + 4 = 7"], "18") is None
    assert operation_counts(["1 / 3 = 1/3"], "1/3") != operation_counts(["3 / 1 = 3"], "3")
    assert operation_counts(["0.1 + 0.2 = 0.3"], "0.3")
    assert operation_counts(["0.1 + 0.2 = 0.30000000000000004"], "0.3") is None


def test_bad_or_empty_calculations_fail_closed():
    for line in ("4 = 4", "2 / 0 = 4", "2 + 2 = 5", "f(2) = 4", "2 ** 2 = 4", "junk", "2 + 2 = 4 = 4"):
        assert operation_counts([line], "4") is None
    assert operation_counts([], "4") is None


def test_reader_controls_preserve_the_original_protocol_and_never_pick_using_gold():
    trace = "<note>\nFinal answer: 2\nFinal answer: 4\n</note>"
    assert reader_diagnostics(trace, "4") == {
        "remove_note": True,
        "last_label": True,
        "multiple_labels": True,
    }
    assert not reader_diagnostics(trace, "2")["last_label"]
    assert not reader_diagnostics("2 + 2 = 4\n4", "4")["last_label"]
    assert not reader_diagnostics("Final answer: 4\n</other>", "4")["remove_note"]
    assert not reader_diagnostics("Final answer: 4\nFinal answer: no", "4")["last_label"]


def test_paired_sign_flip_keeps_repeated_draws_together():
    result = paired_effect([3, 3, 3, 0], 3)
    assert result["delta"] == 0.75 and result["p"] == 0.25
    # Signs on magnitudes 1, 2 and 3 give sums ±6, ±4, ±2, 0, 0.
    assert paired_effect([-1, 2, 3], 3)["p"] == 0.5
    assert paired_effect([0, 0], 3)["p"] == 1
    with pytest.raises(ValueError, match="paired"):
        paired_effect([], 3)
    with pytest.raises(ValueError, match="paired"):
        paired_effect([2], 1)


def test_percentile_interval_matches_enumeration():
    values = [-2, -1, 0, 3, 3]
    draws = 3
    samples = sorted(sum(v) / (draws * len(values)) for v in product(values, repeat=len(values)))
    lo, hi = samples[len(samples) // 40], samples[39 * len(samples) // 40]
    assert paired_effect(values, draws)["ci95"] == [lo, hi]


def test_complete_replay_checks_the_reference_and_rejects_missing_or_changed_rows(tmp_path, monkeypatch):
    gsm8k, svamp = tmp_path / "gsm8k.jsonl", tmp_path / "svamp.json"
    gsm8k.write_text(json.dumps({"question": "G", "answer": "<<2+2=4>>4\n#### 4"}) + "\n")
    svamp.write_text(json.dumps([{"Body": "S", "Question": "Q", "ID": "1", "Equation": "(2.0 + 2.0)", "Answer": 4}]))
    splits = {
        "eval_gsm8k": [Item("g", "G", "4", "a")],
        "eval_svamp": [Item("svamp:1", "S Q", "4", "b")],
        "eval_two_stage": [Item("t", "T", "4", "c", "first", "2")],
        "eval_cloze": [Item("c", "C", "hello", "d")],
    }
    monkeypatch.setattr(audit, "load_splits", lambda *, seed: splits)
    base, candidate = tmp_path / "base.json", tmp_path / "model.json"
    rows = []
    valid = {"n_equations": 1, "n_valid": 1, "n_slips": 0, "all_verified": True, "no_equations": False}
    for split in SPLITS:
        (item,) = splits[f"eval_{split}"]
        row = {
            "source": item.source,
            "split": split,
            "id": item.id,
            "seed": 42,
            "completion": "hello",
            "tokens": 5,
            "exact_match": True,
            "tag_echo": False,
        }
        if split != "cloze":
            row.update(completion="2 + 2 = 4\nFinal answer: 4", reader_audit=valid, ast_verified_exact=True, n_slips=0)
        if split == "two_stage":
            row.update(writer_note="1 + 1 = 2\nFinal answer: 2", writer_exact_match=True, writer_audit=valid)
        rows.append(row)
    report = {
        "data_seed": 1,
        "max_tokens": 512,
        "temperature": 0.7,
        "seeds": [42],
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "placement": "prepend",
        "items": rows,
    }
    base.write_text(json.dumps(report))
    report.update(model="control", model_revision=None)
    rows[0]["completion"] = "7 - 3 = 4\nFinal answer: 4"
    candidate.write_text(json.dumps(report))
    result = audit.replay(gsm8k, svamp, [(base, candidate)])
    assert result["runs"]["control"]["splits"]["svamp"]["operation_match"] == {"n": 1, "sum": 1}
    effects = result["contrasts"][0]["splits"]
    assert effects["gsm8k"]["operation_match"]["delta"] == -1
    assert effects["gsm8k"]["ast_verified_exact"]["delta"] == 0
    assert effects["two_stage"]["writer_exact_match"]["delta"] == 0
    assert effects["cloze"]["exact_match"]["delta"] == 0
    for changes, message in (
        ({"seeds": [42, 43]}, "shared sampling configuration"),
        ({"temperature": 0.0}, "shared sampling configuration"),
        ({"model": MODEL_ID, "model_revision": "changed"}, "base revision"),
        ({"model": MODEL_ID, "model_revision": MODEL_REVISION}, "Ambiguous run"),
    ):
        candidate.write_text(json.dumps({**report, **changes}))
        with pytest.raises(ValueError, match=message):
            audit.replay(gsm8k, svamp, [(base, candidate)])
    for seeds in ([], [42, 42], [True], ["42"]):
        with pytest.raises(ValueError, match="distinct generation seeds"):
            audit.collect_scores({**report, "seeds": seeds}, splits, {})
    for changed, reason in (
        (rows[:-1], "Missing"),
        ([{**rows[0], "tokens": -1}, *rows[1:]], "token count"),
        ([*rows[:2], {**rows[2], "writer_audit": {}}, rows[3]], "writer audit"),
        (rows + [rows[0]], "duplicate"),
        ([{**rows[0], "completion": "4"}, *rows[1:]], "audit differs"),
        ([{**rows[0], "exact_match": False}, *rows[1:]], "exact_match differs"),
    ):
        candidate.write_text(json.dumps({**report, "items": changed}))
        with pytest.raises(ValueError, match=reason):
            audit.replay(gsm8k, svamp, [(base, candidate)])
    candidate.write_text(json.dumps(report))
    initial = gsm8k.read_text()
    gsm8k.write_text(initial.replace("#### 4", "#### 5"))
    with pytest.raises(ValueError, match="GSM8K reference mismatch"):
        audit.replay(gsm8k, svamp, [(base, candidate)])
    gsm8k.write_text("")
    with pytest.raises(ValueError, match="Incomplete"):
        audit.replay(gsm8k, svamp, [(base, candidate)])
    gsm8k.write_text(initial)
    svamp.write_text(svamp.read_text().replace("S Q", "X").replace('"S"', '"Z"'))
    with pytest.raises(ValueError, match="SVAMP reference mismatch"):
        audit.replay(gsm8k, svamp, [(base, candidate)])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
