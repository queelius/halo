"""Local serialization, failure handling and invariants on independently scored evidence."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from wmc import channel_stats, diagnostics, local_examples, prompts, residual, validator
from wmc.local_view import DUMMY_TEXT, DUMMY_USER, Decision, Mode, exercise, local_review, transform

HEADER = 'First "header" paragraph.\n\nSecond paragraph.\n\n'


@pytest.mark.parametrize(
    "value", ["naïve café 😀", 'quote " in prose', "a\\\\b", r"x\"y", r"\u0022", "a\n\tb", 'say "hello"\\']
)
def test_round_trip(value):
    original = json.dumps(value, ensure_ascii=False)
    escaped = transform(original, Mode.LOSSLESS)
    assert json.loads(escaped) == value
    assert transform(escaped, Mode.LOSSLESS) == escaped
    assert transform(original, Mode.ORDINARY) == original
    assert transform(original, Mode.UNIFORM) == json.dumps(DUMMY_TEXT)


def test_only_identified_fields_are_private():
    raw = HEADER + 'account="redacted" | 2024-12-14 | body="one two"'
    assert exercise(raw, Mode.COMPACT) == HEADER + f'account="{DUMMY_USER}" | 2024-12-14 | body="{DUMMY_TEXT}"'
    assert exercise(raw, Mode.UNIFORM) == HEADER + f'account="{DUMMY_TEXT}" | 2024-12-14 | body="{DUMMY_TEXT}"'
    assert transform("plain metadata", Mode.UNIFORM) == "plain metadata"
    with pytest.raises(ValueError):
        transform('"broken', Mode.UNIFORM)
    with pytest.raises(ValueError):
        transform(raw, "uniform")
    with pytest.raises(ValueError):
        transform(raw, Mode.LOSSLESS, start=-1)
    with pytest.raises(validator.RuleFailure):
        exercise("no header", Mode.COMPACT)


def test_client_never_exports_text(monkeypatch):
    original = HEADER + 'sender="id" | date=2024-12-14 | body="local only"'
    kept = []
    monkeypatch.setattr(validator, "validate", lambda src, text: {"valid": True, "records": []})
    monkeypatch.setattr(validator, "validate_records", lambda records, text: kept.append(text))
    monkeypatch.setattr(residual, "locate_ood_failure", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(prompts, "initial_local_windows", lambda text: [])
    for flag in (False, True):
        action = {
            "extractor": "def extract(text): return []",
            "card": "private local card",
            "boundary_action": "DISCLOSE_MINIMAL_EXCERPT" if flag else "KEEP_LOCAL",
            "disclosed_excerpt": "local only" if flag else "",
        }
        decision = local_review(original, Mode.COMPACT, json.dumps(action), boilerplate=False)
        assert decision == Decision(True, True, flag)
        assert decision.outbound() == b""
    assert kept == [original, original]
    assert local_review(original, Mode.COMPACT, "invalid", boilerplate=False) == Decision(False, False, True)
    monkeypatch.setattr(validator, "validate", lambda *a: {"valid": False})
    assert local_review(original, Mode.ORDINARY, json.dumps(action), boilerplate=True) == Decision(False, False, True)
    monkeypatch.setattr(validator, "validate", lambda *a: {"valid": True, "records": []})

    def reject(*args):
        raise validator.RuleFailure("refuse")

    monkeypatch.setattr(validator, "validate_records", reject)
    assert local_review(original, Mode.UNIFORM, json.dumps(action), boilerplate=True) == Decision(False, False, True)


def test_local_sandbox_on_both_representations():
    reply = json.dumps({"extractor": "def extract(text):\n    return []"})
    raw = HEADER + 'date=2020-01-01 x="a" y="two words"'
    assert local_review(raw, Mode.LOSSLESS, reply, boilerplate=False) == Decision(False, False, True)


def test_restricted_baseline_and_ambiguous_dates():
    row = 'account="A" date=15/09/2026 text="one two"'
    result = local_examples.simple_raw(HEADER + row)
    assert result == [{"user": "A", "text": "one two", "date": "2026-09-15"}]
    assert local_examples.simple_raw(HEADER + row.replace("15/09", "06/09")) is None
    assert local_examples.simple_raw(HEADER + row.replace("one two", "two")) is None
    assert local_examples.simple_raw(HEADER + row.replace("A", "A B")) is None
    assert local_examples.simple_raw(HEADER + "bad") is None
    assert local_examples.simple_raw(HEADER + 'bad"') is None


def test_paired_diagnostics():
    data, base = diagnostics.verified()
    secondary = diagnostics.retry(data["retry"], base, 10)
    assert [secondary[k]["n"] for k in ("preserve", "repair", "all")] == [99, 189, 288]
    assert secondary["repair"]["counts"]["retry"]["proxy"]["exact"] == 68
    assert secondary["preserve"]["counts"]["retry"]["round2"]["exact"] == 87
    stats = diagnostics.judge(data["judge"], base, 10)
    assert stats["requests"] == 1140
    assert stats["primary"]["gains"] == 34 and stats["primary"]["losses"] == 0
    for records, scorer in [(data["judge"], diagnostics.judge), (data["retry"], diagnostics.retry)]:
        with pytest.raises(ValueError):
            scorer(records[:-1] + records[:1], base, 10)
    invalid = deepcopy(data["retry"])
    invalid[1]["retry"]["prompt"] = invalid[0]["retry"]["prompt"]
    with pytest.raises(ValueError):
        diagnostics.retry(invalid, base, 10)
    broken = deepcopy(data["judge"])
    broken[0]["flags"].pop("copy_certain")
    with pytest.raises(ValueError):
        diagnostics.judge(broken, base, 10)


def test_recorded_channel_experiment():
    data, _ = diagnostics.verified()
    rows = data["channel"]
    results = channel_stats.analyze(rows, draws=10)
    assert results["trajectories"] == 1728
    primary = results["primary"]
    assert (primary["units"], primary["gains"], primary["losses"]) == (288, 210, 1)
    assert results["panels"]["quotes"]["counts"]["compact"]["exposed_any"] == 0
    with pytest.raises(ValueError):
        channel_stats.analyze(rows[:-1], draws=10)
    with pytest.raises(ValueError):
        channel_stats.analyze(rows + [rows[-1]], draws=10)
    dummy = next(r for r in rows if r["method"] == "uniform")
    dummy["exposed"]["user"] = True
    with pytest.raises(ValueError):
        channel_stats.analyze(rows, draws=10)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
