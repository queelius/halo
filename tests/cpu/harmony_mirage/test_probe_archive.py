"""End-to-end synthetic replay, independent of GPU availability and the measured archives."""

import copy
import gzip
import json
from types import SimpleNamespace

import pytest

from harmony_mirage.probes import channels, diagnostics, midpoint_report, select
from harmony_mirage.probes.model_paths import REVISIONS
from harmony_mirage.probes.pool import ALL_MODELS, FULL, MODELS, RETRIES, SUITE, Attempt, choose, policies
from harmony_mirage.probes.prospective import REFERENCE_SHA256
from harmony_mirage.probes.score_probe import digest, fingerprint
from harmony_mirage.sandbox import Verdict


def table_for(values):
    prompts = dict.fromkeys(RETRIES, 6)
    return {
        p.label: choose(
            p,
            prompts,
            lambda variant, cap: Attempt(variant, 6, min(cap, 800), values[RETRIES.index(variant)]),
        ).score(2)
        for p in policies()
    }


def test_wrong_prefix_or_answer_detected():
    table = table_for([1, 2, 2])
    menu = {p.label: p for p in policies()}
    prompts = dict.fromkeys(RETRIES, 6)
    select.consistent(table, menu, prompts)
    for field, value, error in (
        ("generated", 17, "prefix length"),
        ("vote", "altered", "vote for the same prefix"),
    ):
        edited = copy.deepcopy(table)
        edited[select.PRIMARY_POOL]["calls"][0][field] = value
        with pytest.raises(ValueError, match=error):
            select.consistent(edited, menu, prompts)
    table["single/plan"]["correct"] = False
    with pytest.raises(ValueError, match="integer scored differently"):
        select.consistent(table, menu, prompts)


def test_accounting_of_successful_and_unsuccessful_retries():
    cases = [[Verdict("timeout"), 2, 2], [1, 2, 2], [2, 1, 1], [2, 2, 1], [Verdict("missing_code")] * 3]
    rows = {str(i): {"family": "f", "policies": table_for(case)} for i, case in enumerate(cases)}
    result = diagnostics.retry(rows)
    assert result["paired"]["baseline_correct"] == 2
    assert result["paired"]["trained_correct"] == 3
    assert result["extra_generated"] == 7200
    assert result["extra_prompt"] == 54
    assert result["counts"] == {
        "attempted_retry": 5,
        "recovered_no_integer": 1,
        "corrected_integer": 1,
        "replaced_correct_integer": 1,
        "no_integer_after_retries": 1,
    }


def mock_scores(folder, split, decision=None):
    for arm, model in ALL_MODELS.items():
        values = {"base": [1, 2, 1], "harmony": [2, 2, 1], "self_code": [1, 1, 1], "midpoint": [2, 2, 2]}[arm]
        cfg = {
            "arm": arm,
            "source": arm,
            "split": split,
            "design": select.DESIGN,
            "method": "mock",
            "choice": digest(decision) if decision else None,
            "metadata": {
                "model": model,
                "revision": REVISIONS[model],
                "effort": "low",
                "max_tokens": FULL,
                "tasks_sha256": SUITE,
            },
        }
        row = {
            "id": split,
            "family": "f",
            "seed": 42,
            "signature": "token",
            "prompts": {v: fingerprint(v) for v in RETRIES},
            "policies": table_for(values),
        }
        with gzip.open(folder / f"{arm}.{split}.json.gz", "wt") as stream:
            json.dump({"settings": cfg, "results": [row]}, stream)


def test_frozen_development_to_confirmation(tmp_path, monkeypatch):
    design = tmp_path / "design.json"
    design.write_text(json.dumps({"membership": {s: [s] for s in ("development", "confirmation")}}))
    monkeypatch.setattr(select, "DESIGN", digest(design))
    decision = tmp_path / "decision.json"
    output = tmp_path / "confirmation.json"
    mock_scores(tmp_path, "development")
    select.lock(tmp_path, design, decision)
    choice = json.loads(decision.read_bytes())
    assert choice["sources"].keys() == MODELS.keys()
    assert choice["trained"] == {"arm": "harmony", "policy": "single/direct"}
    assert choice["base"] == {"arm": "base", "policy": "single/plan"}
    mock_scores(tmp_path, "confirmation", decision)
    select.verify(tmp_path, design, decision, output)
    contrasts = json.loads(output.read_bytes())["contrasts"]
    assert contrasts["same_prompt"]["paired"]["delta_pp"] == 100
    assert contrasts["selected_base"]["paired"]["delta_pp"] == 0
    assert contrasts[select.PRIMARY_POOL]["paired"]["trained_correct"] == 1
    augmented, _ = select.load(tmp_path, design, "confirmation", decision, models=ALL_MODELS)
    assert midpoint_report.compare_policy(augmented, "single/direct")["base"]["paired"]["delta_pp"] == 100
    dev, _ = select.load(tmp_path, design, "development")
    prior = {
        "seed": 42,
        "family": "f",
        "signature": "token",
        "exact": False,
        "completion_tokens": 800,
        "prompt_sha256": fingerprint("standard"),
    }
    check = diagnostics.repeated({"development": prior}, dev["base"])
    assert check["equal_generated_length"] == 1
    decision.write_text(json.dumps(choice))
    with pytest.raises(ValueError, match="development decision"):
        select.verify(tmp_path, design, decision, output)


def mock_control(condition, panel, model, i):
    forced = condition.channel
    natural = "final" if model == "self_code" else "analysis"
    channel = forced or natural
    passed = channel == "analysis" or i % 2 == 0
    return {
        "id": f"{panel}-{i}",
        "family": panel,
        "condition": condition.name,
        "seed": i,
        "effort": condition.effort,
        "forced": forced,
        "observed_first": channel,
        "prompt_sha256": fingerprint([i, panel, condition.effort]),
        "prompt_tokens": 20,
        "prefill_tokens": 3 if forced else 0,
        "sampled_tokens": 6 if forced else 9,
        "completion_tokens": 9,
        "thinking_tokens": 5 if channel == "analysis" else 0,
        "nonempty_final": True,
        "status": "pass" if passed else "wrong_answer",
        "exact": passed,
        "finish_reason": "stop",
        "response_sha256": fingerprint([channel, i]),
    }


def test_channel_crossover_on_mock_panel(tmp_path):
    for arm, model in ALL_MODELS.items():
        cfg = {
            "model": model,
            "revision": REVISIONS[model],
            "temperature": 0.0,
            "tasks_sha256": REFERENCE_SHA256,
            "max_tokens": FULL,
        }
        rows = [
            mock_control(c, family, arm, i)
            for family in ("arc", "gsm")
            for i in range(192)
            for c in channels.CONDITIONS
        ]
        with gzip.open(tmp_path / f"{arm}.channels.json.gz", "wt") as f:
            json.dump({"settings": cfg, "samples": rows}, f)
    extra = midpoint_report.panels(tmp_path)
    assert extra["arc"]["summary"]["medium-final"]["correct"] == 96
    panel = channels.analyze(tmp_path)["panels"]["gsm"]
    control = panel["models"]["self_code"]
    assert control["summary"]["medium-auto"]["correct"] == 96
    assert control["summary"]["medium-analysis"]["correct"] == 192
    assert control["contrasts"]["medium-final_minus_medium-auto"]["identical_responses"] == 192
    assert control["contrasts"]["medium-analysis_minus_medium-final"]["paired"]["delta_pp"] == 50
    assert diagnostics.prefill(tmp_path)["gsm/self_code_minus_base"]["delta_pp"] == 0
    sample = mock_control(channels.CONDITIONS[1], "arc", "base", 0)
    sample["sampled_tokens"] += 1
    with pytest.raises(ValueError, match="accounting"):
        diagnostics.validate_condition(sample, channels.CONDITIONS[1])


def test_prompt_difference_uses_the_same_questions_and_subtracts_base_changes():
    scores = {
        arm: {str(k): {"family": "example", "policies": table_for(values)} for k, values in enumerate(rows)}
        for arm, rows in {
            "base": ([2, 2, 1], [1, 2, 1]),
            "harmony": ([2, 1, 1], [1, 2, 1]),
        }.items()
    }
    result = diagnostics.prompt_effects(scores)
    assert result["plan_minus_direct"]["base"]["delta_pp"] == 50
    assert result["plan_minus_direct"]["harmony"]["delta_pp"] == 0
    assert result["plan_minus_direct"]["interaction"]["delta_pp"] == -50
    assert result["plan_minus_standard"]["interaction"]["delta_pp"] == -50
    scores["harmony"].pop("0")
    with pytest.raises(ValueError, match="Different question sets"):
        diagnostics.prompt_effects(scores)


def test_openings_require_one_matching_raw_sample_per_question_and_prompt():
    scores = {"id": {"prompts": dict.fromkeys(RETRIES, "digest"), "policies": table_for([1, 2, 2])}}
    samples = [
        (SimpleNamespace(panel=k, task_id="id"), {"tokens": [1, 2, 3] + [4] * 797, "prompt_sha256": "digest"})
        for k in RETRIES
    ]
    markers = {"analysis": [1, 2, 3]}
    assert diagnostics.opening_counts(samples, scores, markers) == {k: {"analysis": 1} for k in RETRIES}
    with pytest.raises(ValueError, match="Missing"):
        diagnostics.opening_counts(samples[1:], scores, markers)
    samples[0][1]["tokens"].pop()
    with pytest.raises(ValueError, match="Different response"):
        diagnostics.opening_counts(samples, scores, markers)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
