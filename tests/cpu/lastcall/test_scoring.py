"""CPU tests of parsing, masking, field order, and the pinned observations."""

from __future__ import annotations

import itertools
import json
from dataclasses import asdict
from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch
import yaml

from lastcall import audit, calibration, metrics, score, train
from lastcall import eval as evaluate
from lastcall.task import BASE, REV, Case, Field, save


def example() -> Case:
    fields = tuple(Field(name, name, "details", name + "s", "meaning") for name in ("town", "date"))
    return Case("new/1/2", "events", "Monday please", fields, ("date",), "example")


class Tokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize, enable_thinking, add_generation_prompt):
        assert add_generation_prompt and not enable_thinking and not tokenize
        return messages[-1]["content"]

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        if text in ("Yes", "No"):
            return [1 if text == "Yes" else 2]
        return [4, 1] if "Field: date" in text or "different date" in text else [4, 4, 2]


class Model:
    device = "cpu"

    def __call__(self, input_ids, attention_mask, position_ids, logits_to_keep, use_cache):
        assert not use_cache and logits_to_keep == 1
        assert torch.equal((input_ids > 0).long(), attention_mask)
        assert torch.equal((attention_mask.sum(-1) - 1), position_ids[:, -1])
        logits = torch.nn.functional.one_hot(input_ids[:, -1:], num_classes=5).float()
        return SimpleNamespace(logits=logits)


def test_sorted_and_padded_forward_restores_original_order():
    tok = Tokenizer()
    qs = [[4, 4, 2], [3], [4, 1]]
    result = score.forward(Model(), tok, qs, ["Yes", "No"], 2)
    assert [r["label"] for r in result] == ["No", "Yes", "Yes"]
    assert [r["natural"] for r in result] == ["No", "", "Yes"]
    with pytest.raises(ValueError):
        score.forward(Model(), tok, qs, ["Yes", "Yes"], 2)
    with pytest.raises(ValueError):
        score.forward(Model(), tok, qs, ["Yes", "other"], 2)

    class Invalid(Model):
        def __call__(self, **kwargs):
            out = super().__call__(**kwargs)
            out.logits *= float("nan")
            return out

    with pytest.raises(ValueError):
        score.forward(Invalid(), tok, qs, ["Yes", "No"], 2)


def test_seeded_scoring_and_fresh_file(tmp_path, monkeypatch):
    case = example()
    incoming = tmp_path / "new.jsonl"
    out = tmp_path / "inside" / "out.json"
    save([asdict(case)], incoming)
    monkeypatch.setattr(evaluate, "open_model", lambda *args: (Model(), Tokenizer()))
    monkeypatch.setattr(evaluate, "hardware", lambda: {"device": "cpu"})
    evaluate.main(["--model", BASE, "--cases", str(incoming), "--out", str(out)])
    data = json.loads(out.read_text())
    assert (data["correct"], data["total"], data["distinct_requests"]) == (3, 3, 1)
    assert [r["seed"] for r in data["runs"]] == [42, 137, 2026]
    evaluate.main(["--cases", str(incoming), "--seed", "17", "--out", str(out)])
    assert json.loads(out.read_text())["total"] == 1
    info = score.evaluate(Model(), Tokenizer(), [case], [case], 2, "scope")
    assert info["counts"]["all"]["n"] == 1
    with pytest.raises(ValueError):
        evaluate.measure(Model(), Tokenizer(), evaluate.Panel([case], [], set()), [1], 2)
    with pytest.raises(ValueError):
        evaluate.measure(Model(), Tokenizer(), evaluate.Panel([case], [], set()), [1, 1], 2)


def test_loader_pins_and_paths(tmp_path, monkeypatch):
    calls = []

    def mock_download(repo, revision, allow_patterns):
        assert repo == evaluate.ADAPTER and revision == evaluate.ADAPTER_REV
        assert set(allow_patterns) == {"adapter_config.json", "adapter_model.safetensors"}
        return str(tmp_path)

    monkeypatch.setattr(evaluate, "snapshot_download", mock_download)
    monkeypatch.setattr(evaluate, "engine", lambda *args: calls.append(args))
    evaluate.open_model(BASE)
    assert calls[-1] == (BASE, REV, None)
    evaluate.open_model("other", tmp_path)
    assert calls[-1] == (str(tmp_path), None, "other")
    for k in ("adapter_config.json", "adapter_model.safetensors"):
        (tmp_path / k).write_bytes(b"test")
        monkeypatch.setitem(evaluate.SHA, k, sha256(b"test").hexdigest())
    evaluate.open_model(evaluate.ADAPTER)
    assert calls[-1] == (BASE, REV, str(tmp_path))
    (tmp_path / "adapter_model.safetensors").write_bytes(b"modified")
    with pytest.raises(ValueError):
        evaluate.open_model(evaluate.ADAPTER)
    for k in ("original.jsonl", "strict.jsonl", "train.jsonl"):
        monkeypatch.setitem(evaluate.SHA, k, save([asdict(example())], tmp_path / k))
    assert evaluate.panel(tmp_path, None).retained == {example().uid}
    monkeypatch.setattr(
        evaluate, "hf_hub_download", lambda repo, filename, repo_type, revision: str(tmp_path / filename)
    )
    assert evaluate.panel(None, None).cases == [example()]


def test_training_staging_refuses_to_overwrite(tmp_path, monkeypatch):
    conf = tmp_path / "recipe.yaml"
    folder = tmp_path / "input"
    folder.mkdir()
    src = folder / "sft.jsonl"
    target = tmp_path / "copy" / src.name
    monkeypatch.setitem(evaluate.SHA, src.name, save([example().train("date")], src))
    conf.write_text(yaml.safe_dump({"model_name_or_path": BASE, "model_revision": REV, "dataset": [str(target)]}))
    assert train.stage(folder, conf) == target
    assert train.stage(folder, conf) == target and target.read_bytes() == src.read_bytes()
    target.write_text("changed")
    with pytest.raises(FileExistsError):
        train.stage(folder, conf)


def test_unanswered_fields_are_errors():
    r = score.evaluate(Model(), Tokenizer(), [example()], [], 2)["rows"][0]
    assert metrics.summary([r])["exact"] == 1
    altered = {**r, "pred": ["", "Yes"]}
    out = metrics.summary([altered])
    assert out["exact"] == 0 and out["invalid_fields"] == 1
    assert "all=0/1" in metrics.concise(metrics.breakdown([altered]))
    for delta in ({"keys": ["date", "date"]}, {"gold": ["other"]}, {"pred": []}, {"pred": ["No", "?"]}):
        with pytest.raises(ValueError):
            metrics.summary([{**r, **delta}])
    with pytest.raises(ValueError):
        metrics.pack([example()], [{"label": "No", "pr": [0]}] * 3, set(), set())


def test_threshold_agrees_with_enumeration():
    values = [0.0, 0.2, 0.5, 0.8, 1.0]
    rows = [{"keys": ["old", "new"], "gold": ["new"], "yes": [x, y]} for x, y in itertools.product(values, repeat=2)]
    for cases in (rows, rows[:8], [{"keys": ["a"], "gold": [], "yes": [1.0]}]):

        def count(t):
            return metrics.summary(calibration.decide(cases, t))["exact"]

        assert count(calibration.threshold(cases)) == max(map(count, values + [2.0]))
    assert calibration.threshold([{"keys": ["a", "b"], "gold": ["a"], "yes": [0.1, 0.9]}]) == 0.5
    with pytest.raises(ValueError):
        calibration.threshold([])
    with pytest.raises(ValueError):
        calibration.threshold([{"keys": ["x"], "gold": ["y"], "yes": [0]}])
    with pytest.raises(ValueError):
        calibration.ranking([{"keys": ["x"], "gold": ["x"], "yes": [0]}])


def test_bootstrap_and_intervention_checks():
    r = score.evaluate(Model(), Tokenizer(), [example()], [], 2)["rows"][0]
    s = {**r, "pred": ["No", "No"]}
    result = audit.paired([s, s], [r, r], 32)
    assert result["dialogues"] == 1 and result["ci95"] == [1.0, 1.0]
    with pytest.raises(ValueError):
        audit.paired([s], [{**r, "id": "another"}])
    with pytest.raises(ValueError):
        audit.paired([], [])
    with pytest.raises(ValueError):
        audit.intervention([s, r])
    with pytest.raises(ValueError):
        audit.veto([r], {})


def test_archived_predictions_recover_both_positive_and_negative_results():
    data = audit.analyze(draws=20)
    assert data["strict"]["first"]["exact"] == [250, 257, 255]
    assert data["strict"]["base"]["exact"] == [1, 0, 1]
    assert data["strict"]["gain"]["dialogues"] == 286
    assert data["original"]["first"]["exact"] == [412, 419, 416]
    assert data["intervention"]["first"]["both"] == 2
    assert data["intervention"]["second"]["both"] == 355
    assert data["fresh"]["models"]["veto"]["all"]["exact"] == 173
    assert data["fresh"]["models"]["second"]["all"]["exact"] == 161
    assert data["baselines_strict"]["examples"]["known_count"] == 203
    assert data["general"]["first"]["forced"] == [57, 216]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
