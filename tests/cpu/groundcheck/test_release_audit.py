"""Exercise device-independent guards around the paired model and NLI runs."""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from groundcheck import GroundCheckItem
from groundcheck.releases import readers, release_run, replay
from groundcheck.releases.release_stats import Grade

DOCS = {"DOC 1": "Widgets in the active build use three slots."}
CLAIM = "Every widget has three slots."
Q = {"claim": CLAIM, "docs": DOCS, "id": "1"}
ITEM = GroundCheckItem("1", "test", "site", "", "SUPPORTED", CLAIM, DOCS)
GOOD = Grade(True, True, True, True, True, True, False, "SUPPORTED", False, False, 1, 12, 0)


def test_grade_consistency():
    replay.validate(GOOD, "SUPPORTED", "direct")
    bad = [
        {"changed": 1},
        {"predicts": "CONTRADICTED"},
        {"calls": 3},
        {"tokens": 0},
        {"tokens": 1025},
        {"compared": 1},
        {"extra": True, "calls": 2},
        {"explicit": False},
    ]
    for kw in bad:
        with pytest.raises(ValueError):
            replay.validate(replace(GOOD, **kw), "SUPPORTED", "direct")
    with pytest.raises(ValueError, match="Pass with wrong"):
        replay.validate(replace(GOOD, verdict=False, predicts="CONTRADICTED"), "SUPPORTED", "selector")
    with pytest.raises(ValueError, match="Changed"):
        replay.unpack({"model_pins": {}})


def test_score_archive(tmp_path: Path):
    p = tmp_path / "bad.gz"

    p.write_bytes(gzip.compress(b"{}"))
    with pytest.raises(ValueError, match="Wrong outcome"):
        replay.load(p)
    rows = replay.load()
    counts = replay.summary(rows, draws=20)
    changes = counts["direct_changes"]["competing"]
    assert changes["evidence_changes"] == {
        "gain_verdict": 27,
        "gain_quote": 3,
        "gain_both": 2,
        "loss_verdict": 2,
        "loss_quote": 10,
    }
    assert changes["by_project"]["triple"]["control"] == 7
    assert changes["by_project"]["triple"]["treatment"] == 68
    assert counts["primary"]["sufficient"]["by_project"]["gains"] == 0
    assert counts["primary"]["sufficient"]["by_project"]["losses"] == 0
    assert counts["decisive_costs"]["trained"]["selector"]["extra"] == 1
    assert counts["decisive_costs"]["trained"]["routed"]["extra"] == 0
    # An invalid reply may retain a correct proposed label. It must still fail.
    invalid = [g for r in rows if (g := r.scores["base"]["id_only"]).predicts == r.truth and not g.verdict]
    assert len(invalid) == 32
    with pytest.raises(ValueError, match="Malformed"):
        replay.validate(replace(invalid[0], verbatim=True), "UNVERIFIABLE", "id_only")
    with pytest.raises(ValueError, match="Duplicate"):
        replay.direct_changes([rows[0], rows[0]], rows[0].archive, 20)
    with pytest.raises(ValueError, match="Incomplete"):
        replay.direct_changes([rows[0]], rows[0].archive, 20)


def test_release_shards(tmp_path: Path):
    index = {"weight_map": {"layer": "model.safetensors"}}
    f = tmp_path / "model.safetensors"

    def write(start: int, stop: int):
        head = json.dumps({"layer": {"data_offsets": [start, stop]}}).encode()
        f.write_bytes(len(head).to_bytes(8, "little") + head + b"xyz")

    write(0, 3)
    assert release_run.check_shards(tmp_path, index)["tensor_bytes"] == 3
    assert len(release_run.references()) == 2
    for weights in ({}, {"other": "model.safetensors"}, {"layer": "x/other.safetensors"}):
        with pytest.raises(ValueError):
            release_run.check_shards(tmp_path, {"weight_map": weights})
    for start, stop in [(1, 3), (0, 4), (0, 2)]:
        write(start, stop)
        with pytest.raises(ValueError):
            release_run.check_shards(tmp_path, index)
    f.write_bytes(b"no")
    with pytest.raises(ValueError):
        release_run.check_shards(tmp_path, index)


def test_consistent_inputs(tmp_path: Path, monkeypatch):
    f = tmp_path / "prompts.json"

    def allow(data):
        raw = json.dumps(data).encode()
        monkeypatch.setattr(release_run, "EXPECTED", hashlib.sha256(raw).hexdigest())
        f.write_bytes(raw)

    allow([Q] * 1128)
    with pytest.raises(ValueError, match="schema"):
        release_run.load_inputs(f)
    allow([{**Q, "id": str(i)} for i in range(1128)])
    assert len(release_run.load_inputs(f)) == 1128
    seq = [3, 5, 7]

    class Tokenizer:
        @staticmethod
        def from_pretrained(*_args, **_kw):
            return Tokenizer()

        def apply_chat_template(self, msgs, **kw):
            assert len(msgs) == 2 and kw["add_generation_prompt"] and kw["enable_thinking"] is False
            return {"input_ids": [seq]}

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=Tokenizer))
    assert len(release_run.token_digests(tmp_path, [Q])) == 2
    seq.extend([0] * 3070)
    with pytest.raises(ValueError, match="context"):
        release_run.token_digests(tmp_path, [Q])


def test_local_server(monkeypatch, tmp_path: Path):
    events = []

    class Model:
        def __init__(self, cmd, *, start_new_session):
            assert start_new_session
            assert cmd[0:2] == ["vllm", "serve"]
            assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
            events.append("loaded")

        def terminate(self):
            events.append("terminated")

        def poll(self):
            return None

        def wait(self, timeout):
            events.append("waited")

    def fake(*_args, **_kw):
        return {"finish_reason": "stop", "content": "ok", "completion_tokens": 4}

    monkeypatch.setattr(release_run.subprocess, "Popen", Model)
    monkeypatch.setattr(release_run, "_wait_vllm_healthy", lambda *args, **kw: None)
    monkeypatch.setattr(release_run, "_find_free_port", lambda: 9999)
    monkeypatch.setattr(release_run, "_call_chat_completion", fake)
    monkeypatch.setattr(release_run, "predict", fake)
    info = release_run.serve(tmp_path, "name", tmp_path, [Q], 2, "base")
    assert events == ["loaded", "terminated", "waited"]
    for tag in ("direct", "references"):
        raw = (tmp_path / f"base_{tag}.jsonl").read_bytes()
        assert info[tag]["sha256"] == hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(release_run, "predict", lambda *args, **kw: {"finish_reason": "error"})
    with pytest.raises(ValueError, match="incomplete"):
        release_run.serve(tmp_path, "name", tmp_path, [Q], 2, "other")
    assert events[-2:] == ["terminated", "waited"]


def test_local_encoders(tmp_path: Path):
    panel = {"test": [ITEM]}
    pairs = readers.pairs(panel)
    raw = json.dumps(pairs, sort_keys=True, ensure_ascii=False).encode()
    data = tmp_path / "pairs.json"
    data.write_text("{}")
    with pytest.raises(ValueError, match="prompt"):
        readers.encoder_outputs(tmp_path, panel)
    data.write_bytes(raw)
    specs = json.loads(Path(readers.__file__).with_name("nli_refs.json").read_bytes())
    out = tmp_path / "readers"
    out.mkdir()
    p = {"entailment": 0.7, "contradiction": 0.2, "neutral": 0.1}
    for tag, spec in specs.items():
        info = {
            "outputs": dict.fromkeys(pairs, p),
            "reference": spec,
            "meta": {"sha256": hashlib.sha256(raw).hexdigest()},
            "max_length": 128,
        }
        target = out / (tag + ".json")
        target.write_text(json.dumps(info))
    assert len(readers.encoder_outputs(tmp_path, panel)) == 2
    p["neutral"] = 0.42
    target.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="probabilities"):
        readers.encoder_outputs(tmp_path, panel)
    info["reference"] = {}
    target.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="identity"):
        readers.encoder_outputs(tmp_path, panel)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
