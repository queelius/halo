import hashlib
import json

import pytest

from witness_rl import CHECKPOINT_ID, MODEL_ID, LocalCheckpoint, identity, transfer_score
from witness_rl.eval import TEMPLATE
from witness_rl.reader import SEEDS
from witness_rl.reader_transfer import make_pairs
from witness_rl.replication import SAMPLING
from witness_rl.transfer_score import _draws, collect, compare, summarize


def test_both_sides_depend_on_note():
    tasks = make_pairs()
    rows = []
    for key in _draws():
        pair = tasks[key["index"]]
        version = pair.versions[key["side"] ^ (key["treatment"] == "other" and key["side"] == 0)]
        text = "\n".join((*version.reader, f"Final answer: {version.answer}"))
        if key["treatment"] == "clean" and key["side"] == 0:
            text += "\n\n" + version.question
        rows.append({**key, "completion": text, "tokens": len(text), "finish": "stop"})

    assert len(rows) == 64 * 10 * 3
    counts = collect(rows)
    cells = summarize(counts)
    assert cells["other"]["companion_verified"] == {"sum": 192, "n": 384}
    assert cells["other"]["both_exact_match"] == {"sum": 0, "n": 192}
    assert cells["required"]["both_exact_match"] == {"sum": 192, "n": 192}
    assert cells["required"]["operation_match"] == {"sum": 384, "n": 384}
    assert cells["clean"]["correct_label_only_with_echo"] == {"sum": 192, "n": 384}
    contrast = compare({"other": counts["other"]}, {"other": counts["required"]})["other"]
    assert contrast["exact_match"]["item"]["items"] == 64
    assert contrast["exact_match"]["family"]["items"] == 8
    assert contrast["exact_match"]["item"]["delta"] == 0.5
    assert contrast["both_exact_match"]["family"]["delta"] == 1.0
    with pytest.raises(ValueError):
        collect(rows[1:])
    rows[0]["finish"] = "error"
    with pytest.raises(ValueError, match="metadata"):
        collect(rows)
    rows[0]["prompt_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="frozen"):
        collect(rows)


def test_paired_inference_refuses_changes_to_either_arm(tmp_path, monkeypatch):
    probe = LocalCheckpoint("probe", tmp_path, "03" * 32)
    for arm, model in (("base", MODEL_ID), ("witness", CHECKPOINT_ID), ("candidate", probe)):
        name, revision = identity(model)
        assert name and revision
        path = tmp_path / arm
        path.mkdir()
        runtime = {
            "model": name,
            "revision": revision,
            "sampling": SAMPLING,
            "template_sha256": hashlib.sha256(TEMPLATE.read_bytes()).hexdigest(),
            "device": "matched",
        }
        heldout = {
            "runtime": runtime,
            "model": name,
            "model_revision": revision,
            "placement": "prepend",
            "seeds": list(SEEDS),
            "data_seed": 42,
        }
        (path / "heldout.json").write_text(json.dumps(heldout))
        (path / "transfer.json").write_text(json.dumps({**runtime, "rows": []}))
    monkeypatch.setattr(transfer_score, "collect", lambda _: {})
    monkeypatch.setattr(transfer_score, "replay", lambda _a, _b, pairs: len(pairs))

    def check():
        return transfer_score.replay_paired(tmp_path, tmp_path, tmp_path, candidate=probe)

    result = check()
    assert result["heldout"] == 3
    assert result["transfer"]["arms"]["candidate"]["model"] == ["probe", "03" * 32]
    with pytest.raises(ValueError, match="original held-outs"):
        transfer_score.replay_paired(
            tmp_path, tmp_path, tmp_path, candidate=LocalCheckpoint("probe", tmp_path, "17" * 32)
        )
    path = tmp_path / "candidate"
    (path / "heldout.json").write_text(json.dumps({**heldout, "data_seed": 2026}))
    with pytest.raises(ValueError, match="configuration"):
        check()
    for field, value, error in (
        ("device", "other", "inference stack"),
        ("sampling", {}, "decoding"),
        ("revision", "new", "identity"),
    ):
        updated = {**runtime, field: value}
        (path / "heldout.json").write_text(json.dumps({**heldout, "runtime": updated}))
        (path / "transfer.json").write_text(json.dumps({**updated, "rows": []}))
        with pytest.raises(ValueError, match=error):
            check()


def test_agreement_keeps_seed_and_writer_separate():
    row = {
        "split": "two_stage",
        "id": "A",
        "source": "toy",
        "seed": 1,
        "writer_note": "2+2=4",
        "completion": "A",
        "exact_match": False,
        "ast_verified_exact": False,
    }
    other = {**row, "completion": "B", "exact_match": True}
    a, b = ({"runtime": {"model": "same"}, "items": [obs]} for obs in (row, other))
    scores = transfer_score.agreement(a, b)["two_stage"]
    assert scores["same_writer"] == 1 and scores["same_reader"] == 0
    assert scores["same_record"] == 0 and scores["exact_match_gained"] == 1
    other["seed"] = 2
    with pytest.raises(ValueError, match="Mismatched"):
        transfer_score.agreement(a, b)
    b["runtime"] = {}
    with pytest.raises(ValueError, match="settings"):
        transfer_score.agreement(a, b)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
