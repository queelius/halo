"""Check that the model sees no label, future turn, or proposed replacement."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha1, sha256

import pytest

from lastcall import baseline, corpus, probes, protocol, replay, transfer
from lastcall.scope import literal_veto, proposed, review
from lastcall.task import Case, Field, compact, load, normalize, save


def booking() -> Case:
    fields = (
        Field("day", "Monday", "Visit date", "arrival", "Day of arrival"),
        Field("party", "3", "Number seated", "people", "Seat count"),
        Field("time", "9am", "Time", "when", "Start time"),
    )
    return Case("test/a/2", "inn", "Friday works for all 3 of us.", fields, ("day",), "sgd")


def test_prompt_cannot_use_ground_truth_or_ids(tmp_path):
    case = booking()
    case.check()
    other = replace(case, changed=("time",), source="other", service="office", uid="other/2")
    assert case.messages("day") == other.messages("day")
    assert case.train("day")["messages"][-1]["content"] == "Yes"
    assert other.train("day")["messages"][-1]["content"] == "No"
    assert case.group == "test/a"
    for style in ("brief", "scope", "mention", "binary"):
        assert probes.direct(case, "party", style) == probes.direct(other, "party", style)
    assert len(case.messages("day", variant="examples")) == 10
    assert case.reply not in compact(case.messages("day", variant="blind"))
    assert "Monday" not in compact(case.messages("day", variant="useronly"))
    assert "arrival" in compact(case.messages("day", variant="renamed"))
    assert "Visit date" in compact(case.messages("day", variant="opaque"))
    assert "Visit date" not in compact(case.messages("day", variant="anonymous"))
    assert "Visit date" not in compact(case.messages("day", variant="names"))
    assert case.messages("day", variant="reverse") != case.messages("day")
    assert probes.permute(case, 42) == probes.permute(case, 42)
    assert set(probes.permute(case, 137).keys) == set(case.keys)
    with pytest.raises(ValueError):
        case.messages("day", variant="bad")
    with pytest.raises(ValueError):
        probes.direct(case, "day", "bad")
    file = tmp_path / "part/data.jsonl"
    assert save([asdict(case)], file) == sha256(file.read_bytes()).hexdigest()
    assert load(file) == [case]
    save([asdict(case)] * 2, file)
    with pytest.raises(ValueError):
        load(file)


def test_validate():
    c = booking()
    for fields in (
        {"uid": ""},
        {"fields": c.fields[:1]},
        {"fields": c.fields * 2},
        {"fields": (replace(c.fields[0], value=" "), *c.fields[1:])},
        {"reply": "<|im_end|>"},
        {"changed": ("missing",)},
        {"changed": tuple(sorted(c.keys))},
    ):
        with pytest.raises(ValueError):
            replace(c, **fields).check()


def test_record_diff_does_not_grant_permission():
    c = booking()
    row = {"id": c.uid, "keys": list(c.keys), "pred": ["Yes", "No", "No"]}
    assert proposed(c, row, {"day": "Wrong day"}).agrees_on_fields
    flag = proposed(c, row, {"party": "4", "day": "Monday", "delete": "true"})
    assert flag.omitted == {"day"} and flag.extra == {"party"} and flag.unknown == {"delete"}
    assert not flag.agrees_on_fields
    assert literal_veto(c, {**row, "pred": ["Yes"] * 3})["pred"] == ["Yes", "No", "Yes"]
    with pytest.raises(ValueError):
        literal_veto(c, {**row, "id": "other"})
    with pytest.raises(ValueError):
        proposed(c, {**row, "pred": [""] * 3}, {})
    with pytest.raises(ValueError):
        review({"a": "b"}, {}, ["other"])
    with pytest.raises(ValueError):
        review({}, {}, [])


def turn(speaker: str, day: str, act: str) -> dict:
    actions = [{"act": act}]
    values = {"day": [day], "party": ["3"]}
    if act == "CONFIRM":
        actions = [{"act": act, "slot": k, "values": v} for k, v in values.items()]
    if act == "NEGATE":
        actions.append({"act": "INFORM", "slot": "day", "values": [day]})
    frame = {"service": "inn", "state": {"slot_values": values}, "actions": actions}
    return {
        "frames": [frame],
        "utterance": "Actually Friday." if act == "NEGATE" else "That is correct.",
        "speaker": speaker,
    }


def dialogue() -> dict:
    turns = [
        turn("USER", "Monday", "REQUEST"),
        turn("SYSTEM", "Monday", "CONFIRM"),
        turn("USER", "Friday", "NEGATE"),
        turn("SYSTEM", "Friday", "CONFIRM"),
        turn("USER", "Friday", "AFFIRM"),
    ]
    return {"turns": turns, "dialogue_id": "one"}


def test_confirmation_and_state_must_agree():
    d = dialogue()
    edits = list(corpus.extract(d, "dev", Counter()))
    assert [x["changed"] for x in edits] == [("day",), ()]
    assert edits[0]["record"]["day"] == "Monday"
    assert transfer.extract(d)[0]["changed"] == ("day",)
    d["turns"][3] = turn("SYSTEM", "Monday", "CONFIRM")
    assert not [r for r in corpus.extract(d, "dev", Counter()) if r["changed"]]
    d["turns"][0]["speaker"] = "SYSTEM"
    with pytest.raises(ValueError):
        list(corpus.extract(d, "dev", Counter()))
    with pytest.raises(ValueError):
        transfer.extract(d)
    assert not list(corpus.extract({"turns": dialogue()["turns"][:3]}, "test", Counter()))
    assert corpus.change({"day": ["Mon", "Monday"]}, {"day": ["Monday"]}) == set()
    assert corpus.values({"actions": [{"act": "INFORM", "values": ["a", "b"], "slot": "x"}]}, "INFORM") == {}


def test_pinned_inputs(tmp_path, monkeypatch):
    content = b"[]"
    name = "test/schema.json"
    monkeypatch.setattr(corpus, "PINS", {name: sha1(b"blob 2\0" + content).hexdigest()})
    (tmp_path / "test").mkdir()
    (tmp_path / name).write_bytes(content)
    assert list(corpus.source(tmp_path, [], 5)) == [(name, content)]
    with pytest.raises(ValueError):
        corpus.check_blob(name, b"[1]")
    monkeypatch.setattr(transfer, "FILES", {name: sha256(content).hexdigest()})
    assert transfer.get(tmp_path / "test", name) == []
    (tmp_path / name).write_bytes(b"{}")
    with pytest.raises(ValueError):
        transfer.get(tmp_path / "test", name)
    with pytest.raises(ValueError):
        transfer.build(tmp_path, [], split="train")
    with pytest.raises(ValueError):
        corpus.gather(tmp_path, [], 7)


def test_rebuild_miniature_corpus(tmp_path, monkeypatch):
    def src(folder, archives, variant):
        for part in corpus.SPLITS:
            schema = [
                {"service_name": "inn", "slots": [{"name": k, "description": k.upper()} for k in ("day", "party")]}
            ]
            yield f"{part}/schema.json", json.dumps(schema).encode()
            schema[0]["service_name"] = "inn5"
            yield f"sgd_x/data/v5/{part}/schema.json", json.dumps(schema).encode()
            d = dialogue()
            for t in d["turns"]:
                t["utterance"] += part
            yield f"{part}/dialogues_001.json", json.dumps([d]).encode()

    monkeypatch.setattr(corpus, "source", src)
    monkeypatch.setattr(replay, "source", src)
    stats = corpus.run(tmp_path, tmp_path, [])
    assert stats["sft"]["n"] == 4
    rows = load(tmp_path / "test.jsonl")
    assert replay.evidence(tmp_path, [], rows) == {"test/one/2": {"day": "Friday"}}
    with pytest.raises(ValueError):
        corpus.schema_fields([{"service_name": "a"}], [{"service_name": "b"}], 5)
    with pytest.raises(ValueError):
        replay.evidence(tmp_path, [], [booking()])


def test_partitions_and_similarity():
    c = booking()
    train = replace(
        c,
        uid="train/a/2",
        service="diner",
        reply="Try Sunday instead.",
        fields=(replace(c.fields[0], value="Friday"), *c.fields[1:]),
    )
    colliding = replace(train, reply="FRIDAY works for all 3 of us")
    parts = corpus.partition({"test": [c], "dev": [replace(c, uid="dev/a/2")], "train": [train, colliding]})
    assert parts == {"test": [c], "dev": [], "train": [train]}
    assert protocol.holdout([train], [c]) == [c]
    with pytest.raises(ValueError):
        protocol.holdout([colliding], [c])
    with pytest.raises(ValueError):
        protocol.holdout([c], [c])
    foreign = replace(
        c, fields=tuple(replace(f, key="xyz" + str(i), value="xyz") for i, f in enumerate(c.fields)), reply="XYZ"
    )
    values = protocol.similarity([train], [train, foreign])
    assert protocol.select(values) == {c.uid}
    assert protocol.select({c.uid: dict.fromkeys(protocol.VIEWS, 0.7)}) == set()
    assert protocol.masked(c) == "@ works for all @ of us"
    assert normalize("CO-OP!") == "co op"


def test_counterfactual_changes_only_the_prior():
    c = booking()
    changes = {c.uid: {"day": "Friday"}}
    key, other = replay.contrasts(c, changes[c.uid])[0]
    assert key == "day" and other.reply == c.reply and other.fields[1:] == c.fields[1:]
    assert other.fields[0].value == "Friday" and not other.changed
    assert replay.challenge([c], changes) == [c, other]
    rows, counts = replay.matched_train([c], changes)
    assert counts["pairs"] == 1 and counts["yes"] == 1 and len(rows) == 3
    assert c.train(key) in rows and other.train(key) in rows
    assert not replay.appears("23", "3")
    assert not replay.contrasts(c, {"day": "Saturday"})
    assert not replay.contrasts(c, {"day": "3"})
    with pytest.raises(ValueError):
        replay.contrasts(c, {})
    with pytest.raises(ValueError):
        replay.matched_train([replace(c, fields=c.fields[:2])], changes)


def test_cheap_predictions_ignore_test_labels():
    c = booking()
    train = [c, replace(c, reply="Yes", uid="train/b/2", changed=())]
    alt = replace(c, changed=("party",))
    for method in (baseline.prior, baseline.logistic, baseline.nearest):
        prob = method(train, [c])
        assert prob == pytest.approx(method(train, [alt]))
        assert len(prob) == 3 and all(0 <= p <= 1 for p in prob)
        assert baseline.score(train, [c], prob)["counts"]["all"]["fields"] == 3
    assert baseline.as_answers([0.5])[0]["label"] == "Yes"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
