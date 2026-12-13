"""Question pairing, votes, cross-prompt abstention and label sensitivity."""

import gzip
import itertools
import json
from dataclasses import asdict, replace
from hashlib import sha256

import pytest

from witness_rl.data import Item
from witness_rl.operations import operation_counts
from witness_rl.prompt_archive import ASSETS, CELLS, Case, Draw, encode_case, read
from witness_rl.prompt_panel import SEEDS, Candidate, Query, answer, encoded, key, prompts, questions, score
from witness_rl.prompt_study import cases, gate, paired, relabel, report, select, sign_flip

VALID = "2 * 3 = 6\n6 + 3 = 9\nFinal answer: 9"
PARTIAL = "Final answer: $9."
OTHER = "2 * 3 = 6\nFinal answer: 6"
WRONG = "3 * 2 = 7\nFinal answer: 9"


def sample_case():
    item = Item("gsm8k:test:150", "What is two times three plus three?", "9", "fixture")
    q = Query(item, key(item.question), True, operation_counts(["3*2=6", "3+6=9"], "9"))
    table = {
        (k, s): {"completion": v, "tokens": 5, "finish": "stop"}
        for k in CELLS
        for s, v in zip(SEEDS, [PARTIAL, OTHER, VALID], strict=True)
    }
    return q, encode_case(q, table)


def test_scoring_and_order():
    q, c = sample_case()
    assert len(prompts([q])) == 9
    assert encoded(prompts([q])) == encoded(prompts([q]))
    assert key("He ran 23.5 miles") == key("HE ran 99 miles")
    assert key("a1") != key("a2")
    assert answer("Final answer: 1,200") == 1200
    assert answer(r"**Answer:** \boxed{9}") == 9
    assert answer("Final answer: 9%") is None
    assert answer("1/0") is None
    with pytest.raises(ValueError, match="Repeated identity"):
        prompts([q, q])
    with pytest.raises(ValueError, match="exceeds"):
        Candidate.parse("2", 513)
    assert score(Candidate.parse(WRONG, 10), "9", q.reference).slips
    ds = c.cells[CELLS[0]]
    assert [d.number for d in ds] == [0, 1, 0] and ds[1].reaches_other and ds[2].operations
    assert select(ds) == {"first": 0, "majority": 0, "proof": 1, "joint": 2}
    assert select([replace(d, number=5 - d.number) for d in ds]) == select(ds)
    with pytest.raises(ValueError):
        select(ds[:2])
    missing = Draw(None, False, False, False, False, False, 10, False)
    assert select([missing, missing, ds[1]])["majority"] == 2
    assert gate(ds).calls == 1 and gate(ds).answer is None
    decision = gate([ds[1], ds[2], ds[1]])
    assert decision.calls == 2 and decision.answer is None and decision.cost == 10
    assert gate([ds[2], ds[0]]).answer == ds[2]
    assert gate([ds[1], ds[1]]).answer == ds[1]


def test_sensitivity_against_exhaustive_search():
    _, c = sample_case()
    d = c.cells["base_rules"]
    weights = {"base_rules": 1, "trained_rules": -1}
    data = [
        replace(c, cells={"base_rules": a, "trained_rules": b})
        for a, b in ((d, (d[2],) * 3), ((d[0],) * 3, (d[2],) * 3), ((d[1],) * 3, d))
    ]

    def outcome(keys):
        return sum(
            weights[k]
            for row, ans in zip(data, keys, strict=True)
            for k, ds in row.cells.items()
            for x in ds
            if x.checked and x.number == ans
        )

    r = relabel(data, weights)
    options = list(itertools.product((0, 1, 2), repeat=len(data)))
    assert r["original"] == outcome([0] * len(data))
    assert r["any_max"] == max(map(outcome, options))
    pools = [{0} | {d.number for ds in c.cells.values() for d in ds} for c in data]
    assert r["observed_max"] == max(outcome(x) for x in itertools.product(*pools))
    assert r["changes_to_zero"] == min(sum(y != 0 for y in x) for x in options if outcome(x) >= 0)
    assert sign_flip([1, 1, 1, 0]) == 0.25
    assert sign_flip([0, 0]) == 1
    assert paired([1, 1, 1], draws=10)["delta_pp"] == pytest.approx(100 / 3)
    with pytest.raises(ValueError):
        paired([])


def test_paired_logs_and_omissions():
    r = report(cases(), draws=50)
    assert r["primary"]["observations"] == 3507
    assert (r["primary"]["positive"], r["primary"]["negative"]) == (75, 299)
    assert r["sensitivity"]["change"]["observed_max"] == -303
    assert r["sensitivity"]["change"]["changes_to_zero"] == 167
    assert r["seed"] == {"42": -128, "137": -146, "2026": -159}
    assert r["transitions"]["original"]["already_exact"] == 526
    assert r["omissions"]["flagged"]["n"] == 1124
    assert r["gates"]["trained"]["example+original"]["other"] == 75
    assert r["arms"]["trained_example"]["selection"]["joint"]["verified"] == 978


@pytest.mark.parametrize("field,value", [("number", -1), ("tokens", 513), ("linked", 2), ("slip", True)])
def test_corrupt_draw(field, value):
    _, c = sample_case()
    row = asdict(c)
    row["cells"]["base_original"][2][field] = value
    with pytest.raises(ValueError):
        Case.parse(row)


def test_missing_or_truncated_input(tmp_path):
    _, c = sample_case()
    row = asdict(c)
    del row["cells"]["trained_example"]
    with pytest.raises(ValueError):
        Case.parse(row)
    path = tmp_path / "original"
    path.write_bytes(gzip.compress(b"[]"))
    with pytest.raises(ValueError):
        questions(path)
    with pytest.raises(ValueError):
        cases(path)


def test_order_and_provenance(tmp_path):
    request = {"id": "abc", "question": "q", "mode": "rules", "seed": 42}
    for side in ("base", "trained"):
        r = json.loads((ASSETS / (side + ".json")).read_text())
        raw = gzip.compress(b'{"id":"abc","finish":"stop"}\n')
        r["output_sha256"] = sha256(raw).hexdigest()
        (tmp_path / (side + ".jsonl.gz")).write_bytes(raw)
        (tmp_path / (side + ".json")).write_text(json.dumps(r))
    assert len(read(tmp_path, [request])["q"]) == 2
    with pytest.raises(ValueError, match="Wrong request"):
        read(tmp_path, [{**request, "id": "changed"}])
    (tmp_path / "trained.jsonl.gz").write_bytes(b"data")
    with pytest.raises(ValueError, match="Corrupt output"):
        read(tmp_path, [request])
    p = tmp_path / "trained.json"
    for field, change in (("engine", {}), ("side", "base"), ("versions", {})):
        p.write_text(json.dumps({**r, field: change}))
        with pytest.raises(ValueError):
            read(tmp_path, [request])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
