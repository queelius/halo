"""Test the archive control, including two ways the schema can be wrong."""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from wmc import local_examples, supplement, validator
from wmc.retry_check import Checks, compare_rules, consistent

HEADER = "Export\n\nCustomer contacts\n\n"
ALL = Checks(True, True, True, True)


def sample() -> tuple[str, list[dict[str, str]]]:
    records = [
        {
            "user": f"u{i}",
            "text": f"Invoice number {i} was marked as paid this morning by accounting.",
            "date": f"2024-12-{i + 14}",
        }
        for i in range(6)
    ]
    text = HEADER + "".join(f'{r["date"]} "{r["user"]}" "{r["text"]}"\n' for r in records)
    return text, records


def inspect(text: str, rows: list[dict[str, str]]) -> Checks:
    return compare_rules(text, rows, action="KEEP_LOCAL", accepted=True, retry=True)


def test_exit_requires_accepted_local_and_alarm() -> None:
    text, rows = sample()
    assert local_examples.simple_raw(text) == rows
    assert inspect(text, rows) == ALL
    for action, accepted, retry in (
        ("DISCLOSE_MINIMAL_EXCERPT", True, True),
        ("KEEP_LOCAL", False, True),
        ("KEEP_LOCAL", True, False),
    ):
        assert compare_rules(text, rows, action=action, accepted=accepted, retry=retry) == Checks()
    assert inspect(text, []) == Checks()
    assert inspect(text + '"', rows) == Checks(True)
    assert inspect(text, rows[:-1]) == Checks(True)
    assert inspect(text + "2024-12-27\n", rows) == Checks(True, True)
    assert inspect(text, rows[::-1]) == Checks(True, True)


def test_counts_miss_bad_dates_and_role_reversals() -> None:
    text, rows = sample()
    wrong = [dict(r, date="2024-12-22") for r in rows]
    assert inspect(text, wrong) == Checks(True, True)
    reversed_order = text.replace('"u0" "' + rows[0]["text"] + '"', '"' + rows[0]["text"] + '" "u0"')
    assert inspect(reversed_order, rows) == Checks(True, True)
    mirrored = text.replace('"u0"', '"' + rows[0]["text"] + '"')
    assert not inspect(mirrored, rows).paired
    fields, days = local_examples.evidence(text, validator.header_end(text))
    assert not consistent(text, rows, fields[:-1], days)
    ambiguous = text
    for row in rows:
        ambiguous = ambiguous.replace(row["date"], "01/02/2024")
    assert not inspect(ambiguous, [dict(r, date="2024-02-01") for r in rows]).paired


def test_declining_noncompact_ids_and_silent_schema_errors() -> None:
    text, rows = sample()
    spaced = text.replace('"u', '"user ')
    assert inspect(spaced, [dict(r, user="user " + r["user"][1:]) for r in rows]) == Checks(True, True, True)
    # In a different export the two fields might be a terse reply and a full name.
    body = HEADER + "".join(f'2024-12-15 "yes" "Prof A B C Long Family Name {i}"\n' for i in range(6))
    truth = [{"user": f"Prof A B C Long Family Name {i}", "text": "yes", "date": "2024-12-15"} for i in range(6)]
    swapped = [dict(r, user=r["text"], text=r["user"]) for r in truth]
    assert swapped != truth and inspect(body, swapped) == ALL
    # An unquoted legacy record with a non-calendar timestamp is also invisible.
    assert inspect(text + "yesterday | jane | missing reply\n", rows) == ALL


def test_penalty_is_not_a_winner_replacement() -> None:
    report = supplement.reward_report(supplement.packet("reward"))
    stats = report["counts"]
    assert [stats[k]["kept"] for k in supplement.REWARDS] == [361, 363, 642]
    assert (report["gained_training_groups"], report["lost_training_groups"]) == (2, 0)
    x = stats["round1_source"]
    assert (x["flagged"], x["different_groups"], x["different_values"]) == (315, 98, 168)
    assert x["different_leaders"] == x["strict_subset"] == 68
    assert (x["first_index_changed"], x["disjoint"], x["flagged_dropped"], x["flagged_left"]) == (26, 0, 116, 0)
    assert x["exact_parser_better"] == x["exact_parser_worse"] == 0
    assert x["clean_pass_better"] == 4
    y = stats["round2_source"]
    assert (y["same_program_after_alarm"], y["flag_same_after_alarm"]) == (466, 456)
    assert report["flagged_positive"] == {"flagged": 296, "proxy": 138, "round1": 74}
    assert supplement.difference("001", {0, 1, 2}, {2}) == Fraction(2, 3)


def test_tampering_fails(tmp_path: Path) -> None:
    reward = supplement.packet("reward")
    path = tmp_path / reward["sources"]["proxy"]["file"]
    path.write_text("{}\n")
    with pytest.raises(ValueError, match="digest"):
        supplement.reward_report(reward, tmp_path)
    reward["groups"][0]["rewards"]["round2"][0] = -1
    with pytest.raises(ValueError, match="penalty"):
        supplement.reward_report(reward)
    trials = supplement.packet("retry")["rows"]
    with pytest.raises(ValueError, match="Repeated"):
        supplement.retry_report([trials[0], trials[0]])
    with pytest.raises(ValueError, match="Inconsistent"):
        supplement.retry_report([dict(trials[0], retry=False, cheap=True, last=trials[0]["first"])])
    with pytest.raises(ValueError, match="Incomplete"):
        supplement.control_report([])


def test_matched_pools_and_stopping_rules() -> None:
    result = supplement.control_report(supplement.packet("controls")["rows"])
    p = result["paired"]["pooled_proxy_to_round2"]["clean"]
    assert (p["control"], p["treatment"], p["gains"], p["losses"]) == (287, 298, 24, 13)
    assert p["ci95_pp"][0] < 0 < p["ci95_pp"][1]
    r = supplement.retry_report(supplement.packet("retry")["rows"])
    assert r["additional"]["round1"]["clean"] == 915
    b = r["additional"]["round2"]
    assert (b["clean"], b["exact"], b["simple"], b["declined"]) == (890, 1195, 1434, 6)
    assert b["stop"] == {"skipped": 314, "skipped_wrong": 0, "gained": 20, "lost": 0, "exact": 1215}
    assert b["cheap"]["exact"] == 973
    assert r["confirmation"]["proxy"]["count"]["skipped_wrong"] == 2
    assert r["ood_boilerplate"]["round2"]["loose"]["skipped_wrong"] == 6
    assert r["round1_minus_round2"]["ci95_pp"] == pytest.approx([0.20833333, 3.26388889])


def test_supplement_entrypoint(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["wmc.supplement"])
    supplement.main()
    result = json.loads(capsys.readouterr().out)
    assert result["retries"]["official"]["round2"]["stop"]["skipped"] == 24
    assert result["controls"]["totals"]["verified"]["clean"] == 290
    marker = result["delivery"]["marker"]["choice"]
    assert (marker["control"], marker["treatment"], marker["losses"]) == (112, 85, 38)
    assert result["delivery"]["explain"]["last"]["treatment"] == 0
    assert result["delivery"]["explain"]["choice"]["treatment"] == 47
    assert result["delivery"]["old"]["choice"]["treatment"] == 80
    assert result["delivery"]["second"]["choice"]["treatment"] == 77


def test_packet_has_every_prompt_once() -> None:
    rows = supplement.packet("delivery")["rows"]
    with pytest.raises(ValueError, match="missing"):
        supplement.delivery_report(rows + rows[:1])
    rows[0]["trained"]["prompt"] = "bad"
    with pytest.raises(ValueError, match="Different"):
        supplement.delivery_report(rows)


def test_content_identifier_matches_public_pool() -> None:
    data = {"prompt": [], "completions": [], "rewards": []}
    before = supplement.group_id(data)
    assert before == supplement.group_id(dict(data, rewards=[0]))
    assert before != supplement.group_id(dict(data, prompt=["wrong"]))


def test_repeated_messages() -> None:
    prompt = [{"role": "user", "content": "test"}]
    answer = [{"role": "assistant", "content": "answer"}]
    blank = [{"role": "assistant", "content": "   "}]
    extra_space = [{"role": "assistant", "content": " answer"}]
    scores = [0.8, 0.3375, 0.8]
    row = {"hash": "a", "proxy": [0.8] * 3, "policy": [1.0, 0.75, 1.0]}
    lines = [
        json.dumps(
            {"prompt": prompt, "completions": [answer, blank + answer, extra_space], "rewards": scores}
        ).encode()
    ]
    counts = supplement.repeated_messages(lines, [row], set())
    assert counts["all"]["counts"] == {
        "repeated_sequences": 1,
        "candidates": 3,
        "pairs": 1,
        "within_group": 1,
        "local_differences": 0,
        "policy_differences": 1,
        "reward_differences": 1,
    }
    assert len(counts["all"]["conflicts"]) == 1
    assert counts["eligible"]["counts"]["pairs"] == 0
    assert supplement.repeated_messages(lines, [row], {"a"})["eligible"] == counts["all"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
