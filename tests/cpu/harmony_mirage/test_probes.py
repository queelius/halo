from dataclasses import replace
from types import SimpleNamespace

import pytest

from harmony_mirage.families import SYSTEM_PROMPT
from harmony_mirage.probes.pool import RETRIES, Attempt, Charge, Policy, choose, prefix
from harmony_mirage.probes.probe_tasks import Task
from harmony_mirage.probes.prospective import variants
from harmony_mirage.probes.render import encode
from harmony_mirage.probes.report import index, paired
from harmony_mirage.probes.select import best, validate
from harmony_mirage.sandbox import Verdict, execute, score


def test_isolated_chooser_does_not_require_answer():
    script = "```python\nprint(-3)\n```"
    assert execute(script) == -3
    assert execute("no code") == Verdict("missing_code")
    assert score(script, 8).status == "wrong_answer"
    assert score(script, -3).exact


def test_fixed_budget_prefix_cut_before_decoding():
    response = {"tokens": [1] * 12, "finish": "stop", "prompt_tokens": 9}
    decoder = SimpleNamespace(generation=lambda ids, reason, logprobs: SimpleNamespace(content=(len(ids), reason)))
    assert prefix(response, "a", 10, decoder, lambda pair: pair).prediction == (10, "length")
    assert prefix(response, "a", 12, decoder, lambda pair: pair).prediction == (12, "stop")


@pytest.mark.parametrize(
    ("values", "winner", "attempts"),
    [
        ([1, 1, 3], 0, 2),
        ([1, 2, 2], 1, 3),
        ([1, 2, 1], 0, 3),
        ([1, 2, 3], 0, 3),
        ([None, 2, 3], 1, 3),
        ([None, None, None], None, 3),
    ],
)
def test_plurality_stops_on_agreement_and_charges_failures(values, winner, attempts):
    prompts = dict.fromkeys(RETRIES, 100)

    def fetch(name, _):
        value = values[RETRIES.index(name)]
        return Attempt(name, 100, 200, Verdict("missing_code") if value is None else value)

    policy = Policy(RETRIES)
    result = choose(policy, prompts, fetch)
    assert len(result.attempts) == attempts
    assert result.selected == winner
    scored = result.score(2)
    assert scored["correct"] == (winner is not None and values[winner] == 2)
    validate(scored, policy, prompts)
    scored["selected"] = 4
    with pytest.raises(ValueError, match="vote"):
        validate(scored, policy, prompts)


def test_charge_prompts_and_stop_early():
    prompts = dict.fromkeys(RETRIES, 60)
    requested = []

    def fetch(name, limit):
        requested.append(limit)
        return Attempt(name, 60, min(30, limit), Verdict("wrong_answer"))

    policy = Policy(RETRIES, 161, Charge.TOTAL)
    result = choose(policy, prompts, fetch)
    assert requested == [101, 11]
    validate(result.score(3), policy, prompts)
    with pytest.raises(ValueError, match="charge"):
        choose(policy, prompts, lambda name, c: Attempt(name, 60, c + 1, 1))
    assert not choose(Policy(RETRIES, 60, Charge.TOTAL), prompts, fetch).attempts


def test_selection_breaks_ties_by_cost():
    def entry(correct, output, total):
        return {"correct": correct, "generated_tokens": output, "total_tokens": total}

    summary = {
        "base": {"single/direct": entry(4, 300, 345)},
        "harmony": {"single/plan": entry(3, 300, 350), "single/standard": entry(3, 300, 345)},
        "self_code": {"single/plan": entry(3, 299, 420), "pool/generated/3072": entry(7, 300, 345)},
    }
    assert best(summary, base=True) == {"arm": "base", "policy": "single/direct"}
    assert best(summary) == {"arm": "self_code", "policy": "single/plan"}
    assert best(summary, pool=True) == {"arm": "self_code", "policy": "pool/generated/3072"}


def test_render_and_pairing():
    t = Task("standard", "toy", "q", SYSTEM_PROMPT, "Run a test.", "4")
    tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: text)
    prompts = list(variants(t))
    assert prompts[0] == t
    assert len({p.sample_seed for p in prompts}) == 1
    assert len({encode(p, tokenizer, "low") for p in prompts}) == 3
    assert "Reasoning: low" in encode(t, tokenizer, "low")
    assert "Reasoning: medium" in encode(t, tokenizer, "medium")
    with pytest.raises(ValueError):
        list(variants(replace(t, system="bad")))
    row = {
        "task_id": "q",
        "seed": 1,
        "panel": "standard",
        "family": "toy",
        "signature": "a",
        "budget": 10,
        "prompt_sha256": "a",
        "exact": True,
        "status": "pass",
    }
    assert paired(index([row]), index([row]))["delta_pp"] == 0
    with pytest.raises(ValueError, match="prompt"):
        paired(index([row]), index([row]), effort_changed=True)
    with pytest.raises(ValueError, match="Repeated"):
        index([row, row])


def test_replay_charges_the_supplied_header():
    from harmony_mirage.probes.channels import Condition, record  # noqa: PLC0415

    task = Task("control", "arc", "q", "instruction", "choose", "A", ("A", "B"))
    markers = {"final": [1, 2, 3], "analysis": [1, 4, 3]}
    decoder = SimpleNamespace(
        generation=lambda tokens, reason, prompt: SimpleNamespace(content="A", thinking_tokens=0)
    )
    natural = SimpleNamespace(token_ids=[1, 2, 3, 5], finish_reason="stop")
    forced = SimpleNamespace(token_ids=[5], finish_reason="stop")
    left = record(task, Condition("medium", None), [5, 7], natural, markers, decoder)
    right = record(task, Condition("medium", "final"), [5, 7], forced, markers, decoder)
    assert left["response_sha256"] == right["response_sha256"]
    assert right["completion_tokens"] == left["completion_tokens"] == 4
    assert right["prefill_tokens"] == 3 and right["sampled_tokens"] == 1
    assert right["exact"]
    forced.finish_reason = "length"
    with pytest.raises(ValueError, match="completion limit"):
        record(task, Condition("medium", "final"), [5, 7], forced, markers, decoder)


def test_fresh_functions_are_excluded_before_acceptance():
    from harmony_mirage.probes.prospective import draw  # noqa: PLC0415

    first, second = draw("nim_period_game", 2, set(), set())
    (changed,) = draw("nim_period_game", 1, {first[0].signature}, {second[1]})
    assert changed[1] not in {first[1], second[1]}
    assert changed[0].signature not in {first[0].signature, second[0].signature}


def test_mock_policies_choose_before_observing_answer():
    from harmony_mirage.probes.pool import evaluate  # noqa: PLC0415

    task = Task("standard", "toy", "id", "system", "prompt", "2")

    def generate(tokens, finish, prompt):
        return SimpleNamespace(content=f"```python\nprint({tokens[0]})\n```")

    decoder = SimpleNamespace(generation=generate)
    rows = {
        k: {"tokens": [v], "prompt_sha256": "a", "prompt_tokens": 2, "finish": "stop"}
        for k, v in zip(RETRIES, (1, 2, 2), strict=True)
    }
    first = evaluate(task, rows, decoder)["policies"]["pool/generated/3072"]
    second = evaluate(replace(task, answer="1"), rows, decoder)["policies"]["pool/generated/3072"]
    assert first["calls"] == second["calls"]
    assert first["selected"] == second["selected"] == 1
    assert first["correct"] and not second["correct"]


def test_logger_aliases_and_interaction_scale():
    from harmony_mirage.probes.report import interaction  # noqa: PLC0415

    pos = {"x": {"panel": "standard", "family": "toy", "exact": True}}
    neg = {"x": {"panel": "standard", "family": "toy", "exact": False}}
    value = interaction(neg, pos, pos, neg)
    assert value["delta_pp"] == -200
    assert value["task_bootstrap_95_pp"] == [-200, -200]


@pytest.mark.parametrize(
    ("answers", "expected"),
    [
        ((0, 1, 0, 1, 0, 1), (100, 0, 0)),
        ((0, 1, 0, 0, 1, 1), (0, 100, 0)),
        ((0, 1, 1, 1, 0, 0), (0, -100, 200)),
        ((1, 1, 0, 1, 0, 0), (50, -50, 0)),
    ],
)
def test_channel_decomposition_preserves_same_header_mismatch(answers, expected):
    from harmony_mirage.probes.channel_accounting import contrast  # noqa: PLC0415

    data = {}
    for (arm, channel), answer in zip(
        (("a", "auto"), ("b", "auto"), ("a", "final"), ("a", "analysis"), ("b", "final"), ("b", "analysis")),
        answers,
        strict=True,
    ):
        observed = ("final" if arm == "a" else "analysis") if channel == "auto" else channel
        row = {
            "seed": 2,
            "prompt_sha256": "p",
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "prefill_tokens": 0 if channel == "auto" else 3,
            "response_sha256": str(answer),
            "exact": bool(answer),
            "finish_reason": "stop",
            "observed_first": observed,
        }
        data[arm, "arc", "medium-" + channel] = {"example": row}
    result = contrast(data, "arc", "a", "b")
    terms = result["terms"]
    assert (
        tuple(terms[k]["delta_pp"] for k in ("header_choice", "conditional_response", "same_header_mismatch"))
        == expected
    )
    assert terms["total"]["delta_pp"] == sum(expected)
    assert result["cells"]["before_header_after"]["supplied_tokens"] == 3
    data["a", "arc", "medium-auto"]["example"]["observed_first"] = "other"
    excluded = contrast(data, "arc", "a", "b")
    assert excluded["excluded"] == 1 and not excluded["terms"]
    data["a", "arc", "medium-final"]["example"]["seed"] = 3
    with pytest.raises(ValueError, match="prompt mismatch"):
        contrast(data, "arc", "a", "b")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
