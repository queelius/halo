import hashlib
import random
from dataclasses import replace

import pytest

from harmony_mirage import families
from harmony_mirage.independent_oracle import extrapolate, hyperbola, solve
from harmony_mirage.separation import canonical_period, key, screen, verify_task, wins


@pytest.mark.parametrize("family", families.ALL_FAMILIES)
def test_oracles_agree_on_generator_draws(family):
    sampler = families._samplers[family]
    rng = random.Random(31)
    for index in range(2):
        instance = sampler(rng, index)
        for n in (1, 97, instance.target_n):
            assert solve(family, n, instance.params) == instance.solver(n, **instance.params)


def test_canonical_forms():
    assert canonical_period(12, [1, 4, 7, 10]) == (3, [1])
    assert canonical_period(12, []) == (1, [])
    assert wins([1, 3], False) == wins([1], False)
    assert wins([1, 3], True) != wins([1], False)
    a = {"congruences": [[1, 0, 6]], "exclusions": []}
    b = {"congruences": [[1, 0, 2], [1, 0, 3]], "exclusions": []}
    assert key(("modular_diophantine", a)) == key(("modular_diophantine", b))
    b["exclusions"].append([0, 5])
    assert key(("modular_diophantine", a)) != key(("modular_diophantine", b))


def test_independent_prefix_validation():
    assert extrapolate([0] * 64, 10**12) == 0
    assert extrapolate([1] * 64, 10**12) == 1
    with pytest.raises(ValueError, match="validation"):
        extrapolate([1] * 63 + [2], 10**6)
    with pytest.raises(ValueError, match="Too few"):
        extrapolate([0] * 63, 5)
    for n in range(1, 90):
        assert hyperbola(n, 7, 5) == sum((7 + 5 * x) * (n // x) for x in range(1, n + 1))


def test_equivalent_semantics_with_distinct_inputs():
    def make(uid, moves, misere, n):
        name = "nim_period_game"
        meta = {"moves": moves, "misere": misere}
        prompt = f"{moves}, {misere}, {n}"
        return families.ClosureProblem(uid, name, prompt, solve(name, n, meta), None, n, meta)

    training = make("train", [1], False, 4)
    matched = make("alias", [1, 3], False, 7)
    fresh = make("fresh", [1, 3], True, 11)
    with pytest.raises(ValueError, match="disagrees"):
        verify_task(replace(fresh, answer=-1))
    groups = {"train": [training], "eval_id": [matched, fresh]}
    signatures = {t.task_id: verify_task(t) for tasks in groups.values() for t in tasks}

    def records(correct):
        return [
            {
                "split": "eval_id",
                "family": t.family,
                "task_id": t.task_id,
                "prompt_sha256": hashlib.sha256(t.prompt.encode()).hexdigest(),
                "seed": 42,
                "exact": correct and t == matched,
            }
            for t in groups["eval_id"]
        ]

    reports = [records(False), records(True)]
    result = screen(groups, signatures, reports, {training.prompt})
    assert result["test_to_training"] == {"alias": ["train"]}
    assert result["all"]["delta_pp"] == 50
    assert result["without_equivalents"]["delta_pp"] == 0
    with pytest.raises(ValueError, match="Unexpected"):
        screen(groups, signatures, reports, {"bad"})
    reports[0][0]["prompt_sha256"] = "bad"
    with pytest.raises(ValueError, match="Changed evaluation prompt"):
        screen(groups, signatures, reports, None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
