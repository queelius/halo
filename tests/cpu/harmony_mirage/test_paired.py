"""Small exhaustive references for task-level inference."""

import gzip
import itertools
import json
from fractions import Fraction

import pytest

from harmony_mirage.paired import TaskPair, compare, main, pairs, randomization, syntax_breakdown


def _row(task, seed, exact):
    return {
        "split": "holdout",
        "family": "test",
        "task_id": task,
        "prompt_sha256": f"hash-{task}",
        "seed": seed,
        "exact": exact,
    }


@pytest.mark.parametrize("deltas", [[-1, -2, 2, 0, 3], [0, 0], [1, 1, 1, 1], [-3, 2, -1, -1]])
def test_sign_flip_matches_all_swaps(deltas):
    swaps = itertools.product(*[(d, -d) for d in deltas])
    hits = sum(abs(sum(values)) >= abs(sum(deltas)) for values in swaps)
    assert randomization(deltas) == float(Fraction(hits, 2 ** len(deltas)))


def test_bootstrap_holds_family_counts_fixed():
    a = [TaskPair("holdout", "A", str(i), 3, 0, d) for i, d in enumerate([0, 1, 2, 3])]
    b = [TaskPair("holdout", "B", str(i + 4), 3, d, 0) for i, d in enumerate([1, 2])]
    sums = sorted(
        sum(t.delta for t in (*x, *y))
        for x in itertools.product(a, repeat=len(a))
        for y in itertools.product(b, repeat=len(b))
    )
    indices = [(k * len(sums) - 1) // 40 for k in (1, 39)]
    actual = compare(a + b)
    assert actual["task_bootstrap_95_pp"] == [100 * sums[i] / 18 for i in indices]
    assert actual["solved_at_least_once"]["baseline"] == 2
    assert actual["solved_at_least_once"]["trained"] == 3
    assert actual["more_correct"] == 3 and actual["less_correct"] == 2
    with pytest.raises(ValueError, match="positive draw count"):
        compare([])


def test_aligns_tasks_before_pairing_and_catches_unequal_panels():
    a = [_row(i, seed, False) for i in (1, 2) for seed in (10, 20, 30)]
    b = [dict(r, exact=True) for r in reversed(a)]
    report = compare(pairs(a, b))
    assert report["paired_task_p"] == 0.5
    assert report["trained_correct"] == report["draws"] == 6
    assert report["tasks"] == 2
    for bad, reason in [
        (a[1:], "same nonempty"),
        (a + a[:1], "Repeated"),
        ([dict(a[0], prompt_sha256="unpaired"), *a[1:]], "prompt_sha256"),
        ([dict(a[0], exact=1), *a[1:]], "Nonbinary"),
    ]:
        with pytest.raises(ValueError, match=reason):
            pairs(bad, b)
    with pytest.raises(ValueError, match="seed panel"):
        pairs(a[:-1], a[:-1])


def test_cli_verifies_decoding_conditions(tmp_path, capsys):
    control, trained = tmp_path / "base.json", tmp_path / "self.json"
    settings = {"temperature": 0.7, "top_p": 0.95, "max_tokens": 3072, "max_model_len": 6144}
    control.write_text(json.dumps({**settings, "samples": [_row(1, 2, False)]}))
    trained.write_text(json.dumps({**settings, "samples": [_row(1, 2, True)]}))
    main([str(control), str(trained)])
    result = json.loads(capsys.readouterr().out)
    assert result["overall"] == result["split"]["holdout"] == result["family"]["test"]
    assert result["overall"]["delta_pp"] == 100
    trained.write_text(json.dumps({**settings, "max_tokens": 1000}))
    with pytest.raises(ValueError, match="max_tokens"):
        main([str(control), str(trained)])


def test_compressed_evidence(tmp_path, capsys):
    paths = []
    for i in (0, 1):
        data = {"temperature": 0.7, "top_p": 0.95, "max_tokens": 3072, "max_model_len": 6144}
        data["samples"] = [dict(_row(1, 2, bool(i)), completion_tokens=1 + i, finish_reason="stop")]
        path = tmp_path / f"{i}.json.gz"
        path.write_bytes(gzip.compress(json.dumps(data).encode()))
        paths.append(str(path))
    main(paths)
    result = json.loads(capsys.readouterr().out)
    assert result["overall"]["delta_pp"] == 100
    assert result["usage"]["trained"]["mean_generated"] == 2


def test_syntax_breakdown_uses_paired_seed_keys():
    left = [dict(_row(1, i, bool(i)), syntax_ok=bool(i)) for i in range(2)]
    right = [dict(_row(1, i, not i), syntax_ok=True) for i in (1, 0)]
    result = syntax_breakdown(left, right)
    assert [(r["draws"], r["baseline_correct"], r["trained_correct"]) for r in result] == [(1, 0, 1), (1, 1, 0)]
    assert [r["baseline_syntax_ok"] for r in result] == [False, True]
    right[1]["syntax_ok"] = False
    with pytest.raises(ValueError, match="Inconsistent syntax"):
        syntax_breakdown(left, right)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
