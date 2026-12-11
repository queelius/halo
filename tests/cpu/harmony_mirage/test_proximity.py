import random

import pytest

from harmony_mirage.proximity import Distance, digest, lex, masked, screen, summarize


def plain_distance(a, b):
    prior = list(range(len(a) + 1))
    for j, y in enumerate(b):
        nxt = [j + 1]
        for i, x in enumerate(a):
            nxt.append(min(prior[i] + (x != y), nxt[i] + 1, prior[i + 1] + 1))
        prior = nxt
    return prior[-1]


def test_myers_matches_dynamic_program_including_large_patterns():
    rng = random.Random(42)
    for n in (0, 1, 8, 32, 64, 100, 257):
        for m in (0, 1, n, n + 3, 63):
            a = rng.choices("abc", k=n)
            b = rng.choices("abcd", k=m)
            assert Distance(a)(b) == Distance(b)(a) == plain_distance(a, b)


def test_mask_and_distance_do_not_conflate_identical_with_renumbered():
    assert list(lex("4*X + n²  mod 10")) == ["4", "*", "x", "+", "n", "²", "mod", "10"]
    assert masked(lex("A=2")) == masked(lex("a = 30"))
    assert masked(lex("A=2")) != masked(lex("b=2"))
    questions = {"a": "n = 1", "b": "N = 300", "c": "New prompt"}
    rows = screen(["n=1"], questions)
    assert rows["a"]["edits"] == 0
    assert rows["b"]["edits"] == 1 and rows["b"]["same_mask"]
    assert rows["c"]["edits"] == 3 and not rows["c"]["same_mask"]
    samples = [
        {"task_id": uid, "family": uid, "split": "test", "seed": 0, "prompt_sha256": digest(t), "exact": False}
        for uid, t in questions.items()
    ]
    improved = [dict(r, exact=True) for r in samples]
    result = summarize(rows, samples, improved)
    assert result["masked_template"]["same"]["tasks"] == 2
    assert result["masked_template"]["different"]["trained_correct"] == 1
    assert result["different_by_more_than_percent"]["0"]["tasks"] == 2
    assert result["different_by_more_than_percent"]["50"]["tasks"] == 1
    assert result["omitting_family"]["c"]["delta_pp"] == 100
    rows["a"]["prompt_sha256"] = digest("different")
    with pytest.raises(ValueError, match="question"):
        summarize(rows, samples, improved)
    with pytest.raises(ValueError, match="evaluation panel"):
        summarize({}, samples, improved)
    with pytest.raises(ValueError, match="distinct"):
        screen(["foo", "foo"], questions)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
