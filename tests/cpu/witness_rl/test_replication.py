"""The batched replication must score the same writer and reader calls as the serial evaluator."""

from itertools import product

import pytest

from witness_rl import MODEL_ID, MODEL_REVISION, replication
from witness_rl.data import Item, format_prompt, format_writer_prompt
from witness_rl.eval import SPLITS, _score
from witness_rl.reader import SEEDS


def test_replication_pairs_the_correct_generated_writer_and_seed(monkeypatch):
    items = {s: Item(s, f"task {s}", "2", "source") for s in SPLITS}
    writer = Item("t", "task two", "2", "source", "task one", "1")
    items["two_stage"] = writer
    monkeypatch.setattr(replication, "load_splits", lambda seed: {f"eval_{s}": [item] for s, item in items.items()})
    seen = []

    def generate(prompt, seed):
        if prompt == format_writer_prompt(writer, "prepend"):
            return (f"trace {seed}\n2 - 1 = 1\nFinal answer: 1", 5)
        if "task two" in prompt:
            assert f"trace {seed}\n" in prompt
        return "1 + 1 = 2\nFinal answer: 2", 7

    def batch(pairs):
        seen.append(pairs)
        return [generate(*pair) for pair in pairs]

    report = replication.replicate(MODEL_ID, batch)
    assert report["model_revision"] == MODEL_REVISION
    assert len(seen) == 2 and len(seen[0]) == len(SEEDS) and len(seen[1]) == len(SEEDS) * len(SPLITS)
    assert seen[1][0] == (format_prompt(items["gsm8k"], "prepend"), SEEDS[0])
    assert report["items"] == [_score(items[s], s, "prepend", seed, generate) for s, seed in product(SPLITS, SEEDS)]
    assert report["by_split"]["two_stage"]["avg_tokens"] == 12
    with pytest.raises(ValueError):
        replication.replicate(MODEL_ID, lambda x: [])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
