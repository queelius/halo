"""Reproduce the prepended held-outs with the original scorer, batching both stages separately."""

from collections.abc import Callable
from itertools import product

from witness_rl import LocalCheckpoint, identity
from witness_rl.data import format_prompt, format_writer_prompt, load_splits
from witness_rl.eval import SPLITS, _score, _summary
from witness_rl.reader import SEEDS

Batch = Callable[[list[tuple[str, int]]], list[tuple[str, int]]]
SAMPLING = {"temperature": 0.7, "top_p": 1.0, "top_k": -1, "max_tokens": 512}


def replicate(model: str | LocalCheckpoint, batch: Batch) -> dict:
    """Lookup by exact prompt and seed to keep the serial checker and writer-token accounting intact."""
    name, revision = identity(model)
    placement, data_seed = "prepend", 42
    data = load_splits(seed=data_seed)
    writers = [(format_writer_prompt(item, placement), seed) for item, seed in product(data["eval_two_stage"], SEEDS)]
    answers = dict(zip(writers, batch(writers), strict=True))
    readers = []
    for split in SPLITS:
        for item, seed in product(data[f"eval_{split}"], SEEDS):
            note = answers[format_writer_prompt(item, placement), seed][0] if split == "two_stage" else None
            readers.append((format_prompt(item, placement, note=note), seed))
    answers.update(zip(readers, batch(readers), strict=True))
    if len(answers) != len(writers) + len(readers):
        raise ValueError("Duplicate generation request")

    def lookup(prompt: str, seed: int) -> tuple[str, int]:
        return answers.pop((prompt, seed))

    by_split, items = {}, []
    for split in SPLITS:
        records = [
            _score(item, split, placement, seed, lookup) for item, seed in product(data[f"eval_{split}"], SEEDS)
        ]
        by_split[split] = _summary(records, cloze=split == "cloze")
        items.extend(records)
    if answers:
        raise ValueError("Unused generation requests")
    return {
        "model": name,
        "model_revision": revision,
        "placement": placement,
        "seeds": list(SEEDS),
        "data_seed": data_seed,
        "max_tokens": SAMPLING["max_tokens"],
        "temperature": SAMPLING["temperature"],
        "by_split": by_split,
        "items": items,
    }
