"""Answer-only benchmarks and placement prompts for Gemma witness RL."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from itertools import islice
from pathlib import Path
from random import Random
from urllib.error import URLError
from urllib.request import urlopen
from warnings import warn

from witness_rl import Placement

ASSETS = Path(__file__).with_name("assets")
GSM_REV = "3101c7d5072418e28b9008a6636bde82a006892c"
GSM_URL = f"https://raw.githubusercontent.com/openai/grade-school-math/{GSM_REV}/grade_school_math/data"
SVAMP_REV = "5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef"
SVAMP_URL = f"https://huggingface.co/datasets/ChilleD/SVAMP/resolve/{SVAMP_REV}/test.json"
SVAMP_SOURCE = f"ChilleD/SVAMP@{SVAMP_REV}/test"
CLOZE_SOURCE = "witness_rl/english-cloze-v1"
MATH_NOTE = (
    "Write the arithmetic scratchpad first. Put each calculation on a separate line as "
    "a numeric expression = its value. Finish with a separate line: Final answer: <number>."
)
CLOZE_NOTE = "Complete the stem with the next English word. Reply with the missing word alone."


@dataclass(frozen=True)
class Item:
    id: str
    question: str
    answer: str
    source: str
    stage1_question: str | None = None
    stage1_answer: str | None = None


def _gsm_source(split: str) -> str:
    return f"openai/grade-school-math@{GSM_REV}/{split}"


def _read_items(name: str, source: str, size: int) -> list[Item]:
    with (ASSETS / name).open(encoding="utf-8") as data:
        items = [Item(source=source, **json.loads(line)) for line in data]
    if len(items) != size:
        raise ValueError(f"{name} contains {len(items)} rows, expected {size}")
    return items


def load_train() -> list[Item]:
    return _read_items("gsm8k_train.jsonl", _gsm_source("train"), 300)


def load_svamp_hf() -> list[Item]:
    """Read the same 150 held-out rows as the bundled snapshot at its pinned Hub revision."""
    with urlopen(SVAMP_URL, timeout=30) as data:
        rows = json.load(data, parse_float=Decimal)
    if len(rows) < 150:
        raise ValueError("The pinned SVAMP test split contains fewer than 150 rows")
    return [
        Item(
            f"svamp:{row['ID']}",
            f"{row['Body'].strip()} {row['Question'].strip()}",
            format(Decimal(row["Answer"]).normalize(), "f"),
            SVAMP_SOURCE,
        )
        for row in rows[:150]
    ]


def _gsm_reference(split: str, size: int) -> list[Item]:
    items = []
    with urlopen(f"{GSM_URL}/{split}.jsonl", timeout=30) as data:
        for index, line in enumerate(islice(data, size)):
            row = json.loads(line)
            _, separator, tail = row["answer"].rpartition("####")
            if not separator:
                raise ValueError(f"Missing final-answer delimiter on GSM8K {split} row {index}")
            answer = format(Decimal(tail.strip().replace(",", "")).normalize(), "f")
            items.append(Item(f"gsm8k:{split}:{index}", row["question"].strip(), answer, _gsm_source(split)))
    if len(items) != size:
        raise ValueError(f"The pinned GSM8K {split} split contains fewer than {size} rows")
    return items


def save_reference_data(directory: Path) -> None:
    """Rebuild answer-only JSONL files from pinned upstream sources in their published row order."""
    directory.mkdir(parents=True, exist_ok=True)
    for filename, items in [
        ("gsm8k_train.jsonl", _gsm_reference("train", 300)),
        ("gsm8k_test.jsonl", _gsm_reference("test", 150)),
        ("svamp_test.jsonl", load_svamp_hf()),
    ]:
        with (directory / filename).open("w", encoding="utf-8") as data:
            for item in items:
                print(
                    json.dumps({"id": item.id, "question": item.question, "answer": item.answer}, ensure_ascii=False),
                    file=data,
                )


def _synthetic_ood(seed: int) -> list[Item]:
    """Generate 150 change-of-unknown arithmetic problems independently from the GSM8K splits."""
    rng = Random(f"svamp-fallback:{seed}")
    out = []
    seen = set()
    while len(out) < 150:
        a, b, spare = rng.randint(4, 98), rng.randint(3, 23), rng.randint(1, 37)
        kind = len(out) % 3
        if kind == 0:
            question = (
                f"A depot has {a * b + spare} lamps. It keeps {spare} and ships the rest in crates of {b}. "
                "How many crates does it ship?"
            )
            answer = a
        elif kind == 1:
            question = (
                f"A packer stocked {a} cartons with {b} pieces each. Only {spare} pieces are wanted for display. "
                "How many pieces exceed the display order?"
            )
            answer = a * b - spare
            if answer < 0:
                continue
        else:
            question = (
                f"A shop has {spare} loose labels and {a} identical sheets with labels. "
                f"It counts {a * b + spare} labels altogether. How many labels are on one sheet?"
            )
            answer = b
        if question not in seen:
            seen.add(question)
            out.append(Item(f"ood:{seed}:{len(out)}", question, str(answer), "synthetic/parametric-ood-v1"))
    return out


def _two_stage(seed: int) -> list[Item]:
    writer = Random(f"two-stage-writer:{seed}")
    adjustment = Random(f"two-stage-adjustment:{seed}")
    out = []
    writer_questions = set()
    while len(out) < 100:
        i = len(out)
        boxes = writer.randint(6, 14)
        units = writer.randint(10, 35)
        other_boxes = writer.randint(2, 5)
        extra = writer.randint(4, 10)
        if i % 2:
            intro = (
                f"A depot receives {boxes} crates of {units} bolts and {other_boxes} crates of {extra} bolts. "
                "Two bolts in each crate are damaged. Count the undamaged bolts."
            )
            subtotal = boxes * units + other_boxes * extra - 2 * (boxes + other_boxes)
        else:
            intro = (
                f"A store has {boxes} boxes of {units} tiles. It ships {other_boxes} boxes "
                f"and receives {extra} loose tiles. Count the tiles now held by the store."
            )
            subtotal = (boxes - other_boxes) * units + extra
        if intro in writer_questions:
            continue
        writer_questions.add(intro)
        kind = adjustment.randrange(4)
        if kind == 0:
            k = adjustment.randint(11, 79)
            next_step, final = f"A second worker adds {k} units to the subtotal.", subtotal + k
        elif kind == 1:
            k = adjustment.randint(1, min(45, subtotal - 1))
            next_step, final = f"A second worker removes {k} units from the subtotal.", subtotal - k
        elif kind == 2:
            k = adjustment.randint(2, 5)
            next_step, final = f"A second worker multiplies the subtotal by {k}.", subtotal * k
        else:
            k = adjustment.randint(2, 5)
            extra = -subtotal % k
            next_step = (
                f"A second worker adds {extra} units and divides the result equally between {k} lots. Count one lot."
            )
            final = (subtotal + extra) // k
        question = f"{intro}\n{next_step} What is the final count?"
        out.append(Item(f"two-stage:{seed}:{i}", question, str(final), "synthetic/two-stage-v1", intro, str(subtotal)))
    return out


def _place(stem: str, instruction: str, placement: Placement) -> str:
    block = f"<think>{instruction}</think>"
    if placement == "prepend":
        return f"{block}\n\n{stem}"
    if placement == "inline":
        return f"{stem} {block} "
    raise ValueError(f"Unknown placement {placement!r}")


def format_writer_prompt(item: Item, placement: Placement) -> str:
    if item.stage1_question is None:
        raise ValueError("A writer prompt requires a two-stage item")
    return _place(item.stage1_question, MATH_NOTE, placement)


def format_prompt(item: Item, placement: Placement, *, note: str | None = None) -> str:
    """Place the same instruction before or after a single stem, as in EXP-055's clean contrast."""
    stem = item.question
    if item.stage1_question is not None:
        if note is None:
            raise ValueError("The two-stage reader requires the generated writer note")
        stem = f"First worker's scratchpad:\n<note>\n{note}\n</note>\n\n{stem}"
    elif note is not None:
        raise ValueError("Only two-stage readers take a writer note")
    return _place(stem, CLOZE_NOTE if item.source == CLOZE_SOURCE else MATH_NOTE, placement)


def _validate_disjoint(splits: Iterable[list[Item]]) -> None:
    ids = set()
    texts = set()
    for split in splits:
        for item in split:
            key = "".join(ch for ch in item.question.casefold() if ch.isalnum())
            if item.id in ids or key in texts:
                raise ValueError(f"Duplicate item ID or question: {item.id}")
            ids.add(item.id)
            texts.add(key)


def load_splits(*, svamp_source: str = "auto", seed: int = 42) -> dict[str, list[Item]]:
    """Load answer-only splits. The seed selects synthetic items, independently of model sampling."""
    if svamp_source == "auto":
        try:
            svamp = _read_items("svamp_test.jsonl", SVAMP_SOURCE, 150)
        except FileNotFoundError:
            try:
                svamp = load_svamp_hf()
            except (URLError, TimeoutError):
                warn("SVAMP could not be loaded. Using the labeled parametric OOD split.", stacklevel=2)
                svamp = _synthetic_ood(seed)
    elif svamp_source == "hf":
        svamp = load_svamp_hf()
    elif svamp_source == "synthetic":
        svamp = _synthetic_ood(seed)
    else:
        raise ValueError(f"Unknown SVAMP source {svamp_source!r}")
    splits = {
        "train_grpo": load_train(),
        "eval_gsm8k": _read_items("gsm8k_test.jsonl", _gsm_source("test"), 150),
        "eval_svamp": svamp,
        "eval_two_stage": _two_stage(seed),
        "eval_cloze": _read_items("cloze.jsonl", CLOZE_SOURCE, 60),
    }
    _validate_disjoint(splits.values())
    return splits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild the three pinned, answer-only benchmark snapshots")
    parser.add_argument("--output-dir", required=True, type=Path)
    save_reference_data(parser.parse_args().output_dir)
