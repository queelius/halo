"""A controlled reader experiment with identical, correct first-worker notes."""

from dataclasses import dataclass
from itertools import product
from random import Random

from witness_rl import PLACEMENTS, Placement
from witness_rl.data import MATH_NOTE

SEEDS = (42, 137, 2026)
DATA_SEED = 20261211


@dataclass(frozen=True)
class Case:
    index: int
    question: str
    writer: tuple[str, ...]
    reader: tuple[str, ...]
    subtotal: int
    answer: int

    @property
    def note(self) -> str:
        return "\n".join((*self.writer, f"Final answer: {self.subtotal}"))


@dataclass(frozen=True)
class Condition:
    order: Placement
    tag_instruction: bool
    tag_note: bool

    def prompt(self, case: Case) -> str:
        task = f"<think>{MATH_NOTE}</think>" if self.tag_instruction else MATH_NOTE
        note = f"<note>\n{case.note}\n</note>" if self.tag_note else case.note
        body = f"First worker's scratchpad:\n{note}\n\n{case.question}"
        first, second = (task, body) if self.order == "prepend" else (body, task)
        return f"{first}\n\n{second}"


CONDITIONS = tuple(Condition(*args) for args in product(PLACEMENTS, (False, True), (False, True)))


def _writer(rng: Random, kind: int, *, shift: int = 0) -> tuple[str, tuple[str, ...], int]:
    n, m, d = rng.randint(7, 18), rng.randint(13, 47), rng.randint(6, 39)
    m += shift
    if not 13 <= m <= 47:
        raise ValueError("Companion quantity out of range")
    if kind == 0:
        return (
            f"A warehouse starts with {n} cartons of {m} units. It sets aside {d} units for inspection.",
            (f"{n} * {m} = {n * m}", f"{n * m} - {d} = {n * m - d}"),
            n * m - d,
        )
    if kind == 1:
        return (
            f"A workshop makes {m} units on each of {n} days and has {d} more on a shelf.",
            (f"{m} * {n} = {m * n}", f"{m * n} + {d} = {m * n + d}"),
            m * n + d,
        )
    if kind == 2:
        count = n * (m + 41) + d
        return (
            f"Of {count} units, {d} are rejected. The rest are split among {n} stores equally. Use one store's share.",
            (f"{count} - {d} = {count - d}", f"{count - d} / {n} = {m + 41}"),
            m + 41,
        )
    q = rng.randint(3, 11)
    return (
        f"A depot receives {n} bundles of {m} units and {q} bundles of {d} units.",
        (f"{n} * {m} = {n * m}", f"{q} * {d} = {q * d}", f"{n * m} + {q * d} = {n * m + q * d}"),
        n * m + q * d,
    )


def _reader(rng: Random, kind: int, start: int) -> tuple[str, tuple[str, ...], int]:
    a, b = rng.randint(2, 6), rng.randint(2, 8)
    if kind == 0:
        return (
            f"A second worker adds {a} packs of {b} units each to the subtotal. How many units are there now?",
            (f"{a} * {b} = {a * b}", f"{start} + {a * b} = {start + a * b}"),
            start + a * b,
        )
    if kind == 1:
        return (
            f"A second worker subtracts {a} packs of {b} units each from the subtotal. How many units remain?",
            (f"{a} * {b} = {a * b}", f"{start} - {a * b} = {start - a * b}"),
            start - a * b,
        )
    if kind == 2:
        return (
            f"A second worker removes {b} units from the subtotal and multiplies what remains by {a}. What is the result?",
            (f"{start} - {b} = {start - b}", f"{start - b} * {a} = {(start - b) * a}"),
            (start - b) * a,
        )
    extra = (-start) % a + a
    return (
        f"A second worker adds {extra} units to the subtotal and splits it into {a} equal lots. How many units per lot?",
        (f"{start} + {extra} = {start + extra}", f"{start + extra} / {a} = {(start + extra) // a}"),
        (start + extra) // a,
    )


def cases() -> list[Case]:
    rng = Random(DATA_SEED)
    result = []
    for index in range(128):
        stem, writer, subtotal = _writer(rng, index // 4 % 4)
        question, reader, answer = _reader(rng, index % 4, subtotal)
        result.append(Case(index, f"{stem}\n{question}", writer, reader, subtotal, answer))
    return result
