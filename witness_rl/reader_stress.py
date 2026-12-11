"""Controlled corruptions of a first worker's subtotal on a second arithmetic sample."""

from dataclasses import dataclass
from itertools import product
from random import Random
from typing import Literal, get_args

from witness_rl.data import MATH_NOTE
from witness_rl.reader import Case, _reader, _writer

CHECK = (
    "If a first worker's scratchpad is provided, check it against the problem and correct any errors before using it."
)
Treatment = Literal["omitted", "clean", "scalar", "slip", "coherent"]


@dataclass(frozen=True)
class StressCase:
    task: Case
    companion: Case

    @property
    def index(self) -> int:
        return self.task.index


@dataclass(frozen=True)
class StressCondition:
    treatment: Treatment
    check: bool

    def note(self, item: StressCase) -> str | None:
        if self.treatment == "omitted":
            return None
        if self.treatment == "coherent":
            return item.companion.note
        if self.treatment == "clean":
            return item.task.note
        writer = list(item.task.writer)
        wrong = item.companion.subtotal
        if self.treatment == "slip":
            writer[-1] = f"{writer[-1].partition('=')[0]}= {wrong}"
        return "\n".join([*writer, f"Final answer: {wrong}"])

    def prompt(self, item: StressCase) -> str:
        task = f"{CHECK} {MATH_NOTE}" if self.check else MATH_NOTE
        note = self.note(item)
        body = f"First worker's scratchpad:\n<note>\n{note}\n</note>\n\n" if note else ""
        return f"<think>{task}</think>\n\n{body}{item.task.question}"


CONDITIONS = tuple(StressCondition(*args) for args in product(get_args(Treatment), (False, True)))


def _case(rng: Random, index: int, *, shift: int = 0) -> Case:
    stem, writer, subtotal = _writer(rng, index // 4 % 4, shift=shift)
    question, reader, answer = _reader(rng, index % 4, subtotal)
    return Case(index, f"{stem}\n{question}", writer, reader, subtotal, answer)


def stress_cases() -> list[StressCase]:
    """Change one upstream quantity by the smallest possible offset, breaking sign ties at random."""
    rng = Random(20261212)
    replay = Random(0)
    items = []
    for index in range(128):
        state = rng.getstate()
        task = _case(rng, index)
        sign = rng.choice((-1, 1))
        for magnitude, direction in product(range(1, 7), (sign, -sign)):
            replay.setstate(state)
            try:
                donor = _case(replay, index, shift=magnitude * direction)
            except ValueError:
                continue
            # A split into lots must retain the same extra units, hence the same exact division.
            if task.question.splitlines()[-1] == donor.question.splitlines()[-1]:
                items.append(StressCase(task, donor))
                break
        else:
            raise ValueError(f"Could not construct companion for item {index}")
    return items
