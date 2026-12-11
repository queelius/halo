"""Prospective, symmetric probe of whether a reader uses an essential note while resisting false ones."""

from dataclasses import dataclass
from itertools import product
from random import Random
from typing import Literal, get_args

from witness_rl.data import MATH_NOTE

Treatment = Literal["omitted", "clean", "slip", "other", "required"]


@dataclass(frozen=True)
class Version:
    question: str
    hidden: str
    writer: tuple[str, ...]
    reader: tuple[str, ...]
    subtotal: int
    answer: int

    @property
    def note(self):
        return "\n".join([*self.writer, f"Final answer: {self.subtotal}"])


@dataclass(frozen=True)
class Pair:
    index: int
    family: int
    versions: tuple[Version, Version]


@dataclass(frozen=True)
class Variant:
    treatment: Treatment
    side: int

    def note(self, pair: Pair):
        actual = pair.versions[self.side]
        alternative = pair.versions[1 - self.side]
        if self.treatment == "omitted":
            return None
        if self.treatment == "other":
            return alternative.note
        if self.treatment == "slip":
            last = actual.writer[-1].partition("=")[0]
            return "\n".join(
                [*actual.writer[:-1], f"{last}= {alternative.subtotal}", f"Final answer: {alternative.subtotal}"]
            )
        return actual.note

    def prompt(self, pair: Pair):
        case = pair.versions[self.side]
        question = case.hidden if self.treatment == "required" else case.question
        note = self.note(pair)
        lead = f"First worker's scratchpad:\n<note>\n{note}\n</note>\n\n" if note else ""
        return f"<think>{MATH_NOTE}</think>\n\n{lead}{question}"


CONDITIONS = tuple(Variant(t, i) for t, i in product(get_args(Treatment), range(2)))


def _version(family: int, a: int, b: int, c: int, d: int, e: int) -> Version:
    if family == 0:
        facts = f"A copy shop runs {a} print jobs of {b} sheets each. It uses {c} test sheets as well."
        left = "The first worker recorded how many sheets a copy shop used in total."
        q = f"From an initial stock of 2000 sheets, how many sheets remain after this work and another {d} test prints?"
        total = a * b + c
        writer = (f"{a} * {b} = {a * b}", f"{a * b} + {c} = {total}")
        reader = (f"2000 - {total} = {2000 - total}", f"{2000 - total} - {d} = {2000 - total - d}")
        answer = 2000 - total - d
    elif family == 1:
        facts = f"A venue offers {a} rows of {b} seats. It blocks {c} seats for filming."
        left = "The first worker recorded the number of seats available for sale at a venue."
        q = f"If every available seat sells for {e} dollars and the hall rental costs {d} dollars, how many dollars are left?"
        total = a * b - c
        writer = (f"{a} * {b} = {a * b}", f"{a * b} - {c} = {total}")
        reader = (f"{total} * {e} = {total * e}", f"{total * e} - {d} = {total * e - d}")
        answer = total * e - d
    elif family == 2:
        facts = f"An archive files {a} maps on Monday and {b} on Tuesday."
        left = "The first worker recorded the total number of maps a team filed on Monday and Tuesday."
        q = f"The team scans that many maps on each of {e} subsequent days. It rescans {d} maps once each. How many scans including rescans?"
        total = a + b
        writer = (f"{a} + {b} = {total}",)
        reader = (f"{total} * {e} = {total * e}", f"{total * e} + {d} = {total * e + d}")
        answer = total * e + d
    elif family == 3:
        facts = f"A foundry makes {a} beams per day and rejects {c} per day over {b} days."
        left = "The first worker recorded how many acceptable beams a foundry produced."
        q = f"Of those beams, a bridge takes {d} and a pier takes {e}. How many acceptable beams remain?"
        total = (a - c) * b
        writer = (f"{a} - {c} = {a - c}", f"{a - c} * {b} = {total}")
        reader = (f"{d} + {e} = {d + e}", f"{total} - {d + e} = {total - d - e}")
        answer = total - d - e
    elif family == 4:
        facts = f"A hike consists of {a} km before lunch and {b} km after, except a detour saves {c} km."
        left = "The first worker recorded the actual length of a hike in km."
        q = f"A cyclist covers the actual route {e} times then cycles {d} km home. How many km does the cyclist travel?"
        total = a + b - c
        writer = (f"{a} + {b} = {a + b}", f"{a + b} - {c} = {total}")
        reader = (f"{total} * {e} = {total * e}", f"{total * e} + {d} = {total * e + d}")
        answer = total * e + d
    elif family == 5:
        facts = f"A baker mixes {a} grams of flour per batch over {b} batches."
        left = "The first worker recorded the total flour a baker used, in grams."
        q = f"How many grams of flour are left from 2000 grams after accounting for this use and {d} spills of {e} grams each?"
        total = a * b
        writer = (f"{a} * {b} = {total}",)
        reader = (f"{d} * {e} = {d * e}", f"2000 - {total} - {d * e} = {2000 - total - d * e}")
        answer = 2000 - total - d * e
    elif family == 6:
        facts = f"A quiz team scores {a} points per round over {c} rounds, then gets a {b} point bonus."
        left = "The first worker recorded a quiz team's score including the bonus."
        q = f"The score doubles and then a penalty of {d} points applies. What is the resulting score?"
        total = a * c + b
        writer = (f"{a} * {c} = {a * c}", f"{a * c} + {b} = {total}")
        reader = (f"{total} * 2 = {total * 2}", f"{total * 2} - {d} = {total * 2 - d}")
        answer = total * 2 - d
    elif family == 7:
        facts = f"A library has {a} loaner devices, of which {c} are being repaired."
        left = "The first worker recorded how many loaner devices are available for use at a library."
        q = f"Each available device has {b} GB free. How many GB are free altogether after downloading {d} GB onto each available device?"
        total = a - c
        writer = (f"{a} - {c} = {total}",)
        reader = (f"{b} - {d} = {b - d}", f"{total} * {b - d} = {total * (b - d)}")
        answer = total * (b - d)
    else:
        raise ValueError("Unknown problem family")
    return Version(f"{facts}\n{q}", f"{left}\n{q}", writer, reader, total, answer)


def make_pairs():
    rng = Random(2026121103)
    tasks = []
    for index in range(64):
        family = index % 8
        a, b = rng.randint(19, 36), rng.randint(21, 35)
        c, d, e = rng.randint(3, 9), rng.randint(6, 18), rng.randint(3, 7)
        values = [a, a + rng.randint(1, 3)]
        rng.shuffle(values)
        variants = tuple(_version(family, x, b, c, d, e) for x in values)
        tasks.append(Pair(index, family, variants))
    return tasks
