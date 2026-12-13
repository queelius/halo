"""A record, a customer reply and an independently scored binary query for each field."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

BASE = "Qwen/Qwen3-0.6B"
REV = "c1899de289a04d12100db370d81485cdf75e47ca"
SYSTEM = (
    "The customer is replying to a confirmation. Does their reply ask to change the specified field "
    "of the current record? A correction to another field does not count. "
    "Answer Yes to change this field or No to keep it. Use one word."
)
CHOICES = ("Yes", "No")
EXAMPLES = (
    ('{"count":"3","day":"Monday"}', "Actually make that four.", "count", "How many seats", "Yes"),
    ('{"time":"10am","kind":"standard"}', "Can I upgrade to premium?", "time", "Time of visit", "No"),
    ('{"town":"Burley","party":"5"}', "Sounds good.", "town", "Town of the venue", "No"),
    ('{"address":"11 Ash St","day":"Tuesday"}', "Move it to Friday afternoon.", "day", "Delivery date", "Yes"),
)


def compact(item: Any) -> str:
    return json.dumps(item, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def fingerprint(item: Any) -> str:
    return hashlib.sha256(compact(item).encode()).hexdigest()


def normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def save(rows: Iterable[dict], file: Path) -> str:
    data = "".join(compact(r) + "\n" for r in rows).encode()
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Field:
    key: str
    value: str
    description: str
    alias: str
    paraphrase: str


@dataclass(frozen=True)
class Case:
    uid: str
    service: str
    reply: str
    fields: tuple[Field, ...]
    changed: tuple[str, ...]
    source: str

    @property
    def group(self) -> str:
        return self.uid.rsplit("/", 1)[0]

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(f.key for f in self.fields)

    def check(self) -> None:
        if not self.uid or not self.service or not self.reply.strip() or len(self.fields) < 2:
            raise ValueError("Missing input")
        if not all(isinstance(v, str) and v.strip() for f in self.fields for v in asdict(f).values()):
            raise ValueError("Empty field")
        if len(set(self.keys)) != len(self.fields) or len({f.alias for f in self.fields}) != len(self.fields):
            raise ValueError("Ambiguous schema")
        if tuple(sorted(set(self.changed))) != self.changed or not set(self.changed) < set(self.keys):
            raise ValueError("Expected a proper subset of unique field names")
        if any(t in compact(asdict(self)) for t in ("<|im_start|>", "<|im_end|>")):
            raise ValueError("Unexpected chat marker")

    def messages(self, key: str, *, variant: str = "main") -> list[dict[str, str]]:
        if variant not in {
            "main",
            "reverse",
            "blind",
            "examples",
            "renamed",
            "opaque",
            "anonymous",
            "useronly",
            "names",
        }:
            raise ValueError("Unknown variant")
        idx = self.keys.index(key)
        field = self.fields[idx]
        names = list(self.keys)
        if variant == "renamed":
            names = [f.alias for f in self.fields]
        if variant in ("opaque", "anonymous"):
            names = [f"item_{j + 1}" for j in range(len(self.fields))]
        desc = field.paraphrase if variant == "renamed" else field.description
        if variant in ("anonymous", "names"):
            desc = "No description"
        entries = [(names[j], f.value) for j, f in enumerate(self.fields)]
        if variant == "reverse":
            entries.reverse()
        record = compact(dict(entries)) if variant != "useronly" else "(withheld)"
        reply = "(withheld)" if variant == "blind" else self.reply

        def message(data: str, reply: str, k: str, d: str) -> dict[str, str]:
            return {"role": "user", "content": f"Current record: {data}\nCustomer: {reply}\nField: {k} ({d})"}

        turns = [{"role": "system", "content": SYSTEM}]
        if variant == "examples":
            for data, r, k, d, y in EXAMPLES:
                turns.extend((message(data, r, k, d), {"role": "assistant", "content": y}))
        turns.append(message(record, reply, names[idx], desc))
        return turns

    def train(self, key: str) -> dict:
        label = CHOICES[0] if key in self.changed else CHOICES[1]
        return {"messages": self.messages(key) + [{"role": "assistant", "content": label}]}


def load(file: Path) -> list[Case]:
    result = []
    for line in file.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        row["fields"] = tuple(Field(**f) for f in row["fields"])
        row["changed"] = tuple(row["changed"])
        case = Case(**row)
        case.check()
        result.append(case)
    if not result or len({c.uid for c in result}) != len(result):
        raise ValueError("Empty or repeated cases")
    return result
