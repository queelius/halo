"""Save numeric answer identities and score flags without retaining generated prose."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import Any

from witness_rl import CHECKPOINT_ID, MODEL_ID, PINNED_REVISIONS
from witness_rl.ast_witness import numeric_value
from witness_rl.prompt_panel import (
    ENGINE,
    NOTES,
    REQUESTS,
    SAMPLING,
    SEEDS,
    TEMPLATE_DIGEST,
    TOKEN_DIGEST,
    Candidate,
    Query,
    registered,
    score,
)

ASSETS = Path(__file__).with_name("artifacts") / "prompts"
SIDES = {"base": MODEL_ID, "trained": CHECKPOINT_ID}
CELLS = tuple(f"{side}_{mode}" for side in SIDES for mode in NOTES)
Record = dict[str, Any]


@dataclass(frozen=True)
class Draw:
    number: int | None
    checked: bool
    linked: bool
    operations: bool
    slip: bool
    reaches_other: bool
    tokens: int
    capped: bool

    @property
    def exact(self) -> bool:
        return self.number == 0

    @property
    def verified(self) -> bool:
        return self.exact and self.checked

    @property
    def supported_wrong(self) -> bool:
        return self.number is not None and self.number != 0 and self.checked


@dataclass(frozen=True)
class Case:
    index: int
    unit: str
    annotated: bool
    cells: dict[str, tuple[Draw, ...]]

    @classmethod
    def parse(cls, row: Record) -> Case:
        cells = {k: tuple(Draw(**x) for x in v) for k, v in row["cells"].items()}
        if tuple(cells) != CELLS or any(len(ds) != len(SEEDS) for ds in cells.values()):
            raise ValueError("Incomplete pairing")
        for draws in cells.values():
            for d in draws:
                if d.number is not None and (type(d.number) is not int or d.number < 0):
                    raise ValueError("Bad number identity")
                if type(d.tokens) is not int or not 0 <= d.tokens <= SAMPLING["max_tokens"]:
                    raise ValueError("Bad token count")
                if any(type(v) is not bool for k, v in asdict(d).items() if k not in ("number", "tokens")):
                    raise ValueError("Expected score flags")
                if (
                    (d.linked and (not d.checked or d.number is None))
                    or (d.slip and d.checked)
                    or (d.operations and (not d.verified or not row["annotated"]))
                    or (d.reaches_other and not d.supported_wrong)
                ):
                    raise ValueError("Inconsistent score flags")
        return cls(row["index"], row["unit"], row["annotated"], cells)


def encode_case(q: Query, rows: dict[tuple[str, int], Record]) -> Case:
    # Zero denotes the official answer. Equality among all other numeric answers is preserved.
    numbers: dict[Fraction, int] = {numeric_value(q.item.answer): 0}
    cells = {}
    for cell in CELLS:
        draws = []
        for seed in SEEDS:
            x = rows[cell, seed]
            c = Candidate.parse(x["completion"], x["tokens"])
            outcome = score(c, q.item.answer, q.reference)
            num = None if c.number is None else numbers.setdefault(c.number, len(numbers))
            draws.append(
                Draw(
                    num,
                    c.check,
                    c.linked,
                    outcome.spec,
                    c.slip,
                    outcome.reaches_wrong,
                    c.tokens,
                    x["finish"] == "length",
                )
            )
        cells[cell] = tuple(draws)
    return Case(int(q.item.id.rsplit(":", 1)[1]), q.template, q.reference is not None, cells)


def read(root: Path, requests: list[Record]) -> dict[str, dict[tuple[str, int], Record]]:
    answers = {x["question"]: {} for x in requests}
    common = None
    for side, repo in SIDES.items():
        info = json.loads((root / (side + ".json")).read_bytes())
        if (info["side"], info["source"]["repo"], info["source"]["rev"]) != (side, repo, PINNED_REVISIONS[repo]):
            raise ValueError("Wrong checkpoint")
        for k, v in (
            ("template_sha256", TEMPLATE_DIGEST),
            ("request_sha256", REQUESTS),
            ("tokens_sha256", TOKEN_DIGEST),
            ("sampling", SAMPLING),
            ("engine", ENGINE),
        ):
            if info[k] != v:
                raise ValueError(f"Unmatched {k}")
        execution = (info["device"], info["versions"])
        if common is not None and execution != common:
            raise ValueError("Different runtime")
        common = execution
        raw = (root / (side + ".jsonl.gz")).read_bytes()
        if sha256(raw).hexdigest() != info["output_sha256"]:
            raise ValueError("Corrupt output")
        for q, line in zip(requests, gzip.decompress(raw).splitlines(), strict=True):
            x = json.loads(line)
            if q["id"] != x["id"] or x["finish"] not in ("stop", "length"):
                raise ValueError("Wrong request or invalid response")
            dest = answers[q["question"]]
            key = (side + "_" + q["mode"], q["seed"])
            if key in dest:
                raise ValueError("Repeated response")
            dest[key] = x
    return answers


def build(path: Path, root: Path) -> list[Case]:
    qs, requests = registered(path)
    answers = read(root, requests)
    return [encode_case(q, answers[q.item.id]) for q in qs]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gsm", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = json.dumps([asdict(x) for x in build(args.gsm, args.predictions)], separators=(",", ":")).encode()
    with args.output.open("xb") as out:
        out.write(gzip.compress(raw, mtime=0))
    sys.stdout.write(f"Score records, uncompressed SHA-256 {sha256(raw).hexdigest()}\n")


if __name__ == "__main__":
    main()
