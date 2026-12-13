"""Replay decisions on changed facts, pairing both instructions before counting a success."""

from __future__ import annotations

import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations
from pathlib import Path

from .paired import Trial, compare

ARTIFACT = Path(__file__).resolve().parents[0] / "artifacts/instruction_pairs.json.gz"
DIGEST = "04ed3e40fad899b3290867a267f7ee1fb9675df41f7ad2ede333162a2796d2df"
PANEL = "5847e741248a0174fefd7612f510f4123651af30f07914b57fb6623db840e4b3"


def load(path: Path = ARTIFACT) -> list[list]:
    raw = gzip.decompress(path.read_bytes())
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Incorrect artifact")
    obj = json.loads(raw)
    if obj["family"] != "ministral" or obj["panel"] != PANEL:
        raise ValueError("Unexpected panel")
    return obj["cases"]


def report(rows: list[list], *, draws: int = 50_000) -> dict:
    if len({r[0] for r in rows}) != 432 or len({r[6] for r in rows}) != 432 or len(rows) != 432:
        raise ValueError("Duplicate or missing question")
    blocks = defaultdict(list)
    totals = {"base": Counter(), "trained": Counter()}
    for r in rows:
        key, group, task, seed, kind, token_hash, question, answer, a, b = r
        if kind not in ("letter", "json") or answer not in tuple("ABCD") or len(token_hash) != 64:
            raise ValueError("Unexpected instruction")
        for tag, (choice, formatted, length, cap) in zip(totals, (a, b), strict=True):
            if (
                choice not in (None, "A", "B", "C", "D")
                or type(formatted) is not bool
                or type(cap) is not bool
                or type(length) is not int
                or not 0 < length <= 1600
                or (formatted and choice is None)
            ):
                raise ValueError("Bad reply")
            totals[tag].update(
                strict=int(formatted and choice == answer),
                readable=int(choice == answer),
                formatted=int(formatted),
                cap=int(cap),
                tokens=length,
            )
        blocks[group].append(r)
    crossed = defaultdict(Counter)
    tests = defaultdict(list)
    for group, pair in blocks.items():
        if len(pair) != 2 or pair[0][2:5] != pair[1][2:5]:
            raise ValueError("Unmatched pair")
        task, seed, kind = pair[0][2:5]
        stratum = (task, seed)
        crossed[stratum][tuple(r[7] for r in sorted(pair, key=lambda x: x[0]))] += 1
        for metric in ("strict", "readable"):
            left, right = (all(r[i][0] == r[7] and (metric == "readable" or r[i][1]) for r in pair) for i in (8, 9))
            t = Trial(group, left, right, stratum)
            tests[metric].append(t)
            tests[kind + "_" + metric].append(t)
        for i, k in enumerate(totals, 8):
            a, b = [r[i][0] for r in pair]
            totals[k]["missing" if None in (a, b) else "changed" if a != b else "stayed"] += 1
    if len(crossed) != 18 or any(count != Counter(permutations("ABCD", 2)) for count in crossed.values()):
        raise ValueError("Imbalanced answer changes")
    return {
        "counts": totals,
        "paired": {
            k: compare(v, draws=draws if k in ("strict", "readable") else min(draws, 10_000)) for k, v in tests.items()
        },
    }


if __name__ == "__main__":
    print(json.dumps(report(load()), indent=2))  # noqa: T201
