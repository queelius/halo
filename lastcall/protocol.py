"""Define the evaluation cohort and the more conservative overlap audit."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from lastcall.task import Case, load, normalize, save

VIEWS = ("reply", "both", "masked")
CUTOFF = 0.70
LEVELS = (0.9, 0.8, CUTOFF, 0.6, 0.5)
_MASK = re.compile(
    r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|today)\b"
)


def record(c: Case) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((f.key, normalize(f.value)) for f in c.fields))


def reply(c: Case) -> str:
    return normalize(c.reply)


def masked(c: Case) -> str:
    return _MASK.sub("@", reply(c))


def both(c: Case) -> str:
    return reply(c) + " " + " ".join(f"{k} {v}" for k, v in record(c))


def holdout(train: list[Case], test: list[Case]) -> list[Case]:
    seen = {c.service for c in train}
    cases = [c for c in test if c.changed and c.service not in seen]
    if not cases:
        raise ValueError("No corrections on held-out services")
    if set(map(reply, train)) & set(map(reply, cases)) or set(map(record, train)) & set(map(record, cases)):
        raise ValueError("Reused reply or complete record")
    return cases


def similarity(train: list[Case], cases: list[Case]) -> dict[str, dict[str, float]]:
    """Train-only TF-IDF. Neither view selection nor scoring reads the answers."""
    views: dict[str, Callable[[Case], str]] = {"reply": reply, "both": both, "masked": masked}
    result: dict[str, dict[str, float]] = {c.uid: {} for c in cases}
    for name, render in views.items():
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        matrix = v.fit_transform([render(c) for c in train])
        scores = v.transform([render(c) for c in cases]) @ matrix.T
        for item, score in zip(cases, scores.max(axis=1).toarray().reshape(-1), strict=True):
            result[item.uid][name] = float(score)
    return result


def select(scores: dict[str, dict[str, float]], cutoff: float = CUTOFF) -> set[str]:
    return {uid for uid, values in scores.items() if max(values[name] for name in VIEWS) < cutoff}


def filtered(rows: list[dict], ids: set[str]) -> list[dict]:
    return [r for r in rows if r["id"] in ids]


def prepare(folder: Path) -> dict:

    train = load(folder / "train.jsonl")
    cases = holdout(train, load(folder / "test.jsonl"))
    scores = similarity(train, cases)
    ids = select(scores)
    original = save((asdict(c) for c in cases), folder / "original.jsonl")
    strict = save((asdict(c) for c in cases if c.uid in ids), folder / "strict.jsonl")
    return {"original": original, "strict": strict, "requests": len(cases), "retained": len(ids)}


if __name__ == "__main__":
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sets", required=True, type=Path)
    sys.stdout.write(json.dumps(prepare(parser.parse_args().sets)) + "\n")
