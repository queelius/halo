"""Sensitivity to shared prompt wording in fixed-template program generation.

This screen uses just user text. It complements the independent mathematical
equivalence check in separation.py. It makes no assumptions about a judge's
similarity measure or cutoff.
"""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from fractions import Fraction
from itertools import groupby
from pathlib import Path

from .paired import compare, pairs, read_report


def digest(prompt):
    return hashlib.sha256(prompt.encode()).hexdigest()


def lex(text):
    """Split words, decimal literals and individual punctuation after case folding."""

    def category(ch):
        if ch.isalpha():
            return "letter"
        if ch.isdecimal():
            return "number"
        return "other"

    for kind, chars in groupby(text.casefold(), category):
        if kind == "other":
            yield from (c for c in chars if not c.isspace())
        else:
            yield "".join(chars)


def masked(tokens):
    return tuple(None if x.isdecimal() else x for x in tokens)


class Distance:
    """Unit-cost Levenshtein distance with Myers' bit-vector update."""

    def __init__(self, pattern):
        self.n = len(pattern)
        self.masks = defaultdict(int)
        for i, symbol in enumerate(pattern):
            self.masks[symbol] |= 1 << i

    def __call__(self, tokens):
        if self.n == 0:
            return len(tokens)
        positive, negative = ~0, 0
        distance = self.n
        top = 1 << (self.n - 1)
        for x in tokens:
            equal = self.masks.get(x, 0)
            vertical = equal | negative
            horizontal = (((equal & positive) + positive) ^ positive) | equal
            increment = negative | ~(horizontal | positive)
            decrement = positive & horizontal
            distance += bool(increment & top) - bool(decrement & top)
            increment = (increment << 1) | 1
            decrement <<= 1
            positive = decrement | ~(vertical | increment)
            negative = increment & vertical
        return distance


def screen(training, test):
    known = {digest(prompt): tuple(lex(prompt)) for prompt in training}
    if len(known) != len(training) or not known or not all(known.values()):
        raise ValueError("Expected distinct, nonempty training prompts")
    shapes = {masked(x) for x in known.values()}
    distances = {k: Distance(v) for k, v in known.items()}
    rows = {}
    for uid, prompt in test.items():
        tokens = tuple(lex(prompt))
        if not tokens:
            raise ValueError("Empty evaluation prompt")
        ratio, nearest = min((Fraction(f(tokens), max(f.n, len(tokens))), key) for key, f in distances.items())
        rows[uid] = {
            "prompt_sha256": digest(prompt),
            "nearest_sha256": nearest,
            "edits": int(ratio * max(len(known[nearest]), len(tokens))),
            "longer": max(len(known[nearest]), len(tokens)),
            "same_mask": masked(tokens) in shapes,
        }
    return rows


def summarize(rows, baseline, trained):
    pair = pairs(baseline, trained)
    if {p.task_id for p in pair} != rows.keys():
        raise ValueError("Mismatched evaluation panel")
    if any(rows[r["task_id"]]["prompt_sha256"] != r["prompt_sha256"] for r in baseline):
        raise ValueError("Mismatched question text")
    surviving = {}
    for percent in (0, 1, 5, 10, 20, 30, 50):
        subset = [p for p in pair if 100 * rows[p.task_id]["edits"] > percent * rows[p.task_id]["longer"]]
        surviving[str(percent)] = compare(subset) if subset else None
    groups = {}
    for p in pair:
        name = "same" if rows[p.task_id]["same_mask"] else "different"
        groups.setdefault(name, []).append(p)
    families = sorted({p.family for p in pair})
    return {
        "different_by_more_than_percent": surviving,
        "masked_template": {name: compare(items) for name, items in groups.items()},
        "omitting_family": {
            family: compare([p for p in pair if p.family != family]) for family in families if len(families) > 1
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("trained", type=Path)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    args = parser.parse_args()
    training = [json.loads(s)["messages"][1]["content"] for s in args.training.read_text().splitlines()]
    test = [json.loads(s) for s in args.tasks.read_text().splitlines()]
    prompts = {r["task_id"]: r["prompt"] for r in test}
    if len(prompts) != len(test):
        raise ValueError("Duplicate test ID")
    rows = screen(training, prompts)
    baseline, trained = [read_report(p)["samples"] for p in (args.baseline, args.trained)]
    results = summarize(rows, baseline, trained)
    sys.stdout.write(json.dumps({"rows": rows, "results": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
