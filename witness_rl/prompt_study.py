"""Recompute pinned, paired question results and exploratory sensitivity checks on CPU."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import numpy as np

from witness_rl.prompt_archive import ASSETS, CELLS, SIDES, Case, Draw, Record
from witness_rl.prompt_panel import NOTES, SEEDS

DIGEST = "4a9729cb2ee8d9d3ff22517bfb1efce1d0af895dd0418322c72f7239c6067e6d"
ORIGINAL = {"trained_original": 1, "base_original": -1}
RULES = {"trained_rules": 1, "base_rules": -1}
CHANGE = {**RULES, **{name: -sign for name, sign in ORIGINAL.items()}}
CLEAR = (454, 749, 814, 823, 952, 1309)


def cases(path: Path | None = None) -> list[Case]:
    raw = gzip.decompress((path or ASSETS / "draws.json.gz").read_bytes())
    if path is None and sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Different published scores")
    data = [Case.parse(c) for c in json.loads(raw)]
    if (
        [c.index for c in data] != list(range(150, 1319))
        or len({c.unit for c in data}) != len(data)
        or sum(c.annotated for c in data) != 1022
    ):
        raise ValueError("Different held-out items")
    return data


def sign_flip(values: Sequence[int]) -> float:
    counts = Counter({0: 1})
    nonzero = 0
    for z in values:
        if z:
            nonzero += 1
            updated = Counter()
            for k, v in counts.items():
                updated[k + z] += v
                updated[k - z] += v
            counts = updated
    limit = abs(sum(values))
    return sum(v for k, v in counts.items() if abs(k) >= limit) / (1 << nonzero)


def paired(values: Sequence[int], repeats: int = 3, draws: int = 50_000) -> Record:
    """Each entry is a total over a question's repeated observations."""
    if not values or repeats < 1 or draws < 1:
        raise ValueError("Empty design")
    n = len(values) * repeats
    keys, counts = zip(*sorted(Counter(values).items()), strict=True)
    rng = np.random.default_rng(317933)
    resamples = rng.multinomial(len(values), np.asarray(counts, dtype=float) / len(values), size=draws)
    lo, hi = np.percentile(100.0 * (resamples @ np.asarray(keys)) / n, [2.5, 97.5])
    return {
        "delta_pp": 100.0 * sum(values) / n,
        "ci95_pp": [float(lo), float(hi)],
        "p_exact": sign_flip(values),
        "units": len(values),
        "bootstrap_draws": draws,
        "bootstrap_seed": 317933,
        "positive": sum(x > 0 for x in values),
        "negative": sum(x < 0 for x in values),
        "observations": n,
    }


def select(ds: Sequence[Draw]) -> dict[str, int]:
    """Use only predicted answer equality, arithmetic and order. Missing answers have zero votes."""
    if len(ds) != 3:
        raise ValueError("Need three draws")
    counts = Counter(x.number for x in ds if x.number is not None)
    votes = [counts[x.number] for x in ds]
    quality = [(x.linked, x.checked) for x in ds]
    return {
        "first": 0,
        "majority": max(range(3), key=votes.__getitem__),
        "proof": max(range(3), key=quality.__getitem__),
        "joint": max(range(3), key=lambda i: (votes[i], *quality[i])),
    }


def totals(ds: Sequence[Draw]) -> Record:
    return {
        "n": len(ds),
        "tokens": sum(x.tokens for x in ds),
        "truncated": sum(x.capped for x in ds),
        "exact": sum(x.exact for x in ds),
        "verified": sum(x.verified for x in ds),
        "linked": sum(x.exact and x.linked for x in ds),
        "linked_wrong": sum(x.linked and x.supported_wrong for x in ds),
        "spec": sum(x.operations for x in ds),
        "supported_wrong": sum(x.supported_wrong for x in ds),
        "reaches_wrong": sum(x.reaches_other for x in ds),
        "checked": sum(x.checked for x in ds),
        "slips": sum(x.slip for x in ds),
        "missing": sum(x.number is None for x in ds),
    }


def panel(data: list[Case], cell: str) -> Record:
    ds = [x for c in data for x in c.cells[cell]]
    result = totals(ds)
    result["n_annotated"] = len(SEEDS) * sum(c.annotated for c in data)
    result["seed"] = {str(s): totals(ds[i::3]) for i, s in enumerate(SEEDS)}
    selected = {rule: [] for rule in ("first", "majority", "proof", "joint")}
    for c in data:
        for rule, i in select(c.cells[cell]).items():
            selected[rule].append(c.cells[cell][i])
    result["selection"] = {
        rule: dict(**totals(rows), billed_tokens=sum(x.tokens for x in (rows if rule == "first" else ds)))
        for rule, rows in selected.items()
    }
    return result


def deltas(data: list[Case], weights: dict[str, int], metric: str) -> list[int]:
    return [sum(w * getattr(x, metric) for k, w in weights.items() for x in c.cells[k]) for c in data]


def transitions(data: list[Case], mode: str) -> Record:
    pairs = [
        (before, after)
        for c in data
        for before, after in zip(c.cells["base_" + mode], c.cells["trained_" + mode], strict=True)
    ]
    gains = [x for x, y in pairs if y.verified and not x.verified]
    return {
        "gains": len(gains),
        "losses": sum(x.verified and not y.verified for x, y in pairs),
        "already_exact": sum(x.exact for x in gains),
        "already_exact_no_slip": sum(x.exact and not x.slip for x in gains),
        "answer_recovered": sum(y.exact and not x.exact for x, y in pairs),
        "answer_lost": sum(x.exact and not y.exact for x, y in pairs),
    }


def relabel(data: list[Case], weights: dict[str, int]) -> Record:
    """Largest upward shift toward zero when one numeric key applies to every draw of an item."""
    original = 0
    observed = []
    arbitrary = []
    for c in data:
        counts = Counter({0: 0})
        for k, ds in c.cells.items():
            for d in ds:
                if d.number is not None:
                    counts[d.number] += weights.get(k, 0) * int(d.checked)
        original += counts[0]
        observed.append(max(counts.values()) - counts[0])
        arbitrary.append(max(0, max(counts.values())) - counts[0])
    cumulative = original
    needed = None
    for n, impact in enumerate(sorted(arbitrary, reverse=True), 1):
        cumulative += impact
        if cumulative >= 0 and needed is None:
            needed = n
    return {
        "original": original,
        "observed_max": original + sum(observed),
        "any_max": cumulative,
        "changes_to_zero": 0 if original >= 0 else needed,
        "impact_histogram": {str(k): v for k, v in sorted(Counter(arbitrary).items())},
    }


@dataclass(frozen=True)
class Decision:
    answer: Draw | None
    cost: int
    calls: int


def gate(ds: Sequence[Draw]) -> Decision:
    """Return the first connected calculation only if later requested numbers agree."""
    first = ds[0]
    if not first.linked:
        return Decision(None, first.tokens, 1)
    tokens = first.tokens
    for i, x in enumerate(ds[1:], 2):
        tokens += x.tokens
        if x.number != first.number:
            return Decision(None, tokens, i)
    return Decision(first, tokens, len(ds))


def gates(data: list[Case], side: str) -> Record:
    """Compare same-prompt repeats with a different prompt, rotating all seeds together."""
    result = {}
    for sequence in (
        ("example",),
        ("example", "example"),
        ("example", "rules"),
        ("example", "original"),
        ("example", "example", "example"),
        ("example", "rules", "original"),
    ):
        decisions = [
            gate([c.cells[side + "_" + mode][(seed + j) % 3] for j, mode in enumerate(sequence)])
            for c in data
            for seed in range(3)
        ]
        accepted = [d.answer for d in decisions if d.answer is not None]
        result["+".join(sequence)] = {
            "requests": len(decisions),
            "calls": sum(d.calls for d in decisions),
            "output_tokens": sum(d.cost for d in decisions),
            "returned": len(accepted),
            "matched": sum(d.exact for d in accepted),
            "other": sum(d.supported_wrong for d in accepted),
        }
    return result


def sensitivity(data: list[Case], exclude: set[int]) -> Record:
    kept = [c for c in data if c.index not in exclude]
    return {
        "n": len(kept),
        "change": sum(deltas(kept, CHANGE, "verified")),
        "cells": {k: totals([x for c in kept for x in c.cells[k]]) for k in CELLS},
    }


def report(data: list[Case], *, published: bool = True, draws: int = 50_000) -> Record:
    result = {
        "arms": {k: panel(data, k) for k in CELLS},
        "transitions": {m: transitions(data, m) for m in NOTES},
        "training": {
            mode: {
                metric: paired(deltas(data, {"trained_" + mode: 1, "base_" + mode: -1}, metric), draws=draws)
                for metric in ("verified", "exact", "supported_wrong")
            }
            for mode in NOTES
        },
        "primary": paired(deltas(data, CHANGE, "verified"), draws=draws),
        "seed": {
            str(seed): sum(w * c.cells[k][i].verified for c in data for k, w in CHANGE.items())
            for i, seed in enumerate(SEEDS)
        },
        "sensitivity": {
            name: relabel(data, weight)
            for name, weight in (
                ("change", CHANGE),
                ("loss_of_original_gain", {k: -v for k, v in ORIGINAL.items()}),
                ("loss_of_rules_gain", {k: -v for k, v in RULES.items()}),
            )
        },
        "gates": {arm: gates(data, arm) for arm in SIDES},
    }
    if published:
        readings = json.loads((ASSETS / "readings.json").read_bytes())
        disputed = {c.index for c in data if any(x.supported_wrong for ds in c.cells.values() for x in ds)}
        if set(map(int, readings)) != disputed:
            raise ValueError("Incomplete reference audit")
        flags = {
            int(i) for i, v in readings.items() if v["issue"] or Fraction(v["reading"]) != Fraction(v["reference"])
        }
        result["omissions"] = {"six": sensitivity(data, set(CLEAR)), "flagged": sensitivity(data, flags)}
    return result


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, help="Scores from a new run. Omit to replay the published draws.")
    args = cli.parse_args()
    sys.stdout.write(
        json.dumps(report(cases(args.input), published=args.input is None), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
