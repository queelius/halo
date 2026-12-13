"""Paired binary contrasts with specified independent sampling units.

Resample matched units within strata. Repeated copies of a document, an
integral, or a small family of logically linked tasks stay together throughout.
The exact test flips the sign of each nonzero cluster difference. For one
observation per unit this is the two-sided exact McNemar test.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Trial:
    unit: Hashable
    control: bool
    treatment: bool
    stratum: Hashable = None


@dataclass(frozen=True)
class Comparison:
    observations: int
    units: int
    control: int
    treatment: int
    gains: int
    losses: int
    delta_pp: float
    ci95_pp: tuple[float, float]
    p_exact: float
    bootstrap_draws: int
    bootstrap_seed: int


def sign_p(differences: Iterable[int]) -> float:
    target = 0
    counts = Counter({0: 1})
    n = 0
    for x in differences:
        if not x:
            continue
        n += 1
        target += x
        nxt = Counter()
        for s, nways in counts.items():
            nxt[s + x] += nways
            nxt[s - x] += nways
        counts = nxt
    return sum(c for s, c in counts.items() if abs(s) >= abs(target)) / (1 << n)


def compare(trials: Iterable[Trial], *, draws: int = 50000, seed: int = 317933) -> dict:
    xs = list(trials)
    if not xs or draws < 1:
        raise ValueError("Need a nonempty panel and at least one resample")
    clusters = defaultdict(list)
    strata = {}
    for r in xs:
        if type(r.control) is not bool or type(r.treatment) is not bool:
            raise TypeError("Paired responses must be Boolean")
        if strata.setdefault(r.unit, r.stratum) != r.stratum:
            raise ValueError("An independent unit appears in two strata")
        clusters[r.unit].append(int(r.treatment) - int(r.control))
    by_stratum = defaultdict(Counter)
    for unit, block in clusters.items():
        by_stratum[strata[unit]][(sum(block), len(block))] += 1
    random = np.random.default_rng(seed)
    totals = np.zeros((draws, 2), dtype=np.int64)
    for stratum in sorted(by_stratum, key=repr):
        keys, counts = zip(*sorted(by_stratum[stratum].items()), strict=True)
        n = sum(counts)
        totals += random.multinomial(n, np.array(counts, dtype=float) / n, size=draws) @ np.array(keys)
    bounds = np.percentile(100.0 * totals[:, 0] / totals[:, 1], [2.5, 97.5])
    control = sum(r.control for r in xs)
    treatment = sum(r.treatment for r in xs)
    return asdict(
        Comparison(
            len(xs),
            len(clusters),
            control,
            treatment,
            sum(r.treatment and not r.control for r in xs),
            sum(r.control and not r.treatment for r in xs),
            100.0 * (treatment - control) / len(xs),
            tuple(float(x) for x in bounds),
            sign_p(sum(block) for block in clusters.values()),
            draws,
            seed,
        )
    )
