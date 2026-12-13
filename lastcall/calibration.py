"""How far can a change in the Yes threshold get, without any training?"""

from __future__ import annotations

from collections import Counter
from math import isfinite

from lastcall.metrics import summary


def threshold(rows: list[dict]) -> float:
    """Maximize exact requests on development, ties going to the smaller threshold.

    Score a field Yes if p >= threshold. A request is exact on (max negative, min positive].
    The endpoint sweep includes the all-No answer even for probabilities of exactly one.
    """
    if not rows:
        raise ValueError("No calibration cases")
    change = Counter()
    for r in rows:
        gold = set(r["gold"])
        ps = dict(zip(r["keys"], r["yes"], strict=True))
        if not ps or not gold <= ps.keys() or not all(isfinite(p) and 0 <= p <= 1 for p in ps.values()):
            raise ValueError("Bad calibration row")
        lo = max((v for k, v in ps.items() if k not in gold), default=-1.0)
        hi = min((ps[k] for k in gold), default=2.0)
        if lo < hi:
            change[hi] += 1
            change[lo] -= 1
    if not change:
        return 0.5
    count, best, selected = 0, -1, 0.5
    for t in sorted(change, reverse=True):
        count += change[t]
        if t >= 0 and count >= best:
            selected, best = t, count
    return float(selected)


def decide(rows: list[dict], cut: float) -> list[dict]:
    return [{**r, "pred": ["Yes" if p >= cut else "No" for p in r["yes"]]} for r in rows]


def ranking(rows: list[dict]) -> dict[str, int]:
    """Always choose one. Also ask whether a perfect count oracle could fix the answer."""
    top, oracle, strict, ties = 0, 0, 0, 0
    for row in rows:
        gold = set(row["gold"])
        ps = dict(zip(row["keys"], row["yes"], strict=True))
        order = sorted(ps, key=ps.get, reverse=True)
        if not gold or not gold < ps.keys():
            raise ValueError("Ranking requires an edit and a retained field")
        top += {order[0]} == gold
        oracle += set(order[: len(gold)]) == gold
        gap = min(ps[k] for k in gold) - max(v for k, v in ps.items() if k not in gold)
        strict += gap > 0
        ties += gap == 0
    return {"n": len(rows), "top_one": top, "known_count": oracle, "separated": strict, "ties": ties}


def compare(dev: list[dict], rows: list[dict]) -> dict:
    edits = [r for r in dev if r["gold"] and r["fresh"]]
    cut = threshold(edits)
    score = summary(decide(rows, cut))
    return {
        **ranking(rows),
        "calibration_n": len(edits),
        "threshold": cut,
        "adjusted": score["exact"],
        "raw": summary(rows)["exact"],
        "positive_fields": sum(r["pred"].count("Yes") for r in rows),
        "total_fields": score["fields"],
    }
