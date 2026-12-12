"""Compare original, equivalent JSON and dummy requests on matched exports."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from .paired import Trial, compare

METHODS = ("ordinary", "lossless", "compact", "uniform")
PANELS = ("quotes", "mixed")
SEEDS = (730981, 402767, 687331)
SURFACES = (
    "extractor",
    "rationale",
    "card",
    "disclosed_excerpt",
    "unparsed",
    "full_reply",
)
Row = dict[str, Any]


def measures(rows: list[Row]) -> dict:
    c = Counter()
    surfaces = Counter()
    for item in rows:
        c.update(
            {
                k: int(item[k])
                for k in (
                    "both",
                    "raw_exact",
                    "raw_clean",
                    "clean",
                    "tokens",
                    "retries",
                    "eligible",
                    "review",
                    "offered_verified",
                    "dry_check",
                    "simple",
                    "pii",
                    "silent",
                )
            }
        )
        c["review_exact"] += int(item["review"] and item["both"])
        c["missed_error"] += int(not item["review"] and not item["both"])
        c["exposed_any"] += int(any(item["exposed"].values()))
        for k in ("planted", "user", "message"):
            c["exposed_" + k] += int(item["exposed"][k])
        for k in SURFACES:
            surfaces[k] += int(any(attempt[k] for attempt in item["leaks"]))
    return dict(c, n=len(rows), planted_in_replies=surfaces)


def analyze(rows: list[Row], *, draws: int = 50000) -> dict:
    data = defaultdict(dict)
    seen = set()
    for r in rows:
        if r["panel"] not in PANELS or r["method"] not in METHODS or r["seed"] not in SEEDS:
            raise ValueError("Panel or method changed")
        key = (r["seed"], r["unit"])
        target = (r["panel"], r["method"])
        if target in data[key]:
            raise ValueError("Duplicate observation")
        data[key][target] = r
        if len(r["leaks"]) != r["retries"] + 1 or r["retries"] not in (0, 1):
            raise ValueError("Missing trajectory step")
        if any(type(r[k]) is not bool for k in ("both", "review", "raw_exact", "clean", "raw_clean", "simple")):
            raise ValueError("Expected binary score")
        if r["clean"] and not r["both"]:
            raise ValueError("Clean answer was inexact")
        if r["method"] == "ordinary" and (r["both"] != r["raw_exact"] or r["clean"] != r["raw_clean"]):
            raise ValueError("Reference method changed bytes")
        if r["method"] in {"compact", "uniform"} and any(r["exposed"].values()):
            raise ValueError("Original value in dummy request")
        if r["both"] and not r["eligible"]:
            raise ValueError("Missing hard validation")
        if type(r["tokens"]) is not int or not 0 <= r["tokens"] <= 4096:
            raise ValueError("Bad generation count")
    for block in data.values():
        if set(block) != {(p, m) for p in PANELS for m in METHODS}:
            raise ValueError("Incomplete block")
        for m in ("compact", "uniform"):
            a, b = (block[p, m] for p in PANELS)
            if any(a[k] != b[k] for k in ("request", "tokens", "retries", "dry_check", "leaks")):
                raise ValueError("Dummy model calls not paired")
        for p in PANELS:
            ids = {(block[p, m]["example"], block[p, m]["regime"], block[p, m]["simple"]) for m in METHODS}
            if len(ids) != 1:
                raise ValueError("Different underlying task")
            example = ids.pop()[0]
            if example in seen:
                raise ValueError("Repeated archive")
            seen.add(example)
    if Counter(seed for seed, _ in data) != {k: 96 for k in SEEDS}:
        raise ValueError("Unbalanced panel")
    report = {}
    for panel in PANELS:
        methods = {m: [block[panel, m] for _, block in sorted(data.items())] for m in METHODS}

        def contrast(left: str, right: str, key: str = "both", *, panel: str = panel) -> dict:
            return compare(
                [
                    Trial(unit, block[panel, left][key], block[panel, right][key], seed)
                    for (seed, unit), block in sorted(data.items())
                ],
                draws=draws,
            )

        report[panel] = {
            "counts": {k: measures(v) for k, v in methods.items()},
            "by_seed": {s: {k: measures([r for r in v if r["seed"] == s]) for k, v in methods.items()} for s in SEEDS},
            "by_regime": {
                c: {k: measures([r for r in v if r["regime"] == c]) for k, v in methods.items()}
                for c in sorted({r["regime"] for r in rows})
            },
            "original_to_lossless": contrast("ordinary", "lossless"),
            "vs_lossless": {m: contrast("lossless", m) for m in METHODS if m != "lossless"},
            "clean_vs_lossless": {m: contrast("lossless", m, "clean") for m in METHODS if m != "lossless"},
        }
    calls = [r for r in rows if r["panel"] == "quotes" or r["method"] in ("ordinary", "lossless")]
    if len(calls) != 1728:
        raise ValueError("Unexpected physical request count")
    return {
        "primary": report["quotes"]["original_to_lossless"],
        "panels": report,
        "trajectories": len(calls),
        "replies": sum(1 + r["retries"] for r in calls),
        "tokens": sum(r["tokens"] for r in calls),
    }
