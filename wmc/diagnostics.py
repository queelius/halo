"""Replay fixed-history, policy and serialization comparisons without external services."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from typing import Any

from . import channel_stats
from .local_examples import PANELS, digest, edited, simple_raw, sources, view
from .local_view import Mode
from .paired import Trial, compare

PATH = Path(__file__).with_name("artifacts")
DIGEST = "b074d88780c5053742d56553428a129f2fbebba54def5ba4785d952463ad8154"
MODELS = ("sft", "proxy", "round1", "round2")
CONDITIONS = ("retry", "caution")
VARIANTS = ("fixed", "copy", "wrong")
WORDING = ("certain", "uncertain")
Row = dict[str, Any]
Table = dict[str, Row]


def verified() -> tuple[dict, Table]:
    raw = gzip.decompress((PATH / "diagnostics.json.gz").read_bytes())
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("The diagnostics packet has changed")
    dataset = json.loads(raw)
    paired = json.loads((PATH / "paired_trials.json").read_text())
    cases = {r["sha"]: r for r in paired["confirmation"]["trials"]}
    if len(cases) != len(paired["confirmation"]["trials"]) or len(cases) != 480:
        raise ValueError("Wrong parent study")
    return dataset, cases


def match(rows: list[Row], expected: set[str]) -> Table:
    indexed = {r["sha"]: r for r in rows}
    if len(rows) != len(expected) or set(indexed) != expected:
        raise ValueError("Missing, duplicated, or unrelated document")
    return indexed


def retry(rows: list[Row], cases: Table, draws: int) -> dict:
    selected = {k for k, r in cases.items() if r["arms"]["sft"]["retry"]}
    pool = match(rows, selected)
    seen = set()
    grouped = defaultdict(list)
    for identity, record in sorted(pool.items()):
        first = cases[identity]["arms"]["sft"]
        for condition in CONDITIONS:
            request = record[condition]
            if set(request["arms"]) != set(MODELS) or request["prompt"] in seen or len(request["prompt"]) != 64:
                raise ValueError("Incorrect prompt matching")
            seen.add(request["prompt"])
            for entry in request["arms"].values():
                if set(entry) != {"exact", "copy", "clean", "leaked", "verified"} or any(
                    type(v) is not bool for v in entry.values()
                ):
                    raise TypeError("Expected binary outcomes")
                if entry["clean"] and (not entry["exact"] or entry["leaked"]):
                    raise ValueError("Inconsistent clean pass")
        archived = record["retry"]["arms"]["sft"]
        if any(
            archived[a] != first[b]
            for a, b in (
                ("exact", "exact"),
                ("copy", "repeat"),
                ("clean", "clean"),
                ("leaked", "leak"),
                ("verified", "local"),
            )
        ):
            raise ValueError("Different SFT control")
        grouped["preserve" if first["initial"] else "repair"].append(identity)
    grouped["all"] = sorted(pool)

    def outcome(item: str, cond: str, model: str, field: str) -> bool:
        return pool[item][cond]["arms"][model][field]

    def difference(ids: list[str], x: str, a: str, y: str, b: str) -> dict:
        return compare(
            [Trial(k, outcome(k, x, a, "exact"), outcome(k, y, b, "exact"), cases[k]["seed"]) for k in ids],
            draws=draws,
        )

    report = {}
    for subset, ids in grouped.items():
        report[subset] = {
            "n": len(ids),
            "counts": {
                cond: {
                    model: {
                        field: sum(outcome(k, cond, model, field) for k in ids)
                        for field in ("exact", "clean", "copy", "leaked", "verified")
                    }
                    for model in MODELS
                }
                for cond in CONDITIONS
            },
            "vs_proxy": {
                model: difference(ids, "retry", "proxy", "retry", model) for model in MODELS if model != "proxy"
            },
            "caution_change": {model: difference(ids, "retry", model, "caution", model) for model in MODELS},
        }
    return report


def judge(rows: list[Row], cases: Table, draws: int) -> dict:
    eligible = {key for key, row in cases.items() if not row["arms"]["sft"]["retry"] and row["arms"]["sft"]["clean"]}
    assignments = match(rows, eligible)
    conditions = {v + "_" + w for v in VARIANTS for w in WORDING}
    for record in assignments.values():
        if set(record["flags"]) != conditions or any(type(v) is not bool for v in record["flags"].values()):
            raise ValueError("Incomplete factorial design")

    def compare_flags(left: str, right: str) -> dict:
        return compare(
            [Trial(k, r["flags"][left], r["flags"][right], cases[k]["seed"]) for k, r in sorted(assignments.items())],
            draws=draws,
        )

    return {
        "n": len(assignments),
        "requests": len(assignments) * len(conditions),
        "counts": {c: sum(r["flags"][c] for r in assignments.values()) for c in sorted(conditions)},
        "primary": compare_flags("fixed_certain", "wrong_certain"),
        "copy_vs_edit": compare_flags("wrong_certain", "copy_certain"),
        "copy_vs_fixed": compare_flags("fixed_certain", "copy_certain"),
        "uncertain_edits": compare_flags("fixed_uncertain", "wrong_uncertain"),
        "wording": {p: compare_flags(p + "_certain", p + "_uncertain") for p in VARIANTS},
    }


def regenerate(rows: list[Row]) -> dict:
    """Rebuild both archive variants and check the restricted no-model reader."""
    assigned = defaultdict(list)
    for r in rows:
        assigned[(r["seed"], r["unit"], r["panel"])].append(r)
    result = Counter()
    for seed, source in sources():
        variants = [edited(source, p) for p in PANELS]
        for m in (Mode.UNIFORM, Mode.COMPACT):
            if len({view(ex, m)["text"] for ex in variants}) != 1:
                raise ValueError("Dummy requests differ across the two edits")
        for p, doc in zip(PANELS, variants, strict=True):
            group = assigned.pop((seed, source["problem_id"], p))
            baseline = simple_raw(doc["text"]) == doc["records"]
            sha = digest(doc["text"])
            if len(group) != 4 or any(r["example"] != sha or r["simple"] != baseline for r in group):
                raise ValueError("Different raw record or deterministic control")
            result[p] += int(baseline)
    if assigned:
        raise ValueError("Extra documents")
    return dict(result)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--regenerate", action="store_true", help="Regenerate all 576 archives and run the non-neural baseline"
    )
    args = p.parse_args()
    data, ref = verified()
    report = {
        "fixed": retry(data["retry"], ref, 50000),
        "judge": judge(data["judge"], ref, 50000),
        "channel": channel_stats.analyze(data["channel"]),
    }
    if args.regenerate:
        report["simple"] = regenerate(data["channel"])
    sys.stdout.write(json.dumps(report, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
