"""Why a GSM8K response failed the joint answer and equation criterion."""

import json
from collections import Counter
from enum import StrEnum
from pathlib import Path

from witness_rl.ast_witness import numeric_value, verify_equations
from witness_rl.connected import summarize as connectivity
from witness_rl.data import Item, load_splits
from witness_rl.operations import operation_counts
from witness_rl.replay import paired_effect
from witness_rl.rewards import exact_match


class Outcome(StrEnum):
    HIT = "verified_exact"
    UNSUPPORTED = "exact_unsupported"
    SLIP = "exact_detected_slip"
    NO_EQUATIONS = "exact_no_equations"
    DIFFERENT = "verified_reaches_different_number"
    PERCENT = "verified_same_number_with_percent_sign"
    OTHER = "verified_other_miss"
    MISS = "unverified_miss"


def classify(text: str, answer: str) -> Outcome:
    """Partition outputs without relaxing the original scoring rule."""
    audit = verify_equations(text)
    if exact_match(text, answer):
        if audit.all_verified:
            return Outcome.HIT
        if audit.no_equations:
            return Outcome.NO_EQUATIONS
        return Outcome.SLIP if audit.n_slips else Outcome.UNSUPPORTED
    if not audit.all_verified:
        return Outcome.MISS
    # A strict miss can be a unit suffix. Require a legible numeric claim and a
    # last operation reaching it before counting a disagreement with gold.
    last = text.rstrip().rpartition("\n")[2].strip()
    label = "Final answer:"
    if not last.casefold().startswith(label.casefold()):
        return Outcome.OTHER
    value = last[len(label) :].strip()
    try:
        target = numeric_value(answer)
        if value.endswith("%") and numeric_value(value[:-1]) == target:
            return Outcome.PERCENT
        if numeric_value(value) == target:
            return Outcome.OTHER
    except (ValueError, ZeroDivisionError):
        return Outcome.OTHER
    trace = operation_counts((line for line in text.splitlines() if "=" in line), value)
    return Outcome.DIFFERENT if trace is not None else Outcome.OTHER


Key = tuple[str, int]


def collect(report: dict, items: dict[str, Item]) -> dict[Key, Outcome]:
    seeds = report["seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or report["placement"] != "prepend":
        raise ValueError("Expected distinct generation seeds and the instruction first")
    pending = {(item, seed) for item in items for seed in seeds}
    seen = {}
    for row in report["items"]:
        if row["split"] != "gsm8k":
            continue
        key = row["id"], row["seed"]
        if key not in pending:
            raise ValueError("Unexpected or duplicate GSM8K response")
        pending.remove(key)
        status = classify(row["completion"], items[key[0]].answer)
        if (status == Outcome.HIT) != row["ast_verified_exact"]:
            raise ValueError("Joint score differs")
        seen[key] = status
    if pending:
        raise ValueError("Missing GSM8K response")
    return seen


def compare(base: dict[Key, Outcome], arm: dict[Key, Outcome]) -> dict:
    """Matched seeds describe transitions. Pool all seeds per question for paired inference."""
    if not base or base.keys() != arm.keys():
        raise ValueError("Unmatched responses")
    transitions = Counter((before, arm[key]) for key, before in base.items())
    changes = Counter()
    for key, before in base.items():
        changes[key[0]] += int(arm[key] == Outcome.DIFFERENT) - int(before == Outcome.DIFFERENT)
    effect = paired_effect(list(changes.values()), len({seed for _, seed in base}))
    # More disagreements mean a higher error count, so use directional labels.
    effect["increased"] = effect.pop("improved")
    effect["decreased"] = effect.pop("worsened")
    return {
        "matched_seeds": [{"base": a, "arm": b, "count": n} for (a, b), n in sorted(transitions.items())],
        "different_number_by_question": effect,
    }


def summarize(runs: dict[str, Path]) -> dict:
    splits = load_splits(seed=42)
    items = {item.id: item for item in splits["eval_gsm8k"]}
    reports = {key: json.loads(path.read_text(encoding="utf-8")) for key, path in runs.items()}
    outcomes = {key: collect(report, items) for key, report in reports.items()}
    return {
        "counts": {key: dict(sorted(Counter(rows.values()).items())) for key, rows in outcomes.items()},
        "contrasts": {key: compare(outcomes["base"], rows) for key, rows in outcomes.items() if key != "base"},
        "connectivity": {name: connectivity(reports, name, splits[f"eval_{name}"]) for name in ("gsm8k", "svamp")},
    }
