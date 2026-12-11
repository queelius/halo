"""Compare one fixed merged-weight midpoint, kept outside the primary development selection."""

import argparse
import json
import sys
from pathlib import Path

from harmony_mirage.paired import read_report

from .channel_accounting import account
from .channels import CONDITIONS, contrast, describe
from .diagnostics import STANDARD, validate_condition
from .model_paths import REVISIONS
from .pool import ALL_MODELS, FULL, MODELS
from .prospective import REFERENCE_SHA256
from .select import PRIMARY_POOL, load, totals
from .select import contrast as paired_policy

MIDPOINT = "midpoint"


def panels(folder):
    groups = {}
    common = None
    for arm, model in ALL_MODELS.items():
        path = folder / (arm + ".channels.json")
        raw = read_report(path if path.exists() else path.with_suffix(".json.gz"))
        cfg = raw["settings"]
        if (
            cfg["model"] != model
            or cfg["revision"] != REVISIONS[model]
            or cfg["temperature"] != 0.0
            or cfg["max_tokens"] != FULL
            or cfg["tasks_sha256"] != REFERENCE_SHA256
        ):
            raise ValueError("Wrong control metadata")
        settings = {k: v for k, v in cfg.items() if k not in ("model", "revision")}
        if common is not None and common != settings:
            raise ValueError("Different control protocol")
        common = settings
        if len(raw["samples"]) != len(CONDITIONS) * 384:
            raise ValueError("Wrong control panel size")
        for condition in CONDITIONS:
            for panel in ("arc", "gsm"):
                rows = {
                    r["id"]: r for r in raw["samples"] if r["condition"] == condition.name and r["family"] == panel
                }
                if len(rows) != 192:
                    raise ValueError("Incomplete controls")
                for r in rows.values():
                    validate_condition(r, condition)
                groups[arm, panel, condition.name] = rows
    results = {}
    for panel in ("arc", "gsm"):
        summaries = {}
        matched = {}
        for c in CONDITIONS:
            right = groups[MIDPOINT, panel, c.name]
            summaries[c.name] = describe(right)
            matched[c.name] = {arm: contrast(groups[arm, panel, c.name], right) for arm in MODELS}
        results[panel] = {
            "summary": summaries,
            "channel_choice_accounting": account(groups, panel, MIDPOINT),
            "matched": matched,
            "analysis_minus_final": contrast(
                groups[MIDPOINT, panel, "medium-final"], groups[MIDPOINT, panel, "medium-analysis"]
            ),
        }
    return results


def compare_policy(scores, label):
    right = {"arm": MIDPOINT, "policy": label}
    return {arm: paired_policy(scores, {"arm": arm, "policy": label}, right, "confirmation") for arm in MODELS}


def analyze(folder):
    design = folder / "design.json"
    path = folder / "decision.json"
    decision = read_report(path)
    if decision["sources"].keys() != MODELS.keys() or decision["trained"]["arm"] == MIDPOINT:
        raise ValueError("Unexpected model in development selection")
    dev, first = load(folder, design, "development", models=ALL_MODELS)
    scored, second = load(folder, design, "confirmation", path, models=ALL_MODELS)
    if first != second or decision["sources"] != {a: first[a] for a in MODELS}:
        raise ValueError("Changed source data")
    labels = dict.fromkeys((STANDARD, decision["trained"]["policy"], PRIMARY_POOL))
    return {
        "development": totals({MIDPOINT: dev[MIDPOINT]})[MIDPOINT],
        "confirmation": totals({MIDPOINT: scored[MIDPOINT]})[MIDPOINT],
        "matched": {name: compare_policy(scored, name) for name in labels},
        "controls": panels(folder),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(analyze(args.folder), indent=2) + "\n")
