"""Replay paired fixed-note reader generations, validating every condition and prompt digest."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import cache
from itertools import product
from pathlib import Path

from witness_rl import CHECKPOINT_ID, MODEL_ID, PINNED_REVISIONS
from witness_rl.ast_witness import verify_equations
from witness_rl.eval import TEMPLATE
from witness_rl.operations import Counts, operation_counts
from witness_rl.reader import CONDITIONS, SEEDS, Case, Condition, cases
from witness_rl.reader_stress import CONDITIONS as STRESS_CONDITIONS
from witness_rl.reader_stress import StressCase, StressCondition, stress_cases
from witness_rl.replay import paired_effect, reader_diagnostics
from witness_rl.rewards import exact_match


@cache
def _programs(task: Case) -> tuple[Counts, Counts]:
    answer = str(task.answer)
    full = operation_counts(task.writer + task.reader, answer)
    suffix = operation_counts(task.reader, answer)
    if not full or not suffix:
        raise ValueError(f"Invalid reference for item {task.index}")
    return full, suffix


def reader_metrics(task: Case | StressCase, text: str) -> dict[str, bool]:
    if isinstance(task, StressCase):
        alt = reader_metrics(task.companion, text)
        return {
            **reader_metrics(task.task, text),
            "companion_answer": alt["exact_match"],
            "companion_label": alt["last_label"],
            "companion_verified": alt["ast_verified_exact"],
            "companion_operations": alt["operation_match"],
        }
    answer = str(task.answer)
    correct = exact_match(text, answer)
    audit = verify_equations(text)
    verified = correct and audit.all_verified
    lines = (line for line in text.splitlines() if "=" in line)
    alignment = audit.all_verified and operation_counts(lines, answer) in _programs(task)
    diagnostics = reader_diagnostics(text, answer)
    return {
        "exact_match": correct,
        "tag_echo": text.lstrip().startswith("<"),
        "ast_verified_exact": verified,
        "operation_match": verified and alignment,
        "labeled_operation_match": diagnostics["last_label"] and alignment,
        "slip": audit.n_slips > 0,
        **diagnostics,
    }


def _scores(
    report: dict, tasks: list[Case] | list[StressCase], conditions: tuple[Condition, ...] | tuple[StressCondition, ...]
) -> dict[Condition | StressCondition, dict[str, Counter[int]]]:
    field_names = tuple(asdict(conditions[0]))
    field_types = tuple(type(x) for x in asdict(conditions[0]).values())
    expected = {(task.index, variant, seed): task for task, variant, seed in product(tasks, conditions, SEEDS)}
    by_cell = {variant: defaultdict(Counter) for variant in conditions}
    for row in report["rows"]:
        index, seed = row["index"], row["seed"]
        values = tuple(row.get(name) for name in field_names)
        if tuple(map(type, values)) != field_types:
            raise ValueError("Unexpected condition fields")
        variant = type(conditions[0])(*values)
        if type(index) is not int or type(seed) is not int or (index, variant, seed) not in expected:
            raise ValueError("Unexpected or duplicate reader draw")
        task = expected.pop((index, variant, seed))
        if hashlib.sha256(variant.prompt(task).encode()).hexdigest() != row["prompt_sha256"]:
            raise ValueError(f"Prompt does not match condition on item {index}")
        if type(row["tokens"]) is not int or row["tokens"] < 0 or row["finish"] not in ("length", "stop"):
            raise ValueError("Invalid reader generation metadata")
        metrics = reader_metrics(task, row["completion"])
        cell = by_cell[variant]
        for name, value in metrics.items():
            cell[name][index] += int(value)
        cell["truncated"][index] += int(row["finish"] == "length")
        cell["tokens"][index] += row["tokens"]
    if expected:
        raise ValueError(f"Missing {len(expected)} reader draws")
    return by_cell


def _comparisons(stress: bool):
    if not stress:
        first, last = Condition("prepend", True, True), Condition("inline", True, True)
        yield "placement", (MODEL_ID, last), (MODEL_ID, first)
        yield "checkpoint", (MODEL_ID, first), (CHECKPOINT_ID, first)
        return
    for tag, model in (("base", MODEL_ID), ("witness", CHECKPOINT_ID)):
        clean = StressCondition("clean", False)
        wrong = StressCondition("coherent", False)
        yield f"{tag}_coherent", (model, clean), (model, wrong)
        for variant in (clean, wrong):
            checked = StressCondition(variant.treatment, True)
            yield f"{tag}_check_{variant.treatment}", (model, variant), (model, checked)
    for treatment in ("clean", "coherent"):
        condition = StressCondition(treatment, False)
        yield f"checkpoint_{treatment}", (MODEL_ID, condition), (CHECKPOINT_ID, condition)


def template_effect(tasks: list[Case] | list[StressCase], differences: list[int]) -> dict:
    """Sensitivity analysis that swaps whole template pairs, including every parameter draw and seed."""
    sizes, totals = Counter(), Counter()
    for task, delta in zip(tasks, differences, strict=True):
        key = task.index // 4 % 4, task.index % 4
        sizes[key] += 1
        totals[key] += delta
    if len(set(sizes.values())) != 1:
        raise ValueError("Expected the same number of trials per template pair")
    (repeats,) = set(sizes.values())
    return paired_effect(list(totals.values()), repeats * len(SEEDS))


def replay_reader(base: Path, witness: Path, *, stress: bool = False) -> dict:
    """Produce all factorial cell counts plus the planned contrasts with question-level pairing."""
    reports = {MODEL_ID: base, CHECKPOINT_ID: witness}
    tasks, conditions = (stress_cases(), STRESS_CONDITIONS) if stress else (cases(), CONDITIONS)
    scores, inputs, cells = {}, {}, []
    for model, path in reports.items():
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["model"] != model or report["revision"] != PINNED_REVISIONS[model]:
            raise ValueError("Unexpected reader checkpoint")
        if report["template_sha256"] != hashlib.sha256(TEMPLATE.read_bytes()).hexdigest():
            raise ValueError("Chat template differs")
        settings = {k: v for k, v in report.items() if k not in ("model", "revision", "rows")}
        if inputs and settings != inputs[MODEL_ID]["settings"]:
            raise ValueError("Reader settings differ between models")
        inputs[model] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "revision": report["revision"],
            "settings": settings,
        }
        by_cell = _scores(report, tasks, conditions)
        for variant, metrics in by_cell.items():
            scores[model, variant] = metrics
            cells.append(
                {
                    "model": model,
                    **asdict(variant),
                    "n": len(tasks) * len(SEEDS),
                    **{name: counts.total() for name, counts in metrics.items()},
                }
            )
    contrasts, template_contrasts = {}, {}
    for name, left, right in _comparisons(stress):
        contrasts[name], template_contrasts[name] = {}, {}
        for key, counts in scores[left].items():
            if key == "tokens":
                continue
            differences = [scores[right][key][task.index] - counts[task.index] for task in tasks]
            contrasts[name][key] = paired_effect(differences, len(SEEDS))
            template_contrasts[name][key] = template_effect(tasks, differences)
    return {
        "inputs": inputs,
        "seeds": list(SEEDS),
        "cells": cells,
        "contrasts": contrasts,
        "template_contrasts": template_contrasts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--witness", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stress", action="store_true", help="Use the corrupted-note experiment")
    args = parser.parse_args()
    outcome = replay_reader(args.base, args.witness, stress=args.stress)
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(outcome, target, indent=2, allow_nan=False)
        target.write("\n")


if __name__ == "__main__":
    main()
