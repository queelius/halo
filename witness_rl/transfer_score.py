"""Replay the predeclared comparison, retaining six draws per item and all items per template."""

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import combinations, product
from pathlib import Path

from witness_rl import CHECKPOINT_ID, MODEL_ID, LocalCheckpoint, identity
from witness_rl.eval import TEMPLATE
from witness_rl.reader import SEEDS, Case
from witness_rl.reader_score import reader_metrics
from witness_rl.reader_stress import StressCase
from witness_rl.reader_transfer import CONDITIONS, make_pairs
from witness_rl.replay import paired_effect, replay
from witness_rl.replication import SAMPLING


def _draws():
    for pair, variant, seed in product(make_pairs(), CONDITIONS, SEEDS):
        yield {
            "index": pair.index,
            **asdict(variant),
            "seed": seed,
            "prompt_sha256": hashlib.sha256(variant.prompt(pair).encode("utf-8")).hexdigest(),
        }


def collect(rows: list[dict]) -> dict:
    problems = {task.index: task for task in make_pairs()}
    staged = defaultdict(lambda: defaultdict(dict))
    for expected, row in zip(_draws(), rows, strict=True):
        if any(type(row[k]) is not type(v) or row[k] != v for k, v in expected.items()):
            raise ValueError("Draw does not match frozen input")
        if type(row["tokens"]) is not int or row["tokens"] < 0 or row["finish"] not in ("stop", "length"):
            raise ValueError("Invalid generation metadata")
        idx, side, seed = row["index"], row["side"], row["seed"]
        pair = problems[idx]
        cases = tuple(Case(idx, v.question, v.writer, v.reader, v.subtotal, v.answer) for v in pair.versions)
        metrics = reader_metrics(StressCase(cases[side], cases[1 - side]), row["completion"])
        version = pair.versions[side]
        visible = version.hidden if row["treatment"] == "required" else version.question
        # Retrospective diagnostics. Neither changes the predeclared final-line score.
        echo = visible in row["completion"]
        hidden_hit = metrics["last_label"] and not metrics["exact_match"]
        metrics.update(
            question_echo=echo,
            correct_label_only=hidden_hit,
            correct_label_only_with_echo=hidden_hit and echo,
            truncated=row["finish"] == "length",
            tokens=row["tokens"],
        )
        staged[row["treatment"]][idx, seed][side] = metrics

    output = {}
    for treatment, draws in staged.items():
        by_metric = defaultdict(Counter)
        for (idx, _), pair in draws.items():
            left, right = pair[0], pair[1]
            for name in left:
                by_metric[name][idx] += int(left[name]) + int(right[name])
                if name != "tokens":
                    by_metric[f"both_{name}"][idx] += int(left[name] and right[name])
        output[treatment] = by_metric
    return output


def n_draws(name: str) -> int:
    return (1 if name.startswith("both_") else 2) * len(SEEDS)


def summarize(counts: dict) -> dict:
    return {
        t: {k: {"sum": v.total(), "n": len(v) * n_draws(k)} for k, v in metrics.items()}
        for t, metrics in counts.items()
    }


def compare(before: dict, after: dict) -> dict:
    tasks = make_pairs()
    sizes = Counter(t.family for t in tasks)
    (size,) = set(sizes.values())
    output = {}
    for treatment, metrics in before.items():
        output[treatment] = {}
        for k, left in metrics.items():
            if k == "tokens":
                continue
            right = after[treatment][k]
            delta = [right[t.index] - left[t.index] for t in tasks]
            by_family = Counter()
            for task, value in zip(tasks, delta, strict=True):
                by_family[task.family] += value
            output[treatment][k] = {
                "item": paired_effect(delta, n_draws(k)),
                "family": paired_effect(list(by_family.values()), size * n_draws(k)),
                "family_changes": {str(i): by_family[i] for i in sorted(by_family)},
            }
    return output


def replay_paired(folder: Path, gsm: Path, svamp: Path, *, candidate: LocalCheckpoint | None = None) -> dict:
    """Check each identity, runtime and prompt before comparing both orientations together."""
    arms = {"base": MODEL_ID, "witness": CHECKPOINT_ID}
    if candidate is not None:
        arms["candidate"] = candidate
    paths, counts, scores = {}, {}, {}
    conditions = None
    for arm, model in arms.items():
        paths[arm] = folder / arm / "heldout.json"
        heldout = json.loads(paths[arm].read_text())
        transfer = folder / arm / "transfer.json"
        report = json.loads(transfer.read_text())
        rows = report.pop("rows")
        if heldout["runtime"] != report or (heldout["model"], heldout["model_revision"]) != identity(model):
            raise ValueError("Unmatched transfer and original held-outs")
        if (report.pop("model"), report.pop("revision")) != identity(model):
            raise ValueError("Incorrect model identity")
        if (
            report["sampling"] != SAMPLING
            or report["template_sha256"] != hashlib.sha256(TEMPLATE.read_bytes()).hexdigest()
        ):
            raise ValueError("Unmatched decoding or template")
        if conditions is not None and conditions != report:
            raise ValueError("Unmatched inference stack")
        if heldout["placement"] != "prepend" or heldout["seeds"] != list(SEEDS) or heldout["data_seed"] != 42:
            raise ValueError("Incorrect held-out configuration")
        conditions = report
        counts[arm] = collect(rows)
        scores[arm] = {
            "model": list(identity(model)),
            "sha256": hashlib.sha256(transfer.read_bytes()).hexdigest(),
            "cells": summarize(counts[arm]),
        }
    contrasts = list(combinations(arms, 2))
    return {
        "heldout": replay(gsm, svamp, [(paths[a], paths[b]) for a, b in contrasts]),
        "transfer": {
            "conditions": conditions,
            "arms": scores,
            "contrasts": [{"left": a, "right": b, "effects": compare(counts[a], counts[b])} for a, b in contrasts],
        },
    }


def agreement(first: dict, second: dict) -> dict:
    """Descriptive repeatability on already verified held-outs. No independence assumption across runs."""
    if first["runtime"] != second["runtime"]:
        raise ValueError("Reported device or generation settings differ")
    fields = ("split", "id", "source", "seed")
    results = defaultdict(Counter)
    for left, right in zip(first["items"], second["items"], strict=True):
        if any(left[k] != right[k] for k in fields):
            raise ValueError("Mismatched observations in repeatability analysis")
        cell = results[left["split"]]
        cell["n"] += 1
        cell["same_reader"] += left["completion"] == right["completion"]
        cell["same_record"] += left == right
        if "writer_note" in left:
            cell["same_writer"] += left["writer_note"] == right["writer_note"]
        for metric in ("exact_match", "ast_verified_exact"):
            if metric in left:
                cell[f"{metric}_gained"] += int(right[metric] and not left[metric])
                cell[f"{metric}_lost"] += int(left[metric] and not right[metric])
    return dict(results)
