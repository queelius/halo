"""Replay saved Gemma reports, with arithmetic references and a paired test that groups draws by question."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from functools import cache
from pathlib import Path

from witness_rl import MODEL_ID, MODEL_REVISION
from witness_rl.ast_witness import verify_equations
from witness_rl.data import Item, load_splits
from witness_rl.eval import SPLITS
from witness_rl.operations import Counts, load_references, operation_counts
from witness_rl.rewards import exact_match

Scores = dict[str, dict[str, Counter[str]]]


def reader_diagnostics(text: str, answer: str) -> dict[str, bool]:
    """Change only answer extraction. Labels are selected before looking at the reference answer."""
    lines = text.rstrip().splitlines()
    labels = [line for line in lines if line.strip().casefold().startswith("final answer:")]
    if lines and lines[-1].strip() == "</note>":
        lines.pop()
    return {
        "remove_note": exact_match("\n".join(lines), answer),
        "last_label": bool(labels) and exact_match(labels[-1], answer),
        "multiple_labels": len(labels) > 1,
    }


def _add_draw(distribution: dict[int, int], weights: dict[int, int]) -> dict[int, int]:
    sums = defaultdict(int)
    for value, count in distribution.items():
        for delta, weight in weights.items():
            sums[value + delta] += count * weight
    return sums


@cache
def _percentiles(histogram: tuple[tuple[int, int], ...]) -> tuple[int, int]:
    # Convolve n empirical draws with replacement. The small support permits integer counts.
    weights = dict(histogram)
    n = sum(weights.values())
    sums = {0: 1}
    for _ in range(n):
        sums = _add_draw(sums, weights)
    cumulative, total = 0, n**n
    low = None
    for value, count in sorted(sums.items()):
        cumulative += count
        if low is None and 40 * cumulative >= total:
            low = value
        if 40 * cumulative >= 39 * total:
            return low, value
    raise ArithmeticError("Inconsistent bootstrap mass")


def paired_effect(differences: Sequence[int], draws: int) -> dict:
    """Use all draws per question together for the two-sided exact sign flip and 95% percentile bootstrap."""
    if not differences or draws <= 0 or any(type(d) is not int or abs(d) > draws for d in differences):
        raise ValueError("Expected one paired difference of success counts per question")
    total = sum(differences)
    scale = draws * len(differences)
    null = {0: 1}
    for delta in differences:
        if delta:
            null = _add_draw(null, {delta: 1, -delta: 1})
    tail = sum(count for value, count in null.items() if abs(value) >= abs(total))
    low, high = _percentiles(tuple(sorted(Counter(differences).items())))
    return {
        "delta": total / scale,
        "p": tail / sum(null.values()),
        "ci95": [low / scale, high / scale],
        "items": len(differences),
        "improved": sum(d > 0 for d in differences),
        "worsened": sum(d < 0 for d in differences),
    }


def _metrics(row: dict, item: Item, reference: Counts | None) -> dict[str, bool]:
    text = row["completion"]
    values = {"tag_echo": text.lstrip().startswith("<")}
    if row["split"] == "cloze":
        values["exact_match"] = text.strip().rstrip(".!?").casefold() == item.answer.casefold()
    else:
        correct = exact_match(text, item.answer)
        audit = verify_equations(text)
        valid = audit.all_verified
        slips = audit.n_slips
        if item.stage1_answer is not None:
            writer = row["writer_note"]
            writer_audit = verify_equations(writer)
            if row["writer_audit"] != writer_audit.to_dict():
                raise ValueError(f"Recorded writer audit differs on {item.id}")
            values["writer_exact_match"] = exact_match(writer, item.stage1_answer)
            valid = valid and values["writer_exact_match"] and writer_audit.all_verified
            slips += writer_audit.n_slips
            values.update(reader_diagnostics(text, item.answer))
        values.update(exact_match=correct, ast_verified_exact=valid and correct, slip=slips > 0)
        if slips != row["n_slips"] or row["reader_audit"] != audit.to_dict():
            raise ValueError(f"Recorded audit differs on {item.id}")
        if reference is not None:
            equations = (line for line in text.splitlines() if "=" in line)
            values["operation_match"] = valid and correct and operation_counts(equations, item.answer) == reference
    for name in ("tag_echo", "exact_match", "ast_verified_exact", "writer_exact_match"):
        if values.get(name) != row.get(name):
            raise ValueError(f"Recorded {name} differs on {item.id}")
    return values


def collect_scores(report: dict, splits: dict[str, list[Item]], references: dict[str, Counts | None]) -> Scores:
    """Require one prediction per evaluated question and generation seed. Recompute scores from text."""
    seeds = report["seeds"]
    if not seeds or any(type(seed) is not int for seed in seeds) or len(seeds) != len(set(seeds)):
        raise ValueError("Expected distinct generation seeds")
    items = {(split, it.id): it for split in SPLITS for it in splits[f"eval_{split}"]}
    missing = {(split, key, seed) for split, key in items for seed in seeds}
    scores = {split: defaultdict(Counter) for split in SPLITS}
    for row in report["items"]:
        split, item_id, seed = row["split"], row["id"], row["seed"]
        key = (split, item_id, seed)
        if key not in missing or row["source"] != items[split, item_id].source:
            raise ValueError(f"Unexpected or duplicate observation {key}")
        missing.remove(key)
        if type(row["tokens"]) is not int or row["tokens"] < 0:
            raise ValueError(f"Invalid token count on {item_id}")
        values = _metrics(row, items[split, item_id], references.get(item_id))
        for name, value in values.items():
            scores[split][name][item_id] += int(value)
        scores[split]["tokens"][item_id] += row["tokens"]
    if missing:
        raise ValueError(f"Missing {len(missing)} observations")
    return scores


def _summary(scores: Scores, draws: int) -> dict:
    return {
        split: {metric: {"sum": counts.total(), "n": len(counts) * draws} for metric, counts in metrics.items()}
        for split, metrics in scores.items()
    }


def _compare(baseline: Scores, candidate: Scores, draws: int) -> dict:
    comparisons = {}
    for split, metrics in baseline.items():
        comparisons[split] = {}
        for name, before in metrics.items():
            if name == "tokens":
                continue
            after = candidate[split][name]
            if before.keys() != after.keys():
                raise ValueError(f"Unpaired questions in {split} {name}")
            comparisons[split][name] = paired_effect([after[key] - value for key, value in before.items()], draws)
    return comparisons


def replay(gsm8k: Path, svamp: Path, pairs: Sequence[Sequence[Path]]) -> dict:
    """Summarize paired completed runs and preserve digests of every input."""
    paths = dict.fromkeys(path for pair in pairs for path in pair)
    reports = {path: json.loads(path.read_text(encoding="utf-8")) for path in paths}
    conditions = [
        {key: report[key] for key in ("data_seed", "max_tokens", "seeds", "temperature")}
        for report in reports.values()
    ]
    if not conditions or any(c != conditions[0] for c in conditions):
        raise ValueError("Expected one shared sampling configuration")
    splits = load_splits(seed=conditions[0]["data_seed"])
    references = load_references(gsm8k, svamp, splits)
    draws = len(conditions[0]["seeds"])
    names, scores, summaries = {}, {}, {}
    for path, report in reports.items():
        if report["model"] == MODEL_ID and report["model_revision"] != MODEL_REVISION:
            raise ValueError("Unexpected base revision")
        name = f"base_{report['placement']}" if report["model"] == MODEL_ID else Path(report["model"]).name
        if name in summaries:
            raise ValueError(f"Ambiguous run name {name}")
        names[path] = name
        scores[path] = collect_scores(report, splits, references)
        summaries[name] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "splits": _summary(scores[path], draws),
        }
    return {
        "conditions": conditions[0],
        "references": {
            "gsm8k_sha256": hashlib.sha256(gsm8k.read_bytes()).hexdigest(),
            "svamp_sha256": hashlib.sha256(svamp.read_bytes()).hexdigest(),
            "excluded": [item for item, counts in references.items() if counts is None],
        },
        "runs": summaries,
        "contrasts": [
            {"left": names[a], "right": names[b], "splits": _compare(scores[a], scores[b], draws)} for a, b in pairs
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gsm8k", type=Path, required=True, help="GSM8K test.jsonl from the pinned openai revision")
    parser.add_argument("--svamp", type=Path, required=True, help="SVAMP test.json from the pinned ChilleD revision")
    parser.add_argument(
        "--pair", nargs=2, type=Path, action="append", required=True, metavar=("BASELINE", "CANDIDATE")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.gsm8k, args.svamp, args.pair)
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(result, target, indent=2, allow_nan=False)
        target.write("\n")


if __name__ == "__main__":
    main()
