"""Compare exact-output scores by resampling whole tasks with all their seeds together."""

import argparse
import gzip
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TaskPair:
    split: str
    family: str
    task_id: str
    draws: int
    baseline: int
    trained: int

    @property
    def delta(self) -> int:
        return self.trained - self.baseline


def _index(samples: Iterable[dict]) -> dict[tuple[str, int], dict]:
    index = {}
    for sample in samples:
        key = sample["task_id"], sample["seed"]
        if key in index:
            raise ValueError(f"Repeated task and seed: {key}")
        if not isinstance(sample["exact"], bool):
            raise ValueError(f"Nonbinary answer for {key}")
        index[key] = sample
    return index


def pairs(baseline: Sequence[dict], trained: Sequence[dict]) -> list[TaskPair]:
    """Pair on task and seed, checking the prompt identity and common seed panel."""
    left, right = _index(baseline), _index(trained)
    if not left or left.keys() != right.keys():
        raise ValueError("The two evaluations must cover the same nonempty set of task-seed pairs")
    tasks = sorted({t for t, _ in left})
    seeds = sorted({s for _, s in left})
    if len(left) != len(tasks) * len(seeds):
        raise ValueError("All tasks must have the same seed panel")
    result = []
    for task in tasks:
        first = left[task, seeds[0]]
        a = b = 0
        for seed in seeds:
            x, y = left[task, seed], right[task, seed]
            for field in ("split", "family", "prompt_sha256"):
                if x[field] != first[field] or y[field] != first[field]:
                    raise ValueError(f"{field} differs on task {task}")
            a += x["exact"]
            b += y["exact"]
        result.append(TaskPair(first["split"], first["family"], task, len(seeds), a, b))
    return result


def _convolve(counts: dict[int, int], events: Counter[int]) -> dict[int, int]:
    result = defaultdict(int)
    for total, n in counts.items():
        for value, multiplicity in events.items():
            result[total + value] += n * multiplicity
    return result


def randomization(deltas: Sequence[int]) -> float:
    """Return the exact two-sided sign-flip p-value under within-task exchangeability."""
    counts = {0: 1}
    for x in deltas:
        if x:
            counts = _convolve(counts, Counter((x, -x)))
    observed = abs(sum(deltas))
    return sum(n for x, n in counts.items() if abs(x) >= observed) / sum(counts.values())


def _bootstrap(tasks: Sequence[TaskPair]) -> tuple[int, int]:
    """Enumerate the paired task bootstrap total by convolution, preserving each split by family count."""
    groups = defaultdict(list)
    for task in tasks:
        groups[task.split, task.family].append(task.delta)
    counts = {0: 1}
    for values in groups.values():
        events = Counter(values)
        for _ in values:
            counts = _convolve(counts, events)
    total = sum(counts.values())

    def percentile(numerator):
        seen = 0
        for value in sorted(counts):
            seen += counts[value]
            if seen * 40 >= numerator * total:
                return value
        raise ValueError("Empty bootstrap distribution")

    return percentile(1), percentile(39)


def compare(tasks: Sequence[TaskPair]) -> dict:
    """Summarize the observed gain and coverage of the complete panel, conditional on its task mix."""
    if not tasks or len({t.draws for t in tasks}) != 1 or tasks[0].draws < 1:
        raise ValueError("Expected a nonempty panel with the same positive draw count on every task")
    draws = sum(t.draws for t in tasks)
    delta = [t.delta for t in tasks]
    coverage = [int(t.trained > 0) - int(t.baseline > 0) for t in tasks]
    return {
        "tasks": len(tasks),
        "draws": draws,
        "baseline_correct": sum(t.baseline for t in tasks),
        "trained_correct": sum(t.trained for t in tasks),
        "delta_pp": 100 * sum(delta) / draws,
        "task_bootstrap_95_pp": [100 * x / draws for x in _bootstrap(tasks)],
        "paired_task_p": randomization(delta),
        "more_correct": sum(d > 0 for d in delta),
        "less_correct": sum(d < 0 for d in delta),
        "solved_at_least_once": {
            "baseline": sum(t.baseline > 0 for t in tasks),
            "trained": sum(t.trained > 0 for t in tasks),
            "gains": coverage.count(1),
            "losses": coverage.count(-1),
            "paired_task_p": randomization(coverage),
        },
    }


def read_report(path: Path) -> dict:
    source = path.read_bytes()
    return json.loads(gzip.decompress(source) if path.suffix == ".gz" else source)


def describe(report):
    rows = report["samples"]
    return {
        "correct": sum(r["exact"] for r in rows),
        "total": len(rows),
        "generated": sum(r["completion_tokens"] for r in rows),
        "mean_generated": sum(r["completion_tokens"] for r in rows) / len(rows),
        "reached_limit": sum(r["finish_reason"] == "length" for r in rows),
    }


def syntax_breakdown(baseline: Sequence[dict], trained: Sequence[dict]) -> list[dict]:
    """Partition paired draws by the two syntax flags, both measured after generation."""
    pairs(baseline, trained)
    left, right = _index(baseline), _index(trained)
    outcomes = defaultdict(list)
    for key, x in left.items():
        y = right[key]
        for record in (x, y):
            if type(record["syntax_ok"]) is not bool or (record["exact"] and not record["syntax_ok"]):
                raise ValueError(f"Inconsistent syntax flag for {key}")
        outcomes[x["syntax_ok"], y["syntax_ok"]].append((x["exact"], y["exact"]))
    return [
        {
            "baseline_syntax_ok": a,
            "trained_syntax_ok": b,
            "draws": len(rows),
            "baseline_correct": sum(x for x, _ in rows),
            "trained_correct": sum(y for _, y in rows),
        }
        for (a, b), rows in sorted(outcomes.items())
    ]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("trained", type=Path)
    args = parser.parse_args(argv)
    left, right = (read_report(p) for p in (args.baseline, args.trained))
    for option in ("temperature", "top_p", "max_tokens", "max_model_len"):
        if left[option] != right[option]:
            raise ValueError(f"Evaluation conditions differ for {option}")
    tasks = pairs(left["samples"], right["samples"])
    report = {"overall": compare(tasks)}
    if all("completion_tokens" in r and "finish_reason" in r for x in (left, right) for r in x["samples"]):
        report["usage"] = {"baseline": describe(left), "trained": describe(right)}
    if all("syntax_ok" in r for x in (left, right) for r in x["samples"]):
        report["syntax_breakdown"] = syntax_breakdown(left["samples"], right["samples"])
    for axis in ("split", "family"):
        groups = defaultdict(list)
        for item in tasks:
            groups[getattr(item, axis)].append(item)
        report[axis] = {label: compare(group) for label, group in groups.items()}
    sys.stdout.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
