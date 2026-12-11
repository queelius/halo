"""Compare joint-library abstention, one-call accuracy and fixed library-first fallbacks."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from harmony_mirage.paired import TaskPair, compare, pairs, read_report

from .binding_library import BINDINGS, describe
from .binding_library import report as describe_panel
from .library_stress import FIT
from .pool import ALL_MODELS, FULL
from .report import index
from .select import load


@dataclass(frozen=True)
class Cost:
    generated: int
    prompt: int | None = None


def prior_cost(rows):
    generated = Counter()
    for r in rows:
        generated[r["task_id"]] += r["completion_tokens"]
    return {k: Cost(v) for k, v in generated.items()}


class Library(StrEnum):
    LITERAL = "literal"
    BINDINGS = "bindings"
    ALIGNED = "aligned"


def library(folder, label, mode=Library.LITERAL):
    record = read_report(folder / (label + ".json.gz"))
    if record["library_sha256"] != FIT:
        raise ValueError("Different program library")
    rows = {r["task_id"]: r for r in record["records"]}
    if len(rows) != len(record["records"]):
        raise ValueError("Duplicate library task")
    if mode != Library.LITERAL:
        extra = read_report(folder / ("extension_" + label + ".json.gz"))
        if extra["fit"] != BINDINGS or extra["summary"] != describe_panel(extra["records"]):
            raise ValueError("Different extension")
        if [x["task_id"] for x in extra["records"]] != list(rows):
            raise ValueError("Wrong extension coverage")
        prefix = "aligned_" if mode == Library.ALIGNED else ""
        for x in extra["records"]:
            previous = rows[x["task_id"]]
            if (x["family"], x["prompt_sha256"]) != (previous["family"], previous["prompt_sha256"]):
                raise ValueError("Changed input")
            literal = previous["arms"]["joint"]
            if literal["status"] != "abstain" and (
                x["stage"] != "original" or any(x[k] != v for k, v in literal.items())
            ):
                raise ValueError("Changed first-stage program")
            previous["arms"]["joint"] = {k: x[prefix + k] for k in ("status", "correct")}
    return rows


def compare_against_fallback(rows, baseline, trained, programs, mode="joint"):
    if (
        {p.task_id for p in rows} != baseline.keys()
        or baseline.keys() != trained.keys()
        or baseline.keys() != programs.keys()
    ):
        raise ValueError("Mismatched program and model records")
    hybrid = []
    residual = []
    counts = Counter()
    by_family = defaultdict(Counter)
    for row in rows:
        task = programs[row.task_id]
        result = task["arms"][mode]
        answered = result["status"] == "integer"
        if row.family != task["family"] or (result["correct"] and not answered):
            raise ValueError("Invalid library result")
        counts[result["status"]] += 1
        by_family[row.family][result["status"]] += 1
        by_family[row.family]["correct"] += int(result["correct"])
        if answered:
            wins = int(result["correct"]) * row.draws
            hybrid.append(TaskPair(row.split, row.family, row.task_id, row.draws, wins, wins))
        else:
            residual.append(row)
            hybrid.append(row)

    def usage(costs):
        return {
            "model_calls": sum(p.draws for p in residual),
            "model_generated": sum(costs[p.task_id].generated for p in residual),
            "model_prompts": sum(costs[p.task_id].prompt for p in residual)
            if all(c.prompt is not None for c in costs.values())
            else None,
        }

    return {
        "library": {
            "status": counts,
            "correct": sum(v["correct"] for v in by_family.values()),
            "by_family": by_family,
        },
        "residual": compare(residual) if residual else None,
        "hybrid": compare(hybrid),
        "usage": {"base": usage(baseline), "trained": usage(trained)},
    }


def h200(folder, baseline, trained, mode=Library.LITERAL):
    raw = [read_report(p)["samples"] for p in (baseline, trained)]
    rows = pairs(*raw)
    programs = library(folder, "primary", mode)
    for r in raw[0]:
        if r["prompt_sha256"] != programs[r["task_id"]]["prompt_sha256"]:
            raise ValueError("Different user text")
    return compare_against_fallback(rows, prior_cost(raw[0]), prior_cost(raw[1]), programs)


def first(folder, initial, mode=Library.LITERAL):
    def table(name):
        x = read_report(initial / (name + "_low.json.gz"))
        if x["metadata"]["effort"] != "low":
            raise ValueError("Wrong effort")
        return index(r for r in x["samples"] if r["budget"] == FULL)

    base, after = table("base"), table("self")
    tasks = [
        TaskPair("development", r["family"], k, 1, int(r["exact"]), int(after[k]["exact"])) for k, r in base.items()
    ]
    return compare_against_fallback(
        tasks, prior_cost(base.values()), prior_cost(after.values()), library(folder, "first", mode)
    )


def second(folder, prospective, mode=Library.LITERAL):
    raw, _ = load(
        prospective, prospective / "design.json", "confirmation", prospective / "decision.json", models=ALL_MODELS
    )
    programs = library(folder, "second", mode)
    records = {}
    costs = {}
    for arm, table in raw.items():
        records[arm] = {}
        costs[arm] = {}
        for uid, row in table.items():
            single = row["policies"]["single/standard"]
            (call,) = single["calls"]
            records[arm][uid] = int(single["correct"])
            costs[arm][uid] = Cost(call["generated"], call["prompt"])
    result = {}
    for arm in records:
        if arm == "base":
            continue
        tasks = [
            TaskPair("confirmation", row["family"], uid, 1, records["base"][uid], records[arm][uid])
            for uid, row in raw["base"].items()
        ]
        result[arm] = compare_against_fallback(tasks, costs["base"], costs[arm], programs)
    return result


def stress(path):
    x = read_report(path)
    if x["fit"] != FIT or x["excluded"] != 1246:
        raise ValueError("Mismatched stress conditions")
    seen = set()
    results = {}
    for family, group in x["families"].items():
        records = group["records"]
        for row in records:
            if row["function"] in seen or (row["correct"] and row["status"] != "integer"):
                raise ValueError("Duplicate or invalid stress score")
            seen.add(row["function"])
        results[family] = {
            "n": len(records),
            "correct": sum(r["correct"] for r in records),
            "status": Counter(r["status"] for r in records),
        }
        if results[family] != group["summary"]:
            raise ValueError("Wrong summary")
    return results


def stress_extension(path):
    x = read_report(path)
    if x["fit"] != BINDINGS or x["excluded"] != 1246:
        raise ValueError("Wrong extension stress conditions")
    seen = set()
    results = {}
    for family, group in x["families"].items():
        records = group["records"]
        for row in records:
            if row["function"] in seen:
                raise ValueError("Repeated function")
            seen.add(row["function"])
            for prefix in ("", "aligned_"):
                if row[prefix + "correct"] and row[prefix + "status"] != "integer":
                    raise ValueError("Impossible successful abstention")
            changed = row["aligned_correct"] != row["correct"] or row["aligned_status"] != row["status"]
            if changed and (not row["shift"] or row["stage"] != "extension"):
                raise ValueError("Alignment changed a fixed prediction")
        if any(group["summary"][k] != v for k, v in describe(records).items()):
            raise ValueError("Changed extension summary")
        if family == "twisted_walk":
            if len(records) != 12288:
                raise ValueError("Wrong walk panel")
            for name, rows in (("exploratory", records[:8192]), ("fresh", records[8192:])):
                results[name] = {}
                for shift in (False, True):
                    filtered = [r for r in rows if r["shift"] is shift]
                    results[name][str(shift)] = describe(filtered)
        else:
            results[family] = describe(records)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--h200", nargs=2, type=Path, metavar=("BASE", "TRAINED"))
    p.add_argument("--initial", type=Path)
    p.add_argument("--prospective", type=Path)
    p.add_argument("--mode", type=Library, choices=tuple(Library), default=Library.LITERAL)
    args = p.parse_args()
    report = {"stress": stress(args.folder / "stress.json.gz"), "mode": args.mode}
    if args.mode != Library.LITERAL:
        report["extension_stress"] = stress_extension(args.folder / "extension_stress.json.gz")
    if args.h200:
        report["primary"] = h200(args.folder, *args.h200, mode=args.mode)
    if args.initial:
        report["development"] = first(args.folder, args.initial, args.mode)
    if args.prospective:
        report["confirmation"] = second(args.folder, args.prospective, args.mode)
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
