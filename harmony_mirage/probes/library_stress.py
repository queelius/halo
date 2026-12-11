"""Stress the previously fitted public program library on unused same-family functions."""

import argparse
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import cache
from itertools import combinations
from pathlib import Path

from harmony_mirage import families, program_library
from harmony_mirage.independent_oracle import solve
from harmony_mirage.proximity import digest as text_sha256
from harmony_mirage.separation import key

from . import progress
from .pool import DESIGN
from .probe_tasks import Task
from .prospective import REFERENCE_SHA256, initial, prior
from .score_probe import digest

FIT = "82b95bbce1065a73942acc79141d7165f05e61a342bd45cd5bec5dd1c7732ff4"
GAMES = "nim_period_game"


def games_available(excluded):
    possibilities = {
        key((GAMES, {"moves": list(moves), "misere": mode}))
        for moves in combinations(range(1, 13), 3)
        for mode in (False, True)
    }
    return possibilities - excluded


def draw(pair):
    name, i = pair
    rng = random.Random(f"library-sensitivity-20261211/{name}/{i}")
    task = families._samplers[name](rng, i)
    return name, i, key((name, task.params)), task


def fresh(pool, name, count, exclude):
    seen = set(exclude)
    pending = count
    i = 0
    while pending:
        batch = min(pending if name != GAMES else max(64, pending), 256)
        for entry in pool.map(draw, [(name, j) for j in range(i, i + batch)], chunksize=8):
            if entry[2] not in seen:
                seen.add(entry[2])
                yield entry
                pending -= 1
                if pending == 0:
                    break
        i += batch
        if i >= 100_000:
            raise ValueError("Failed to draw enough unused functions")


@cache
def library(root, fit):
    data = json.loads(fit.read_bytes())
    return program_library.load_examples(root), [
        program_library.Candidate(**{**c, "rule": program_library.Rule(c["rule"])}) for c in data["qualified"]
    ]


def test_one(args):
    root, fit, (name, index, key_hash, item) = args
    examples, trained = library(root, fit)
    choice = program_library.retrieve(examples, trained, item.prompt)
    result = {"draw_index": index, "function": key_hash, "prompt_sha256": text_sha256(item.prompt)}
    if choice is not None:
        source, code = choice
        result.update(asdict(source))
        result["program_sha256"] = text_sha256(code)
        value = program_library.run(code)
        result["status"] = value.status if isinstance(value, program_library.Verdict) else "integer"
    else:
        value = None
        result["status"] = "abstain"
    expected = solve(name, item.target_n, item.params)
    if expected != item.solver(item.target_n, **item.params):
        raise ValueError("Incorrect target")
    result["correct"] = value == expected
    return result


def exclusions(pool, tasks, design):
    if digest(tasks) != REFERENCE_SHA256 or digest(design) != DESIGN:
        raise ValueError("Changed prior inputs")
    records = [Task(**json.loads(s)) for s in tasks.read_text().splitlines()]
    progress("::clab::phase excluding all earlier answer functions")
    excluded = {f for group in pool.map(initial, families.SPLITS) for _, f in group}
    excluded.update(f for _, f in pool.map(prior, (t for t in records if t.panel == "alternate"), chunksize=5))
    excluded.update(json.loads(design.read_bytes())["functions"].values())
    if len(excluded) != 1246:
        raise ValueError("Wrong prior panel")
    return excluded


def stress(root, fit, tasks, design, workers):
    if digest(fit) != FIT:
        raise ValueError("Changed fit")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        excluded = exclusions(pool, tasks, design)
        games = games_available(excluded)
        plan = {GAMES: len(games), "modular_diophantine": 4096, "twisted_walk": 4096}
        reports = {}
        total = sum(plan.values())
        done = 0
        for name, count in plan.items():
            progress("::clab::phase", name, count)
            chosen = list(fresh(pool, name, count, excluded))
            if name == GAMES and {x[2] for x in chosen} != games:
                raise ValueError("Incomplete game panel")
            rows = []
            for value in pool.map(test_one, ((root, fit, c) for c in chosen), chunksize=4):
                rows.append(value)
                done += 1
                if done % 128 == 0 or done == total:
                    progress(f"::clab::progress {done}/{total}")
            summary = {
                "n": len(rows),
                "status": Counter(r["status"] for r in rows),
                "correct": sum(r["correct"] for r in rows),
            }
            reports[name] = {"summary": summary, "records": rows}
            progress(name, summary)
    return {"fit": FIT, "excluded": len(excluded), "families": reports}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("fit", type=Path)
    p.add_argument("tasks", type=Path)
    p.add_argument("design", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    result = stress(args.root, args.fit, args.tasks, args.design, args.workers)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
