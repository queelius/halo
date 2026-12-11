"""Test numerical parameter transfer on unseen walks, polynomial sums and tilings."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product
from pathlib import Path

from harmony_mirage.independent_oracle import solve
from harmony_mirage.proximity import digest as text_sha256
from harmony_mirage.separation import key

from . import progress
from .binding_library import BINDINGS, complete, describe, paired_prediction, setup
from .library_stress import exclusions, fresh

TILING = "perturbed_tiling"


def tilings_available(excluded):
    rules = ["staggered_allowed", "no_adj_same_vert", "even_horiz"]
    choices = (range(1, 4), range(2, 5), range(1, 4), range(3), rules)
    params = ("c1", "c2", "c3", "c4", "rule")
    possibilities = {key((TILING, dict(zip(params, opts, strict=True)))) for opts in product(*choices)}
    return possibilities - excluded


@cache
def inputs(root, prior, extension):
    return complete(setup(root, prior, extension))


def evaluate(args):
    paths, (name, index, function, item) = args
    result, answer, changed = paired_prediction(item.prompt, inputs(*paths))
    result.update(
        draw_index=index,
        function=function,
        prompt_sha256=text_sha256(item.prompt),
    )
    expected = solve(name, item.target_n, item.params)
    if expected != item.solver(item.target_n, **item.params):
        raise ValueError("Incorrect target")
    result["correct"] = answer == expected
    result["aligned_correct"] = changed == expected
    return result


def stress(paths, tasks, design, workers):
    reports = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        excluded = exclusions(pool, tasks, design)
        tilings = tilings_available(excluded)
        plan = {TILING: len(tilings), "poly_weighted_sum": 4096, "twisted_walk": 12288}
        total, done = sum(plan.values()), 0
        for name, count in plan.items():
            progress("::clab::phase", name, count)
            chosen = list(fresh(pool, name, count, excluded))
            if name == TILING and {x[2] for x in chosen} != tilings:
                raise ValueError("Incomplete tiling panel")
            rows = []
            for result in pool.map(evaluate, ((paths, c) for c in chosen), chunksize=8):
                rows.append(result)
                done += 1
                if done % 128 == 0 or done == total:
                    progress(f"::clab::progress {done}/{total}")
            summary = describe(rows)
            summary["errors"] = Counter(str(r["shift"]) for r in rows if not r["correct"] and r["status"] == "integer")
            summary["attempts"] = Counter(str(r["shift"]) for r in rows if r["status"] == "integer")
            reports[name] = {"summary": summary, "records": rows}
            progress(name, summary)
    return {"fit": BINDINGS, "excluded": len(excluded), "families": reports}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "prior", "extension", "tasks", "design", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    result = stress((args.root, args.prior, args.extension), args.tasks, args.design, args.workers)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
