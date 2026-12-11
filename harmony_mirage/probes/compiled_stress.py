"""Challenge the ten extracted programs on unused answer functions."""

import argparse
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import count
from pathlib import Path

from harmony_mirage import families
from harmony_mirage.independent_oracle import solve
from harmony_mirage.paired import read_report
from harmony_mirage.proximity import digest as text_digest
from harmony_mirage.sandbox import score
from harmony_mirage.separation import key

from . import progress
from .binding_stress import TILING, tilings_available
from .compiled import Library
from .library_stress import GAMES, exclusions, games_available
from .score_probe import digest

BANK = "65a141cb81d5dae8e74ab4a6105c410e4381cddf4f906f405efa41b97ff364b1"


@cache
def load(tasks, archive):
    if digest(archive) != BANK:
        raise ValueError("Unexpected program bank")
    return Library.fit(tasks, read_report(archive))[0]


def draw(args):
    name, i = args
    task = families._samplers[name](random.Random(f"compiled-stress-20261211/{name}/{i}"), i)
    return name, i, key((name, task.params)), task


def fresh(executor, name, needed, excluded):
    seen = set(excluded)
    for start in count(0, 256):
        samples = executor.map(draw, ((name, i) for i in range(start, start + 256)), chunksize=8)
        for sample in samples:
            if sample[2] in seen:
                continue
            yield sample
            seen.add(sample[2])
            needed -= 1
            if not needed:
                return
        if start > 100000:
            raise ValueError("Unable to find unused functions")


def assess(args):
    tasks, archive, checker, (name, i, function, item) = args
    solver = load(tasks, archive)
    group, code = solver.respond(item.prompt)
    answer = solve(name, item.target_n, item.params)
    if answer != item.solver(item.target_n, **item.params):
        raise ValueError("Oracles disagree")
    status = checker(code, answer).status if code else "abstain"
    return {
        "function": function,
        "draw": i,
        "prompt_sha256": text_digest(item.prompt),
        "group": group,
        "program_sha256": text_digest(code) if code else None,
        "status": status,
    }


def stress(tasks, archive, design, earlier, workers, checker=score):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        excluded = exclusions(pool, tasks, design)
        finite = {GAMES: games_available(excluded), TILING: tilings_available(excluded)}
        prev = set()
        for name in ("stress", "extension_stress"):
            old = read_report(earlier / (name + ".json.gz"))["families"]
            prev.update(r["function"] for family, rows in old.items() if family not in finite for r in rows["records"])
        if len(prev) != 20480 or prev & excluded:
            raise ValueError("Changed prior stress panels")
        counts = {family: len(keys) for family, keys in finite.items()}
        counts["non_linear_count"] = 512
        sizes = {f: counts.get(f, 2048) for f in families.ALL_FAMILIES}
        reports = {}
        done = 0
        for family, n in sizes.items():
            progress("::clab::phase", family, n)
            chosen = list(fresh(pool, family, n, excluded | prev))
            if family in finite and {x[2] for x in chosen} != finite[family]:
                raise ValueError("Incomplete finite panel")
            rows = []
            for result in pool.map(assess, ((tasks, archive, checker, item) for item in chosen), chunksize=6):
                rows.append(result)
                done += 1
                if done % 128 == 0 or done == sum(sizes.values()):
                    progress(f"::clab::progress {done}/{sum(sizes.values())}")
            status = Counter(r["status"] for r in rows)
            reports[family] = {"size": n, "status": status, "records": rows}
            progress(family, status)
    return {
        "archive": digest(archive),
        "design": digest(design),
        "excluded": len(excluded),
        "additional_excluded": len(prev),
        "families": reports,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("tasks", "archive", "design", "earlier", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    report = stress(args.tasks, args.archive, args.design, args.earlier, args.workers)
    args.output.write_text(json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n")
