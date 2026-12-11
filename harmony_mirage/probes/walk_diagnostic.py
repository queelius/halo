"""Test a proposed explanation of the remaining walk failures without changing any answer."""

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from harmony_mirage import families
from harmony_mirage.independent_oracle import P, extrapolate, solve
from harmony_mirage.paired import read_report
from harmony_mirage.program_library import Pattern, run
from harmony_mirage.proximity import digest

from .binding_library import BINDINGS, complete, setup
from .bindings import instantiate
from .library_stress import draw

WALK = "twisted_walk"


def phantom(n, *, edges, forbidden_triples, start_node, target_nodes):
    """Compute the answer with a fictitious predecessor at step zero."""
    forbidden = set(map(tuple, forbidden_triples))
    values = [1 if u == start_node and (0, u, v) not in forbidden else 0 for u, v, _ in edges]
    prefix = [int(start_node in target_nodes)]
    for _ in range(63):
        end = [w * x % P for x, (_, _, w) in zip(values, edges, strict=True)]
        prefix.append(sum(y for y, (_, v, _) in zip(end, edges, strict=True) if v in target_nodes) % P)
        values = [
            sum(y for y, (u, v, _) in zip(end, edges, strict=True) if v == a and (u, v, b) not in forbidden) % P
            for a, b, _ in edges
        ]
    return extrapolate(prefix, n)


def check_case(example, plan, prompt, n, params, expected, record=None):
    code = instantiate(example, Pattern.parse(prompt), plan)
    value = run(code)
    if expected != solve(WALK, n, params) or value != phantom(n, **params):
        raise ValueError("Unexpected oracle or program result")
    wrong = value != expected
    if record and (
        record.get("aligned_program_sha256", record["program_sha256"]) != digest(code)
        or record["aligned_correct"] == wrong
    ):
        raise ValueError("Stress replay changed")
    trigger = any(u == 0 and v == params["start_node"] for u, v, _ in params["forbidden_triples"])
    return f"trigger={trigger},wrong={wrong}"


def audit(root, prior, extension, records, workers):
    data = read_report(records)
    if data["fit"] != BINDINGS or data["excluded"] != 1246:
        raise ValueError("Wrong stress panel")
    rows = data["families"][WALK]["records"]
    failing = {(r["arm"], r["index"]) for r in rows if not r["aligned_correct"]}
    if len(failing) != 1:
        raise ValueError("Failures are not confined to one program")
    (source,) = failing
    _, _, (pool, _, extended) = complete(setup(root, prior, extension))
    example = pool[source]
    (plan,) = [r["plan"] for r in extended if (r["arm"], r["index"]) == source]
    train = [t for t in families.get_split("train") if Pattern.parse(t.prompt).shape == example.pattern.shape]
    test = [r for r in rows if (r["arm"], r["index"]) == source]

    def replay(row):
        name, _, function, item = draw((WALK, row["draw_index"]))
        if name != WALK or function != row["function"] or digest(item.prompt) != row["prompt_sha256"]:
            raise ValueError("Wrong draw")
        return check_case(
            example, plan, item.prompt, item.target_n, item.params, item.solver(item.target_n, **item.params), row
        )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        original = Counter(check_case(example, plan, t.prompt, t.target_n, t.meta, t.answer) for t in train)
        later = Counter(executor.map(replay, test))
    return {"source": source, "training": original, "stress": later}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "prior", "extension", "stress"):
        p.add_argument(arg, type=Path)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    details = audit(args.root, args.prior, args.extension, args.stress, args.workers)
    sys.stdout.write(json.dumps(details, indent=2) + "\n")
