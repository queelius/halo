"""Freeze paired prompt interventions and a second test panel before inference."""

import argparse
import hashlib
import json
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

from harmony_mirage import families
from harmony_mirage.independent_oracle import solve
from harmony_mirage.separation import key

from . import progress
from .probe_tasks import Task, _signature

SHARED = (
    "Return only one complete fenced Python program. Embed all inputs directly and read nothing from "
    "standard input. The program must run efficiently for the full value of N."
)
INSTRUCTIONS = {
    "standard": "",
    "direct": "Write the solution directly, without a plan or explanation. " + SHARED,
    "plan": (
        "Before writing code, briefly choose an exact method, check indexing and estimate the running time. "
        "Keep this planning internal. " + SHARED
    ),
}
REFERENCE_SHA256 = "63b65cc6c63827cb0766278242e28ab2e271239b3c0c462b3b7a0e4ced5c0cf9"


def initial(split):
    return [(_signature(t.family, t.meta), key((t.family, t.meta))) for t in families.get_split(split)]


def prior(item):
    data = json.loads(item.user.partition("\nInput data (JSON)\n")[2])
    data.pop("N")
    data.pop("MOD", None)
    if _signature(item.family, data) != item.signature:
        raise ValueError("Changed prior prompt structure")
    return item.signature, key((item.family, data))


def draw(family, count, excluded, equivalent):
    rng = random.Random("harmony-confirmation-20261211/" + family)
    selected = []
    excluded = set(excluded)
    equivalent = set(equivalent)
    for _ in range(100_000):
        candidate = families._samplers[family](rng, len(selected))
        signature = _signature(family, candidate.params)
        if signature in excluded:
            continue
        function = key((family, candidate.params))
        if function in equivalent:
            continue
        excluded.add(signature)
        equivalent.add(function)
        answer = candidate.solver(candidate.target_n, **candidate.params)
        if solve(family, candidate.target_n, candidate.params) != answer:
            raise ValueError("Confirmation label disagreement")
        task = Task(
            "standard",
            family,
            f"confirmation-{family}-{len(selected) + 1:03}",
            families.SYSTEM_PROMPT,
            candidate.prompt,
            str(answer),
            signature=signature,
        )
        selected.append((task, function))
        if len(selected) == count:
            return selected
    raise ValueError(f"Could not draw {count} disjoint questions for {family}")


def variants(task):
    if task.panel != "standard" or task.system != families.SYSTEM_PROMPT:
        raise ValueError("Expected original prompt")
    for name, hint in INSTRUCTIONS.items():
        system = task.system + "\n" + hint if hint else task.system
        yield replace(task, panel=name, system=system)


def freeze(reference, output, design, workers):
    if hashlib.sha256(reference.read_bytes()).hexdigest() != REFERENCE_SHA256:
        raise ValueError("Changed development suite")
    records = [Task(**json.loads(row)) for row in reference.read_text().splitlines()]
    development = [t for t in records if t.panel == "standard"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        originals = [pair for results in pool.map(initial, families.SPLITS) for pair in results]
        originals.extend(pool.map(prior, (t for t in records if t.panel == "alternate"), chunksize=8))
        signatures = {s for s, _ in originals}
        functions = {f for _, f in originals}
        if len(originals) != len(signatures) or len(signatures) != 995 or len(functions) != 966:
            raise ValueError("Previous coverage changed")
        jobs = [pool.submit(draw, f, 40, signatures, functions) for f in families.ALL_FAMILIES]
        confirmation = [pair for job in jobs for pair in job.result()]
    random.Random("harmony-confirm-order-20261211").shuffle(confirmation)
    seen = {t.task_id: f for t, f in confirmation}
    if (
        len(set(seen.values()) | functions) != len(functions) + 280
        or len(signatures | {t.signature for t, _ in confirmation}) != 1275
    ):
        raise ValueError("A structure or same-family answer function was reused")
    membership = {
        "development": [t.task_id for t in development],
        "confirmation": [t.task_id for t, _ in confirmation],
    }
    tasks = []
    for group in (development, [t for t, _ in confirmation]):
        for by_condition in zip(*(variants(t) for t in group), strict=True):
            tasks.extend(by_condition)
    if len(tasks) != 1680 or len({(t.task_id, t.panel) for t in tasks}) != len(tasks):
        raise ValueError("Incomplete design")
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w") as stream:
        for task in tasks:
            stream.write(json.dumps(asdict(task), sort_keys=True) + "\n")
    settings = {
        "suite_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "reference_sha256": REFERENCE_SHA256,
        "instructions": INSTRUCTIONS,
        "membership": membership,
        "functions": seen,
    }
    design.write_text(json.dumps(settings, sort_keys=True, indent=2) + "\n")
    progress("Frozen suite", settings["suite_sha256"])
    progress("Design", hashlib.sha256(design.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("design", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    freeze(args.reference, args.output, args.design, args.workers)
