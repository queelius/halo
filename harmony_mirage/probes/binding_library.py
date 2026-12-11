"""Fit numerical input bindings on every same-template training example and test the frozen fit."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from harmony_mirage.families import get_split
from harmony_mirage.program_library import (
    Candidate,
    Pattern,
    Rule,
    load_examples,
    question_panel,
    retrieve,
    run,
)
from harmony_mirage.proximity import digest as text_digest
from harmony_mirage.sandbox import Verdict

from . import progress
from .bindings import active, analyze, apply, expand_fixed, instantiate, profiles, propose
from .library_stress import FIT
from .score_probe import digest, fingerprint

BINDINGS = "b0a6d9d365dd2d247c222448668897863d8055d9452b6d0b77f51c716c1f9224"


def screen(job):
    syntax, columns, algebra, group, limit = job
    row = syntax.row
    source = row.pattern.values
    order = sorted(group, key=lambda x: sum(a == b for a, b in zip(x[0].values, source, strict=True)))
    history = {}
    for method, plan in propose(syntax, columns, algebra, limit):
        if not all(apply(expr, source) == syntax.constants[index] for index, expr in plan):
            raise ValueError("Non-identity at source")
        for target, answer in order:
            program = instantiate(row, target, plan)
            if program not in history:
                history[program] = run(program)
            if history[program] != answer:
                break
        else:
            return {"arm": row.arm, "index": row.index, "strategy": method, "plan": plan, "support": len(order)}
    return None


def fit(examples, prior, workers, limit=64):
    """Retain only the first fully validated numeric binding per source."""
    if digest(prior) != FIT:
        raise ValueError("Changed prior fit")
    known = json.loads(prior.read_bytes())["qualified"]
    covered = {examples[r["arm"], r["index"]].pattern.shape for r in known}
    groups = defaultdict(list)
    for row in get_split("train"):
        parsed = Pattern.parse(row.prompt)
        groups[parsed.shape].append((parsed, row.answer))
    if sum(map(len, groups.values())) != 350:
        raise ValueError("Training pool changed")
    candidates = defaultdict(list)
    for example in examples.values():
        candidates[example.pattern.shape].append(example)
    queue = []
    for shape, items in candidates.items():
        panel = groups[shape]
        if shape in covered or len({q.values for q, _ in panel}) < 3:
            continue
        columns = active([q.values for q, _ in panel])
        syntaxes = [analyze(row) for row in items]
        learned = profiles(syntaxes)
        queue.extend((s, columns, learned, panel, limit) for s in syntaxes)
    qualified = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(screen, queue), 1):
            if result:
                qualified.append(result)
            if i % 10 == 0 or i == len(queue):
                progress(f"::clab::progress {i}/{len(queue)}")
    return {"library": FIT, "qualified": qualified, "limit": limit}


def setup(root, prior, extension):
    if digest(extension) != BINDINGS or digest(prior) != FIT:
        raise ValueError("Changed library")
    pool = load_examples(root)
    original = [Candidate(**{**x, "rule": Rule(x["rule"])}) for x in json.loads(prior.read_bytes())["qualified"]]
    ext = json.loads(extension.read_bytes())["qualified"]
    recorded = {pool[x.arm, x.index].pattern.shape for x in original}
    for row in ext:
        if pool[row["arm"], row["index"]].pattern.shape in recorded or row["support"] < 3:
            raise ValueError("Unqualified extension")
    return pool, original, ext


def choose(inputs, pool, original, candidates):
    result = retrieve(pool, original, inputs)
    if result is not None:
        chosen, code = result
        return {
            "rule": chosen.rule,
            "arm": chosen.arm,
            "index": chosen.index,
            "support": chosen.support,
            "stage": "original",
        }, code
    pattern = Pattern.parse(inputs)
    ranking = []
    for row in candidates:
        example = pool[row["arm"], row["index"]]
        if example.pattern.shape != pattern.shape:
            continue
        score = sum(a != b for a, b in zip(pattern.values, example.pattern.values, strict=True))
        ranking.append(((score, row["arm"] != "self", row["index"]), row, example))
    if not ranking:
        return None, None
    _, winner, example = min(ranking, key=lambda x: x[0])
    plan = winner["plan"]
    code = instantiate(example, pattern, plan)
    return {
        "rule": winner["strategy"],
        "arm": winner["arm"],
        "index": winner["index"],
        "support": winner["support"],
        "stage": "extension",
        "plan": fingerprint(plan),
    }, code


def predict(inputs, loaded):
    metadata, code = choose(inputs, *loaded)
    if code is None:
        return {"status": "abstain", "stage": "abstain"}, None
    value = run(code)
    metadata["program_sha256"] = text_digest(code)
    metadata["status"] = value.status if isinstance(value, Verdict) else "integer"
    return metadata, value


def invariants(prompts):
    values = defaultdict(list)
    for prompt in prompts:
        item = Pattern.parse(prompt)
        values[item.shape].append(item.values)
    return {
        shape: {j: rows[0][j] for j in set(range(len(rows[0]))) - set(active(rows))} for shape, rows in values.items()
    }


def violates(prompt, fixed):
    p = Pattern.parse(prompt)
    if p.shape not in fixed:
        return None
    return any(p.values[j] != v for j, v in fixed[p.shape].items())


def complete(loaded):
    """Use training columns only. Additional fields cannot change a training program."""
    pool, original, candidates = loaded
    fixed = invariants(r.prompt for r in get_split("train"))
    aligned = []
    for row in candidates:
        example = pool[row["arm"], row["index"]]
        plan = expand_fixed(example, row["plan"], fixed[example.pattern.shape])
        aligned.append({**row, "plan": plan})
    return loaded, fixed, (pool, original, aligned)


def paired_prediction(prompt, data):
    loaded, fixed, aligned = data
    r, answer = predict(prompt, loaded)
    r["shift"] = violates(prompt, fixed)
    if r["stage"] == "extension" and r["shift"]:
        second, changed = predict(prompt, aligned)
        if (second["arm"], second["index"]) != (r["arm"], r["index"]):
            raise ValueError("Alignment changed source selection")
        r["aligned_program_sha256"] = second["program_sha256"]
        r["aligned_status"] = second["status"]
        r["aligned_plan"] = second["plan"]
    else:
        changed = answer
        r["aligned_status"] = r["status"]
    return r, answer, changed


def score(task, loaded):
    r, answer, changed = paired_prediction(task["prompt"], loaded)
    r.update(
        task_id=task["task_id"],
        family=task["family"],
        prompt_sha256=text_digest(task["prompt"]),
        correct=answer == int(task["answer"]),
        aligned_correct=changed == int(task["answer"]),
    )
    return r


def describe(rows):
    return {
        "n": len(rows),
        "aligned_correct": sum(r["aligned_correct"] for r in rows),
        "aligned_status": Counter(r["aligned_status"] for r in rows),
        "correct": sum(r["correct"] for r in rows),
        "status": Counter(r["status"] for r in rows),
        "sources": Counter(r["stage"] for r in rows),
    }


def report(rows):
    return {
        "overall": describe(rows),
        "families": {f: describe([r for r in rows if r["family"] == f]) for f in sorted({r["family"] for r in rows})},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--fit", type=Path)
    p.add_argument("--questions", type=Path)
    p.add_argument("--design", type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.fit is None and args.questions is None and args.design is None:
        result = fit(load_examples(args.root), args.prior, args.workers)
    elif args.fit and args.questions:
        loaded = complete(setup(args.root, args.prior, args.fit))
        tasks = question_panel(args.questions, args.design)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(lambda task: score(task, loaded), tasks))
        result = {"fit": BINDINGS, "summary": report(rows), "records": rows}
        progress(result["summary"]["overall"])
    else:
        p.error("--fit and --questions must be supplied together, --design is for confirmation only")
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
