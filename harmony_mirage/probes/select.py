"""Lock development choices and check paired results on the untouched confirmation questions."""

import argparse
import json
from collections import Counter
from pathlib import Path

from harmony_mirage.paired import TaskPair, compare, read_report

from . import progress
from .model_paths import REVISIONS
from .pool import DESIGN, FULL, MODELS, SUITE, Charge, policies
from .score_probe import digest

PRIMARY_POOL = "pool/generated/3072"


def validate(result, policy, prompts):
    calls = result["calls"]
    if not isinstance(result["correct"], bool):
        raise ValueError("Nonbinary score")
    if len(calls) > len(policy.order):
        raise ValueError("Too many attempts")
    remaining = policy.limit
    votes = Counter()
    first = {}
    for i, call in enumerate(calls):
        variant = policy.order[i]
        charge = prompts[variant] if policy.charge == Charge.TOTAL else 0
        if call["variant"] != variant or call["prompt"] != prompts[variant]:
            raise ValueError("Wrong attempt or prompt length")
        if not 0 < call["generated"] <= min(FULL, remaining - charge):
            raise ValueError("Uncharged tokens")
        if max(votes.values(), default=0) >= 2:
            raise ValueError("Did not stop at agreement")
        remaining -= charge + call["generated"]
        vote = call["vote"]
        if (vote is not None) != (call["status"] == "integer"):
            raise ValueError("Invalid vote")
        if vote is not None:
            votes[vote] += 1
            first.setdefault(vote, i)
    winner = max(votes, key=lambda k: (votes[k], -first[k])) if votes else None
    if result["selected"] != first.get(winner) or (winner is None and result["correct"]):
        raise ValueError("Inconsistent vote")
    if len(calls) < len(policy.order) and max(votes.values(), default=0) < 2:
        cost = prompts[policy.order[len(calls)]] if policy.charge == Charge.TOTAL else 0
        if remaining > cost:
            raise ValueError("Policy stopped early")


def consistent(table, menu, prompts):
    """Reconcile every recorded retry against the corresponding single-attempt length and vote."""
    complete = {name: table["single/" + name]["calls"][0] for name in prompts}
    prefixes = {}
    winners = {}
    for name, policy in menu.items():
        entry = table[name]
        validate(entry, policy, prompts)
        remaining = policy.limit
        for call in entry["calls"]:
            variant = call["variant"]
            if policy.charge == Charge.TOTAL:
                remaining -= call["prompt"]
            expected = min(complete[variant]["generated"], remaining, FULL)
            if expected != call["generated"]:
                raise ValueError("Wrong prefix length")
            remaining -= expected
            if prefixes.setdefault((variant, expected), call) != call:
                raise ValueError("Inconsistent vote for the same prefix")
        if entry["selected"] is not None:
            vote = entry["calls"][entry["selected"]]["vote"]
            if winners.setdefault(vote, entry["correct"]) != entry["correct"]:
                raise ValueError("Same integer scored differently")
    if sum(winners.values()) > 1:
        raise ValueError("Multiple distinct integers accepted for one task")


def describe(items):
    outcomes = list(items)
    n = len(outcomes)
    calls = [c for row in outcomes for c in row["calls"]]
    prompt = sum(c["prompt"] for c in calls)
    generated = sum(c["generated"] for c in calls)
    wins = sum(row["correct"] for row in outcomes)
    return {
        "tasks": n,
        "correct": wins,
        "accuracy": wins / n,
        "no_valid_vote": sum(r["selected"] is None for r in outcomes),
        "calls": len(calls),
        "mean_calls": len(calls) / n,
        "prompt_tokens": prompt,
        "mean_prompt": prompt / n,
        "generated_tokens": generated,
        "mean_generated": generated / n,
        "total_tokens": prompt + generated,
        "mean_total": (prompt + generated) / n,
        "solves_per_million_generated": 1e6 * wins / generated if generated else 0,
        "solves_per_million_total": 1e6 * wins / (prompt + generated) if prompt + generated else 0,
        "statuses": Counter(c["status"] for c in calls),
    }


def load(folder, design, split, choice=None, *, models=MODELS):
    if digest(design) != DESIGN:
        raise ValueError("Changed panel membership")
    expected = json.loads(design.read_bytes())["membership"][split]
    sources = {}
    scores = {}
    shared = {}
    common = None
    menu = {p.label: p for p in policies()}
    for arm, model in models.items():
        file = folder / f"{arm}.{split}.json"
        report = read_report(file if file.exists() else file.with_suffix(".json.gz"))
        cfg = report["settings"]
        meta = cfg["metadata"]
        if cfg["arm"] != arm or cfg["split"] != split or cfg["design"] != DESIGN:
            raise ValueError("Mismatched experiment")
        if cfg["choice"] != (digest(choice) if choice else None):
            raise ValueError("Incorrect development decision")
        if meta["tasks_sha256"] != SUITE or meta["model"] != model or meta["revision"] != REVISIONS[model]:
            raise ValueError("Changed checkpoint or generation suite")
        if meta["effort"] != "low" or meta["max_tokens"] != FULL:
            raise ValueError("Unexpected generation settings")
        items = (
            cfg["method"],
            {k: v for k, v in meta.items() if k not in ("model", "revision", "duration", "generated")},
        )
        if common is not None and common != items:
            raise ValueError("Different serving conditions")
        common = items
        sources[arm] = cfg["source"]
        rows = report["results"]
        if [r["id"] for r in rows] != expected:
            raise ValueError("Incorrect task order or coverage")
        for row in rows:
            uid = row["id"]
            if row["policies"].keys() != menu.keys():
                raise ValueError("Missing policy")
            lengths = {}
            for name, p in menu.items():
                if len(p.order) == 1:
                    lengths[p.order[0]] = row["policies"][name]["calls"][0]["prompt"]
            identity = (row["family"], row["seed"], row["signature"], row["prompts"], lengths)
            if identity != shared.setdefault(uid, identity):
                raise ValueError("Different task or prompt")
            consistent(row["policies"], menu, lengths)
        scores[arm] = {r["id"]: r for r in rows}
    return scores, sources


def totals(scores):
    return {
        arm: {p.label: describe(row["policies"][p.label] for row in records.values()) for p in policies()}
        for arm, records in scores.items()
    }


def best(summary, base=False, pool=False):
    choices = []
    for arm, table in summary.items():
        if (arm == "base") != base:
            continue
        for label, r in table.items():
            if label == PRIMARY_POOL if pool else label.startswith("single/"):
                choices.append((-r["correct"], r["generated_tokens"], r["total_tokens"], arm, label))
    *_, arm, policy = min(choices)
    return {"arm": arm, "policy": policy}


def lock(folder, design, output):
    scores, sources = load(folder, design, "development")
    summary = totals(scores)
    result = {
        "design": DESIGN,
        "sources": sources,
        "trained": best(summary),
        "base": best(summary, base=True),
        "pool": best(summary, pool=True),
        "development": summary,
    }
    output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    progress("Frozen decision", digest(output), result["trained"], result["base"], result["pool"])


def contrast(scores, left, right, split):
    a, b = scores[left["arm"]], scores[right["arm"]]
    pairs = []
    for uid, row in a.items():
        before = row["policies"][left["policy"]]
        after = b[uid]["policies"][right["policy"]]
        pairs.append(TaskPair(split, row["family"], uid, 1, int(before["correct"]), int(after["correct"])))
    return {
        "left": left,
        "right": right,
        "paired": compare(pairs),
        "family": {
            family: compare([p for p in pairs if p.family == family]) for family in sorted({p.family for p in pairs})
        },
    }


def verify(folder, design, choice, output):
    prior = read_report(choice)
    scores, sources = load(folder, design, "confirmation", choice)
    if sources != prior["sources"]:
        raise ValueError("Response files changed")
    for label, kwargs in (("base", {"base": True}), ("trained", {}), ("pool", {"pool": True})):
        if best(prior["development"], **kwargs) != prior[label]:
            raise ValueError("Development selection changed")
    champion = prior["trained"]
    same = {"arm": "base", "policy": champion["policy"]}
    comparisons = {
        "same_prompt": contrast(scores, same, champion, "confirmation"),
        "selected_base": contrast(scores, prior["base"], champion, "confirmation"),
    }
    for policy in policies():
        if len(policy.order) > 1:
            right = {"arm": prior["pool"]["arm"], "policy": policy.label}
            left = {"arm": "base", "policy": policy.label}
            comparisons[policy.label] = contrast(scores, left, right, "confirmation")
    results = {"decision_sha256": digest(choice), "summary": totals(scores), "contrasts": comparisons}
    output.write_text(json.dumps(results, sort_keys=True, indent=2) + "\n")
    for label, x in comparisons.items():
        info = x["paired"]
        progress(label, info["baseline_correct"], info["trained_correct"], info["delta_pp"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--design", type=Path, default=Path("design.json"))
    p.add_argument("--choice", type=Path, help="Read the development decision and evaluate confirmation instead")
    args = p.parse_args()
    if args.choice is None:
        lock(args.folder, args.design, args.output)
    else:
        verify(args.folder, args.design, args.choice, args.output)
