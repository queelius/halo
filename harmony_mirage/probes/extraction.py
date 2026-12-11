"""Compare one or two development draws per question for learning reusable programs.

Verification is shared across the development questions in a fixed instruction group.
All sampling costs include failed and rejected programs.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from harmony_mirage.paired import read_report
from harmony_mirage.proximity import digest as text_digest

MODELS = ("base", "harmony")


@dataclass(frozen=True)
class Policy:
    name: str
    cells: tuple[tuple[str, int], ...]
    parity: int | None = None

    def select(self, rank):
        if self.parity is None:
            return self.cells
        return (self.cells[(rank + self.parity) % 2],)


def rules():
    for name in MODELS:
        for draw in (0, 1):
            yield Policy(f"{name}-{draw}", ((name, draw),))
    for start in (0, 1):
        yield Policy(f"half-{start}", tuple((m, 0) for m in MODELS), start)
    for name in MODELS:
        yield Policy(f"{name}-both", ((name, 0), (name, 1)))
    for a, b in product(range(2), repeat=2):
        yield Policy(f"union-{a}-{b}", ((MODELS[0], a), (MODELS[1], b)))


def indexed(sampled, training):
    lookup = defaultdict(dict)
    support = Counter(training.values())
    identities = {}
    for r in sampled:
        uid = r["id"]
        cell = r["arm"], r["draw"]
        if uid not in training or cell in lookup[uid] or r["group"] != training[uid]:
            raise ValueError("Duplicate sample or different training group")
        expected = support[training[uid]]
        if not (r["support"] == expected and 0 <= r["passed"] <= r["checked"] <= expected):
            raise ValueError("Inconsistent transfer counts")
        if (r["status"] == "pass") != bool(r["passed"]) or (r["passed"] and r["checked"] != expected):
            raise ValueError("Candidate did not undergo complete verification")
        if (r["passed"] and not r["program"]) or not (0 < r["completion"] <= 8192 and r["prompt"] > 0):
            raise ValueError("Missing program or invalid token charge")
        identity = (r["prompt_sha256"], r["prompt"])
        if identity != identities.setdefault(uid, identity):
            raise ValueError("Retry prompt changed")
        lookup[uid][cell] = r
    if lookup.keys() != training.keys():
        raise ValueError("Missing training questions")
    for draws in lookup.values():
        if set(draws) != set(product(MODELS, (0, 1))):
            raise ValueError("Missing comparison arm")
        seeds = [{draws[name, i]["seed"] for name in MODELS} for i in (0, 1)]
        if any(len(s) != 1 for s in seeds) or seeds[0] == seeds[1]:
            raise ValueError("Expected one paired seed in each round")
    return lookup


def choose(rows):
    groups = defaultdict(set)
    for r in rows:
        if r["passed"] == r["support"]:
            groups[r["group"]].add(r["program"])
    selected = {k: min(v) for k, v in groups.items()}
    return {
        "draws": len(rows),
        "models": Counter(r["arm"] for r in rows),
        "completion_tokens": sum(r["completion"] for r in rows),
        "prompt_tokens": sum(r["prompt"] for r in rows),
        "verified_inputs": sum(r["checked"] for r in rows),
        "correct_own": sum(r["status"] == "pass" for r in rows),
        "all_inputs": sum(r["passed"] == r["support"] for r in rows),
        "groups": len(groups),
        "selected": selected,
    }


def fits(sampled, training):
    inputs = indexed(sampled, training)
    order = sorted(inputs, key=lambda uid: text_digest("structure-mixture-v1/" + uid))
    return {p.name: choose([inputs[uid][key] for i, uid in enumerate(order) for key in p.select(i)]) for p in rules()}


def panel(learned, rows):
    ids = {r["task_id"] for r in rows}
    if not rows or len(ids) != len(rows):
        raise ValueError("Expected distinct evaluation questions")
    for r in rows:
        group = r["group"]
        required = {p["selected"][group] for p in learned.values() if group in p["selected"]}
        if r["answers"].keys() != required:
            raise ValueError("Mismatch between training selection and evaluated programs")
    out = {}
    for name, details in learned.items():
        by_family = defaultdict(Counter)
        counts = Counter()
        for r in rows:
            program = details["selected"].get(r["group"])
            status = r["answers"][program] if program else "abstain"
            counts[status] += 1
            by_family[r["family"]][status] += 1
        out[name] = {"n": len(ids), "status": counts, "by_family": by_family}
    return out


def summarize(folder):
    archive = read_report(folder / "programs.json")
    trace = read_report(folder / "attempts.json.gz")
    learned = fits(trace["scores"], archive["training"])
    if learned["union-0-0"]["selected"] != {k: v["candidate_sha256"] for k, v in archive["programs"].items()}:
        raise ValueError("First mixed library changed")
    output = {"training": learned}
    for label in ("primary", "confirmation"):
        data = read_report(folder / (label + ".json.gz"))
        output[label] = panel(learned, data["records"])
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    sys.stdout.write(json.dumps(summarize(parser.parse_args().folder), indent=2) + "\n")
