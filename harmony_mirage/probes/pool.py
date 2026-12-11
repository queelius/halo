"""Compare low-effort single attempts and fixed-budget prompt diversity.

The chooser sees token counts, execution failures and integer predictions.
The answer key is used only after the last attempt has been selected.
"""

import argparse
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from pathlib import Path

from harmony_mirage.inference import CHAMPION_ID, MODEL_ID, HarmonyDecoder
from harmony_mirage.paired import read_report
from harmony_mirage.sandbox import Verdict, execute

from . import progress
from .model_paths import locate
from .prospective import INSTRUCTIONS
from .render import encode, fingerprint
from .score_probe import digest, read_samples

SUITE = "c19ebd7496b30cd6e81ae6c7234d5d402b6afb63a1137ec21b745f7f0e7eb2f1"
DESIGN = "110921d6e4e446cb35890ca0be5277f1fc1c7ed58dc565dd2bed4636ae4a20e9"
MODELS = {"base": MODEL_ID, "harmony": CHAMPION_ID, "self_code": "self"}
# Outside the three-checkpoint selection. Its score never determines the frozen decision.
ADDITIONAL = {"midpoint": "midpoint"}
ALL_MODELS = {**MODELS, **ADDITIONAL}
RETRIES = ("direct", "plan", "standard")
FULL = 3072
CAPS = (1536, 3072, 4096, 6144, 9216)


class Charge(StrEnum):
    GENERATED = "generated"
    TOTAL = "total"


@dataclass(frozen=True)
class Policy:
    order: tuple[str, ...]
    limit: int = FULL
    charge: Charge = Charge.GENERATED

    @property
    def label(self):
        if len(self.order) == 1:
            return "single/" + self.order[0]
        return f"pool/{self.charge}/{self.limit}"


def policies():
    for name in INSTRUCTIONS:
        yield Policy((name,))
    for cap in CAPS:
        yield Policy(RETRIES, cap)
    yield Policy(RETRIES, 4096, Charge.TOTAL)


@dataclass(frozen=True)
class Attempt:
    variant: str
    prompt: int
    generated: int
    prediction: int | Verdict

    def record(self):
        failure = isinstance(self.prediction, Verdict)
        return {
            "variant": self.variant,
            "prompt": self.prompt,
            "generated": self.generated,
            "status": self.prediction.status if failure else "integer",
            "vote": None if failure else hashlib.sha256(str(self.prediction).encode()).hexdigest(),
        }


@dataclass(frozen=True)
class Outcome:
    attempts: tuple[Attempt, ...]
    selected: int | None

    def score(self, answer):
        solved = self.selected is not None and self.attempts[self.selected].prediction == answer
        return {"correct": solved, "selected": self.selected, "calls": [r.record() for r in self.attempts]}


def choose(policy, prompts, fetch):
    remaining = policy.limit
    attempts = []
    votes = Counter()
    first = {}
    for variant in policy.order:
        charge = prompts[variant] if policy.charge == Charge.TOTAL else 0
        cap = min(FULL, remaining - charge)
        if cap <= 0:
            break
        attempt = fetch(variant, cap)
        if not (0 < attempt.generated <= cap and attempt.prompt == prompts[variant] and attempt.variant == variant):
            raise ValueError("Invalid prompt or generated token charge")
        remaining -= charge + attempt.generated
        attempts.append(attempt)
        value = attempt.prediction
        if isinstance(value, Verdict):
            continue
        first.setdefault(value, len(attempts) - 1)
        votes[value] += 1
        if votes[value] >= 2:
            break
    winner = max(votes, key=lambda k: (votes[k], -first[k])) if votes else None
    return Outcome(tuple(attempts), first.get(winner))


def prefix(response, variant, cap, decoder, execute_once):
    ids = response["tokens"]
    tokens = ids[:cap]
    reason = "length" if len(ids) > cap else response["finish"]
    final = decoder.generation(tokens, reason, None).content
    return Attempt(variant, response["prompt_tokens"], len(tokens), execute_once(final))


def evaluate(task, records, decoder):
    run = cache(execute)

    @cache
    def fetch(variant, limit):
        return prefix(records[variant], variant, limit, decoder, run)

    prompts = {k: r["prompt_tokens"] for k, r in records.items()}
    outcomes = {p.label: choose(p, prompts, fetch) for p in policies()}
    return {
        "id": task.task_id,
        "family": task.family,
        "seed": task.sample_seed,
        "signature": task.signature,
        "prompts": {k: r["prompt_sha256"] for k, r in records.items()},
        "policies": {label: outcome.score(int(task.answer)) for label, outcome in outcomes.items()},
    }


def aligned(rows, keys, tokenizer):
    groups = {key: {} for key in keys}
    tasks = {}
    for task, r in rows:
        if task.task_id not in groups:
            continue
        if task.task_id in tasks:
            original = tasks[task.task_id]
            if any(getattr(original, k) != getattr(task, k) for k in ("family", "user", "signature", "answer")):
                raise ValueError("Task changed across prompts")
        groups[task.task_id][task.panel] = r
        tasks[task.task_id] = task
        tokens = encode(task, tokenizer, "low")
        if r["prompt_sha256"] != fingerprint(tokens) or r["prompt_tokens"] != len(tokens):
            raise ValueError("Rendered prompt changed")
    if len(groups) != 280 or any(set(r) != set(INSTRUCTIONS) for r in groups.values()):
        raise ValueError("Missing conditions")
    return [(tasks[key], groups[key]) for key in keys]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=ALL_MODELS)
    p.add_argument("source", type=Path)
    p.add_argument("split", choices=("development", "confirmation"))
    p.add_argument("output", type=Path)
    p.add_argument("--choice", type=Path)
    p.add_argument("--development", type=Path, help="Supplementary checkpoint development record")
    p.add_argument("--tasks", type=Path, default=Path("prospect.jsonl"))
    p.add_argument("--design", type=Path, default=Path("design.json"))
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    if digest(args.tasks) != SUITE or digest(args.design) != DESIGN:
        raise ValueError("The frozen suite has changed")
    source = digest(args.source)
    if args.split == "confirmation":
        if args.choice is None:
            p.error("Confirmation requires the development decision file")
        prior = json.loads(args.choice.read_bytes())
        if prior["design"] != DESIGN or prior["sources"].keys() != MODELS.keys():
            raise ValueError("Unexpected development decision")
        if args.arm in ADDITIONAL:
            if args.development is None:
                p.error("A supplementary checkpoint requires its development record")
            reference = read_report(args.development)["settings"]
            if reference["arm"] != args.arm or reference["design"] != DESIGN or reference["split"] != "development":
                raise ValueError("Wrong supplementary record")
            authorized = reference["source"]
        else:
            authorized = prior["sources"][args.arm]
        if authorized != source:
            raise ValueError("Decision refers to different samples")
    model = ALL_MODELS[args.arm]
    meta, rows = read_samples(args.source, args.tasks, list(INSTRUCTIONS))
    if meta["model"] != model or meta["effort"] != "low" or meta["max_tokens"] != FULL:
        raise ValueError("Wrong model or generation settings")
    from transformers import AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(locate(model))
    decoder = HarmonyDecoder(tokenizer)
    keys = json.loads(args.design.read_bytes())["membership"][args.split]
    records = aligned(rows, keys, tokenizer)
    if execute("```python\nprint(-11)\n```") != -11:
        raise RuntimeError("Verifier unavailable")
    settings = {
        "arm": args.arm,
        "source": source,
        "metadata": meta,
        "design": DESIGN,
        "split": args.split,
        "choice": digest(args.choice) if args.choice else None,
        "method": digest(Path(__file__)),
    }
    state = Path(os.environ["ROOT"]) / "pool" / fingerprint(settings)
    state.mkdir(parents=True, exist_ok=True)

    def score_one(pair):
        task, inputs = pair
        path = state / (task.task_id + ".json")
        if not path.exists():
            value = evaluate(task, inputs, decoder)
            tmp = path.with_suffix(".partial")
            tmp.write_text(json.dumps(value))
            tmp.replace(path)
        return json.loads(path.read_bytes())

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, item in enumerate(pool.map(score_one, records), 1):
            results.append(item)
            if i % 25 == 0 or i == len(records):
                progress(f"::clab::progress {i}/{len(records)}")
    args.output.write_text(json.dumps({"settings": settings, "results": results}, separators=(",", ":")) + "\n")
    for key in keys:
        (state / (key + ".json")).unlink()
    state.rmdir()


if __name__ == "__main__":
    main()
