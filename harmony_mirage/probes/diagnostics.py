"""Check the paired low-effort replay, value of retries and the effect of channel prefill."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from harmony_mirage.paired import TaskPair, compare, read_report

from .channels import CONDITIONS
from .model_paths import REVISIONS
from .pool import ALL_MODELS, FULL, MODELS, RETRIES
from .report import index, interaction
from .score_probe import digest, read_samples
from .select import PRIMARY_POOL, load

STANDARD = "single/standard"
FIRST = "single/" + RETRIES[0]


def repeated(initial, repeat):
    """Same task and prompt, with an independent serving schedule."""
    if initial.keys() != repeat.keys():
        raise ValueError("Different repeat questions")
    contrasts = []
    equal_cost = 0
    for uid, a in initial.items():
        b = repeat[uid]
        if (
            a["seed"] != b["seed"]
            or a["family"] != b["family"]
            or a["prompt_sha256"] != b["prompts"]["standard"]
            or a["signature"] != b["signature"]
        ):
            raise ValueError("Changed question or seed in repeat")
        result = b["policies"][STANDARD]
        equal_cost += a["completion_tokens"] == result["calls"][0]["generated"]
        contrasts.append(TaskPair("development", a["family"], uid, 1, int(a["exact"]), int(result["correct"])))
    return {"equal_generated_length": equal_cost, "paired": compare(contrasts)}


def retry(records):
    """Measure incremental value relative to making only the identical first call."""
    counts = Counter()
    extra_generated = extra_prompt = 0
    pairs = []
    for uid, row in records.items():
        direct = row["policies"][FIRST]
        pool = row["policies"][PRIMARY_POOL]
        if pool["calls"][:1] != direct["calls"]:
            raise ValueError("Retry changed the first call")
        a, b = direct["correct"], pool["correct"]
        extra = pool["calls"][1:]
        extra_generated += sum(c["generated"] for c in extra)
        extra_prompt += sum(c["prompt"] for c in extra)
        counts["attempted_retry"] += bool(extra)
        counts["recovered_no_integer"] += b and direct["selected"] is None
        counts["corrected_integer"] += b and not a and direct["selected"] is not None
        counts["replaced_correct_integer"] += a and not b
        counts["no_integer_after_retries"] += pool["selected"] is None
        if (not extra or pool["selected"] == direct["selected"]) and a != b:
            raise ValueError("Same decision scored differently")
        pairs.append(TaskPair("confirmation", row["family"], uid, 1, int(a), int(b)))
    return {
        "counts": counts,
        "extra_generated": extra_generated,
        "extra_prompt": extra_prompt,
        "paired": compare(pairs),
    }


def validate_condition(r, condition):
    forced = condition.channel
    supplied = 3 if forced else 0
    if (
        r["condition"] != condition.name
        or r["effort"] != condition.effort
        or r["forced"] != forced
        or (forced and r["observed_first"] != forced)
    ):
        raise ValueError("Invalid control condition")
    if (
        r["prefill_tokens"] != supplied
        or r["prompt_tokens"] < 1
        or r["sampled_tokens"] < 1
        or r["completion_tokens"] != r["sampled_tokens"] + supplied
        or r["completion_tokens"] > FULL
        or r["finish_reason"] not in {"length", "stop"}
        or (r["finish_reason"] == "length" and r["completion_tokens"] != FULL)
    ):
        raise ValueError("Invalid prefill accounting")
    if (
        r["status"] not in {"format", "wrong_answer", "pass"}
        or not isinstance(r["exact"], bool)
        or r["exact"] != (r["status"] == "pass")
    ):
        raise ValueError("Malformed control result")


def prefill(folder):
    grouped = {}
    conditions = {c.name: c for c in CONDITIONS}
    shared = {}
    for arm, model in MODELS.items():
        file = folder / (arm + ".channels.json")
        raw = read_report(file if file.exists() else file.with_suffix(".json.gz"))
        cfg = raw["settings"]
        if cfg["model"] != model or cfg["revision"] != REVISIONS[model] or cfg["temperature"] != 0.0:
            raise ValueError("Wrong model or control sampling")
        for r in raw["samples"]:
            validate_condition(r, conditions[r["condition"]])
            key = (r["id"], r["effort"])
            identity = r["seed"], r["family"], r["prompt_tokens"], r["prompt_sha256"]
            if shared.setdefault(key, identity) != identity:
                raise ValueError("Mismatched control prompt")
            table = grouped.setdefault((arm, r["family"], r["condition"]), {})
            if r["id"] in table:
                raise ValueError("Repeated response")
            table[r["id"]] = {**r, "panel": "control"}
    results = {}
    for panel in ("arc", "gsm"):
        for first, second in (("base", "self_code"), ("harmony", "self_code"), ("base", "harmony")):
            a, b, c, d = [
                grouped[arm, panel, channel]
                for channel in ("medium-final", "medium-analysis")
                for arm in (first, second)
            ]
            if len(a) != 192 or not a.keys() == b.keys() == c.keys() == d.keys():
                raise ValueError("Missing control cases")
            results[f"{panel}/{second}_minus_{first}"] = interaction(a, b, c, d)
    return results


def prompt_effects(scores):
    """Distinguish the shared code requirements from the added request to plan briefly."""

    def view(model, prompt):
        return {
            uid: {
                "panel": "confirmation",
                "family": row["family"],
                "exact": row["policies"]["single/" + prompt]["correct"],
            }
            for uid, row in scores[model].items()
        }

    results = {}
    for earlier in ("standard", "direct"):
        cells = {(m, p): view(m, p) for m in ("base", "harmony") for p in (earlier, "plan")}
        if any(rows.keys() != scores["base"].keys() for rows in cells.values()):
            raise ValueError("Different question sets")
        effects = {}
        for model in ("base", "harmony"):
            a, b = cells[model, earlier], cells[model, "plan"]
            effects[model] = compare(
                [
                    TaskPair("confirmation", row["family"], uid, 1, int(row["exact"]), int(b[uid]["exact"]))
                    for uid, row in a.items()
                ]
            )
        effects["interaction"] = interaction(
            cells["base", earlier], cells["harmony", earlier], cells["base", "plan"], cells["harmony", "plan"]
        )
        results["plan_minus_" + earlier] = effects
    return results


def opening_counts(samples, scores, markers):
    """Audit the first three tokens of each low-effort response without retaining any generated text."""
    expected = {(variant, uid) for uid in scores for variant in RETRIES}
    result = {p: Counter() for p in RETRIES}
    for task, sample in samples:
        key = task.panel, task.task_id
        if key not in expected:
            raise ValueError("Unexpected panel response")
        expected.remove(key)
        row = scores[task.task_id]
        call = row["policies"]["single/" + task.panel]["calls"][0]
        ids = sample["tokens"]
        if sample["prompt_sha256"] != row["prompts"][task.panel] or len(ids) != call["generated"]:
            raise ValueError("Different response")
        header = next((name for name, token_ids in markers.items() if ids[:3] == token_ids), "other")
        result[task.panel][header] += 1
    if expected:
        raise ValueError("Missing response")
    return result


def openings(folder):
    """Check recorded generations against both public score panels. Requires the private sample files."""
    test, sources = load(folder, folder / "design.json", "confirmation", folder / "decision.json", models=ALL_MODELS)
    dev, earlier = load(folder, folder / "design.json", "development", models=ALL_MODELS)
    results = {}
    for arm in ALL_MODELS:
        path = folder / f"{arm}.panel.gz"
        if digest(path) != sources[arm] or earlier != sources:
            raise ValueError("Different generation archive")
        markers = read_report(folder / f"{arm}.channels.json")["settings"]["markers"]
        _, rows = read_samples(path, folder / "prospect.jsonl", list(RETRIES))
        results[arm] = opening_counts(rows, {**dev[arm], **test[arm]}, markers)
    return {"sources": sources, "counts": results}


def analyze(folder, initial):
    design = folder / "design.json"
    decision = folder / "decision.json"
    dev, left = load(folder, design, "development")
    test, right = load(folder, design, "confirmation", decision)
    if left != right or left != read_report(decision)["sources"]:
        raise ValueError("Wrong response files")
    result = {}
    for arm, label in (("base", "base_low"), ("harmony", "self_low")):
        raw = read_report(initial / (label + ".json.gz"))
        if raw["metadata"]["model"] != MODELS[arm] or raw["metadata"]["effort"] != "low":
            raise ValueError("Wrong initial run")
        initial_scores = index(s for s in raw["samples"] if s["budget"] == FULL)
        result[arm] = repeated(initial_scores, dev[arm])
    return {
        "development_repeats": result,
        "confirmation_prompts": prompt_effects(test),
        "confirmation_value_of_retries": {arm: retry(rows) for arm, rows in test.items()},
        "analysis_minus_final_interaction": prefill(folder),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("initial", type=Path)
    parser.add_argument("--openings", action="store_true", help="Read raw samples for the first-channel audit")
    args = parser.parse_args()
    result = openings(args.folder) if args.openings else analyze(args.folder, args.initial)
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
