"""Measure greedy control answers after changing just the initial Harmony channel.

All four conditions use acquired public inputs and the same strict parser.
The supplied header counts toward the output cap. No model text is saved.
"""

import argparse
import json
import os
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from harmony_mirage.inference import HarmonyDecoder
from harmony_mirage.paired import TaskPair, compare, read_report

from . import progress
from .pool import FULL, MODELS
from .probe_tasks import Task
from .prospective import REFERENCE_SHA256
from .render import encode, fingerprint
from .score_probe import control, digest


@dataclass(frozen=True)
class Condition:
    effort: str
    channel: str | None

    @property
    def name(self):
        return self.effort + "-" + (self.channel or "auto")


CONDITIONS = (
    Condition("medium", None),
    Condition("medium", "analysis"),
    Condition("medium", "final"),
    Condition("low", None),
)


def headers(tokenizer):
    result = {}
    for name in ("analysis", "final"):
        marker = f"<|channel|>{name}<|message|>"
        encoded = tokenizer.encode(marker, add_special_tokens=False)
        if len(encoded) != 3 or tokenizer.decode(encoded, skip_special_tokens=False) != marker:
            raise ValueError("Unexpected channel encoding")
        result[name] = encoded
    return result


def record(task, condition, prompt, output, markers, decoder):
    supplied = markers.get(condition.channel, [])
    tokens = [*supplied, *output.token_ids]
    if not output.token_ids or len(tokens) > FULL or output.finish_reason not in ("stop", "length"):
        raise ValueError("Invalid response")
    if output.finish_reason == "length" and len(tokens) != FULL:
        raise ValueError("Unexpected completion limit")
    generation = decoder.generation(tokens, output.finish_reason, None)
    status = control(task, generation.content)
    first = next((name for name, ids in markers.items() if tokens[: len(ids)] == ids), "other")
    return {
        "id": task.task_id,
        "family": task.family,
        "condition": condition.name,
        "seed": task.sample_seed,
        "effort": condition.effort,
        "forced": condition.channel,
        "observed_first": first,
        "prompt_sha256": fingerprint(prompt),
        "prompt_tokens": len(prompt),
        "prefill_tokens": len(supplied),
        "sampled_tokens": len(output.token_ids),
        "completion_tokens": len(tokens),
        "thinking_tokens": generation.thinking_tokens,
        "nonempty_final": bool(generation.content.strip()),
        "status": status,
        "exact": status == "pass",
        "finish_reason": output.finish_reason,
        "response_sha256": fingerprint(tokens),
    }


def capture(engine, tokenizer, tasks, output, metadata):
    from vllm import SamplingParams  # noqa: PLC0415
    from vllm.sampling_params import RequestOutputKind  # noqa: PLC0415

    if digest(tasks) != REFERENCE_SHA256:
        raise ValueError("Changed control suite")
    markers = headers(tokenizer)
    decoded = [Task(**json.loads(line)) for line in tasks.read_text().splitlines()]
    controls = [t for t in decoded if t.panel == "control"]
    if Counter(t.family for t in controls) != {"gsm": 192, "arc": 192}:
        raise ValueError("Unexpected control counts")
    decoder = HarmonyDecoder(tokenizer)
    settings = {
        k: metadata[k] for k in ("model", "revision", "date", "vllm", "max_len", "workers", "eager", "template_sha256")
    }
    settings.update(
        tasks_sha256=REFERENCE_SHA256,
        max_tokens=FULL,
        temperature=0.0,
        variants=[v.name for v in CONDITIONS],
        markers=markers,
        method=digest(Path(__file__)),
    )
    checkpoint = Path(os.environ["ROOT"]) / "channel" / fingerprint(settings)
    checkpoint.mkdir(parents=True, exist_ok=True)
    inputs = {}
    for t in controls:
        for c in CONDITIONS:
            uid = c.name + "-" + t.task_id
            prompt = encode(t, tokenizer, c.effort)
            forced = markers.get(c.channel, [])
            inputs[uid] = (t, c, prompt)
            if (checkpoint / (uid + ".json")).is_file():
                continue
            if len(prompt) + FULL > settings["max_len"]:
                raise ValueError("Control exceeds context")
            params = SamplingParams(
                temperature=0.0,
                top_p=1.0,
                top_k=0,
                seed=t.sample_seed,
                max_tokens=FULL - len(forced),
                detokenize=False,
                output_kind=RequestOutputKind.FINAL_ONLY,
            )
            engine.add_request(uid, {"prompt_token_ids": prompt + forced}, params)
    progress("::clab::phase channel prefill controls", len(inputs))
    n = 0
    while engine.has_unfinished_requests():
        for sample in engine.step():
            if not sample.finished:
                continue
            uid = sample.request_id
            task, condition, prompt = inputs[uid]
            if list(sample.prompt_token_ids) != prompt + markers.get(condition.channel, []):
                raise ValueError("Unexpected prefill")
            (response,) = sample.outputs
            result = record(task, condition, prompt, response, markers, decoder)
            temp = checkpoint / (uid + ".tmp")
            temp.write_text(json.dumps(result))
            temp.replace(checkpoint / (uid + ".json"))
            n += 1
            if n % 128 == 0:
                progress(f"::clab::progress {n}/{len(inputs)}")
    rows = [json.loads((checkpoint / (uid + ".json")).read_bytes()) for uid in inputs]
    output.write_text(json.dumps({"settings": settings, "samples": rows}, separators=(",", ":")) + "\n")
    for uid in inputs:
        (checkpoint / (uid + ".json")).unlink()
    checkpoint.rmdir()


def contrast(a, b):
    if len(a) != 192 or a.keys() != b.keys():
        raise ValueError("Incomplete controls")
    pairs = []
    for uid, x in a.items():
        y = b[uid]
        if x["seed"] != y["seed"] or x["family"] != y["family"]:
            raise ValueError("Different problem")
        if (x["prompt_sha256"] == y["prompt_sha256"]) != (x["effort"] == y["effort"]):
            raise ValueError("Unexpected prompt difference")
        pairs.append(TaskPair("control", x["family"], uid, 1, int(x["exact"]), int(y["exact"])))
    return {
        "paired": compare(pairs),
        "identical_responses": sum(x["response_sha256"] == b[k]["response_sha256"] for k, x in a.items()),
    }


def describe(rows):
    values = list(rows.values())
    return {
        "n": len(values),
        "correct": sum(r["exact"] for r in values),
        "status": Counter(r["status"] for r in values),
        "first_channel": Counter(r["observed_first"] for r in values),
        "reached_cap": sum(r["finish_reason"] == "length" for r in values),
        **{
            "mean_" + field: mean(r[field] for r in values)
            for field in ("prompt_tokens", "prefill_tokens", "sampled_tokens", "completion_tokens", "thinking_tokens")
        },
    }


def analyze(folder):
    by_arm = {}
    common = None
    for arm, model in MODELS.items():
        path = folder / f"{arm}.channels.json"
        report = read_report(path if path.exists() else path.with_suffix(".json.gz"))
        cfg = report["settings"]
        if cfg["model"] != model or cfg["tasks_sha256"] != REFERENCE_SHA256 or cfg["max_tokens"] != FULL:
            raise ValueError("Wrong checkpoint or tasks")
        conditions = {k: v for k, v in cfg.items() if k not in ("model", "revision")}
        if common is not None and common != conditions:
            raise ValueError("Mismatched settings")
        common = conditions
        rows = report["samples"]
        if len(rows) != 384 * len(CONDITIONS):
            raise ValueError("Unexpected panel size")
        groups = {}
        for panel in ("arc", "gsm"):
            sets = {
                v.name: {r["id"]: r for r in rows if r["condition"] == v.name and r["family"] == panel}
                for v in CONDITIONS
            }
            groups[panel] = sets
        by_arm[arm] = groups
    results = {}
    for panel in ("arc", "gsm"):
        models = {}
        for arm, groups in by_arm.items():
            rows = groups[panel]
            comparisons = {}
            for a, b in (
                ("medium-final", "medium-analysis"),
                ("medium-auto", "medium-analysis"),
                ("medium-auto", "medium-final"),
                ("medium-auto", "low-auto"),
            ):
                comparisons[b + "_minus_" + a] = contrast(rows[a], rows[b])
            models[arm] = {"summary": {k: describe(v) for k, v in rows.items()}, "contrasts": comparisons}
        between = {}
        for x, y in (("base", "harmony"), ("base", "self_code"), ("self_code", "harmony")):
            between[y + "_minus_" + x] = {
                c.name: contrast(by_arm[x][panel][c.name], by_arm[y][panel][c.name]) for c in CONDITIONS
            }
        results[panel] = {"models": models, "between": between}
    return {"settings": common, "panels": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    sys.stdout.write(json.dumps(analyze(parser.parse_args().folder), indent=2) + "\n")
