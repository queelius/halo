"""Reselect programs from local generation files using only standalone, sandboxed executions."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from harmony_mirage.inference import HarmonyDecoder
from harmony_mirage.paired import read_report
from harmony_mirage.proximity import digest as text_digest
from harmony_mirage.sandbox import extract_python, score

from . import progress
from .compiled import training
from .compiled_stress import BANK
from .embedded import normalize, program
from .model_paths import locate
from .render import encode
from .score_probe import digest, fingerprint, read_samples


def generation(path, tasks, expected, membership):
    from transformers import AutoTokenizer  # noqa: PLC0415

    cfg, samples = read_samples(path, tasks, ["alternate"])
    if any(cfg[k] != expected[k] for k in ("model", "revision", "effort", "max_tokens", "template_sha256")):
        raise ValueError("Different generation condition")
    tokenizer = AutoTokenizer.from_pretrained(locate(cfg["model"]))
    decoder = HarmonyDecoder(tokenizer)
    responses = {}
    for task, row in samples:
        uid = task.task_id
        if uid not in membership:
            continue
        if fingerprint(encode(task, tokenizer, cfg["effort"])) != row["prompt_sha256"]:
            raise ValueError("Changed tokenized prompt")
        if not 0 < len(row["tokens"]) <= cfg["max_tokens"] or uid in responses:
            raise ValueError("Invalid generation")
        content = decoder.generation(row["tokens"], row["finish"], None).content
        responses[uid] = (extract_python(content), len(row["tokens"]))
    if responses.keys() != membership.keys():
        raise ValueError("Incomplete proposal panel")
    return responses


def certify(uid, source, cases):
    """Keep the original worker and checker. Reject any unsupported I/O contract."""
    if source is None:
        return "missing_code", 0, None
    try:
        template = normalize(source)
    except (SyntaxError, ValueError):
        return "unsupported", 0, None
    checked = 0
    status = None
    for key in (uid, *(k for k in cases if k != uid)):
        values, target = cases[key]
        result = score(program(template, values), target).status
        checked += 1
        if result != "pass":
            if key == uid:
                return "own_failure", checked, None
            status = "transfer_failure"
    if status is not None:
        return status, checked, None
    return "pass", checked, text_digest(template)


def assess(label, draws, membership, problems, workers):
    def check(uid):
        source, count = draws[uid]
        group = membership[uid]
        status, checked, template = certify(uid, source, problems[group])
        return {
            "source": label,
            "task_id": uid,
            "group": group,
            "program": text_digest(source) if source is not None else None,
            "completion_tokens": count,
            "status": status,
            "checked": checked,
            "template_sha256": template,
        }

    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, row in enumerate(pool.map(check, sorted(membership)), 1):
            results.append(row)
            if n % 20 == 0 or n == len(membership):
                progress(f"::clab::progress {n}/{len(membership)}")
    return results


def compare_bank(programs, rows):
    groups = defaultdict(dict)
    for r in rows:
        if r["status"] == "pass":
            groups[r["group"]][r["program"]] = r
    result = {}
    for key, ref in programs.items():
        lookup = groups[key]
        candidate = lookup[min(lookup)] if lookup else None
        result[key] = {
            "qualified": len(lookup),
            "same_eligible_set": set(lookup) == set(ref["eligible"]),
            "selected": candidate["program"] if candidate else None,
            "same_selected": bool(candidate)
            and all(candidate[k] == ref[k] for k in ("source", "task_id", "template_sha256"))
            and candidate["program"] == ref["candidate_sha256"],
        }
    return result


def run(tasks, folder, packet, workers):
    if digest(packet) != BANK:
        raise ValueError("Changed reference archive")
    data = read_report(packet)
    membership = data["training"]
    parser, plain = training(tasks, membership)
    problems = defaultdict(dict)
    for question in plain:
        uid = question["task_id"]
        key, payload = parser.parse(question["prompt"])
        if key != membership[uid]:
            raise ValueError("Changed development parser")
        problems[key][uid] = (payload, int(question["answer"]))
    rows = []
    sources = {}
    for label, meta in data["models"].items():
        path = folder / (label + ".gz")
        progress("::clab::phase", label)
        sources[label] = digest(path)
        inputs = generation(path, tasks, meta, membership)
        rows.extend(assess(label, inputs, membership, problems, workers))
    return {
        "sources": sources,
        "reference": BANK,
        "records": rows,
        "selection": compare_bank(data["programs"], rows),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tasks", "folder", "packet", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    result = run(args.tasks, args.folder, args.packet, args.workers)
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    progress(Counter(r["status"] for r in result["records"]))
    for field in ("same_eligible_set", "same_selected"):
        progress(field, sum(s[field] for s in result["selection"].values()))
