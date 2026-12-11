"""Audit or recreate the per-item outcomes of the paired evaluation without distributing replies."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from groundcheck import GroundCheckItem, load_jsonl, parse_json_obj, verify_prediction
from groundcheck.compare import cluster_differences, paired_counts
from groundcheck.evidence_missing import build_items as missing_items
from groundcheck.evidence_swap import build_items as swap_items
from groundcheck.evidence_swap import summarize_triplets
from groundcheck.references import Passage, passages, render
from groundcheck.scripts.quote_panel import SPLITS
from groundcheck.scripts.restore_lines import restore_quotes
from groundcheck.scripts.stability import paired_hosts

ARMS = ("base", "final")
SEEDS = (42, 137, 2026)
BOOL_FIELDS = ("strict_grounded_ok", "verdict_ok", "fabricated_quote")
COUNTS = ("prompt_tokens", "completion_tokens", "cited_chars")
FIELDS = (*BOOL_FIELDS, *COUNTS, "truncated", "line_restored_strict")
REFERENCE_FIELDS = ("unresolved", "rotated_strict")
CASCADE_FIELDS = ("requested", "replaced")


class Study(StrEnum):
    PAIRED = "paired"
    FOLLOWUP = "followup"
    REFERENCES = "references"
    CASCADE = "cascade"


@dataclass(frozen=True)
class Task:
    items: list[GroundCheckItem]
    seeds: tuple[int, ...]


def tasks(study: Study, web: list[GroundCheckItem]) -> dict[str, Task]:
    if study == Study.PAIRED:
        return {"web": Task(web, SEEDS), "swap": Task(swap_items(), SEEDS)}
    missing = missing_items()
    if study == Study.CASCADE:
        return {"web": Task(web, SEEDS), "missing": Task(missing, (42,))}
    if study == Study.FOLLOWUP:
        return {
            "missing": Task(missing, (42, 137)),
            "missing_check": Task(missing, (42,)),
            "swap_check": Task(swap_items(), (42,)),
            "web_check": Task(web, (42,)),
        }
    return {"web": Task(web, SEEDS), "reverse": Task(web, (42,)), "missing": Task(missing, (42,))}


def rotate(options: list[Passage]) -> list[Passage]:
    """Only for a negative control, rotate selected text to the next passage in each source."""
    rotated = []
    for doc in dict.fromkeys(p.doc_id for p in options):
        rows = [p for p in options if p.doc_id == doc]
        rotated.extend(Passage(p.ref, doc, q.quote) for p, q in zip(rows, rows[1:] + rows[:1], strict=True))
    return rotated


def fingerprint(items: list[GroundCheckItem]) -> str:
    data = json.dumps([it.to_dict() for it in items], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def strip_rows(items: list[GroundCheckItem], rows: list[dict[str, Any]]) -> dict[str, list]:
    """Align by (split, id), check the verifier and retain only scores in public question order."""
    index = {(r["split"], r["problem_id"]): r for r in rows}
    if len(index) != len(rows) or len(items) != len(rows) or set(index) != {(i.split, i.problem_id) for i in items}:
        raise ValueError("Expected one prediction per item")
    by_id = "raw_content" in rows[0]
    fields = FIELDS + (REFERENCE_FIELDS if by_id else CASCADE_FIELDS if "requested" in rows[0] else ())
    result: dict[str, list] = {key: [] for key in fields}
    for item in items:
        row = index[item.split, item.problem_id]
        check = verify_prediction(row["content"], item)
        if row["finish_reason"] not in ("stop", "length") or any(row[k] != getattr(check, k) for k in BOOL_FIELDS):
            raise ValueError("Prediction incomplete or disagrees with verifier")
        for key in BOOL_FIELDS:
            result[key].append(row[key])
        parsed = parse_json_obj(row["content"]) if check.parse_ok else None
        evidence = parsed["evidence"] if parsed else []
        result["cited_chars"].append(
            sum(len(e["quote"]) for e in evidence if isinstance(e, dict) and isinstance(e.get("quote"), str))
        )
        result["prompt_tokens"].append(row["prompt_tokens"])
        result["completion_tokens"].append(row["completion_tokens"])
        fixed = restore_quotes(row["content"], item.docs)
        result["line_restored_strict"].append(verify_prediction(fixed, item).strict_grounded_ok)
        if "requested" in fields:
            for k in CASCADE_FIELDS:
                result[k].append(row[k])
        if by_id:
            choices = passages(item.docs)
            original = render(row["raw_content"], choices)
            if (original is None) != row["unresolved"] or (original or "") != row["content"]:
                raise ValueError("Renderer output changed")
            result["unresolved"].append(row["unresolved"])
            negative = render(row["raw_content"], rotate(choices))
            result["rotated_strict"].append(verify_prediction(negative, item).strict_grounded_ok)
        result["truncated"].append(row["finish_reason"] == "length")
    return result


def restore(items: list[GroundCheckItem], outcomes: dict[str, list]) -> list[dict[str, Any]]:
    allowed = (set(FIELDS), set(FIELDS + REFERENCE_FIELDS), set(FIELDS + CASCADE_FIELDS))
    if set(outcomes) not in allowed or any(len(values) != len(items) for values in outcomes.values()):
        raise ValueError("Invalid outcome columns")
    records = []
    for i, item in enumerate(items):
        results = {k: v[i] for k, v in outcomes.items()}
        for field, value in results.items():
            if field in COUNTS:
                if type(value) is not int or value < 0:
                    raise ValueError("Invalid count")
            elif not isinstance(value, bool):
                raise ValueError("Expected Boolean field")
        if results["strict_grounded_ok"] and (not results["verdict_ok"] or results["fabricated_quote"]):
            raise ValueError("Inconsistent strict pass")
        records.append({"split": item.split, "problem_id": item.problem_id, **results})
    return records


def compare_triplets(items: list[GroundCheckItem], left: list[dict], right: list[dict]) -> dict:
    result = {name: summarize_triplets(items, rows) for name, rows in zip(ARMS, (left, right), strict=True)}
    groups = defaultdict(list)
    for item in items:
        groups[item.claim].append(item.problem_id)
    paired = []
    for rows in (left, right):
        index = {r["problem_id"]: r["strict_grounded_ok"] for r in rows}
        paired.append([all(index[k] for k in group) for group in groups.values()])
    result["strict_pairs"] = paired_counts([b - a for a, b in zip(*paired, strict=True)])
    return result


def totals(rows: list[dict]) -> dict:
    fields = FIELDS + (
        REFERENCE_FIELDS if "unresolved" in rows[0] else CASCADE_FIELDS if "requested" in rows[0] else ()
    )
    return {"n": len(rows), **{key: sum(r[key] for r in rows) for key in fields}}


def by_verdict(items: list[GroundCheckItem], pairs: list[tuple[list[dict], list[dict]]]) -> dict:
    """Account for the net gains without treating repeated predictions as independent."""
    groups = defaultdict(list)
    for pair in pairs:
        for item, left, right in zip(items, *pair, strict=True):
            if any((row["split"], row["problem_id"]) != (item.split, item.problem_id) for row in (left, right)):
                raise ValueError("Unaligned prediction")
            groups[item.verdict].append((item.host, left, right))
    result = {}
    for label, rows in sorted(groups.items()):
        summary = {"n": len(rows)}
        for metric in BOOL_FIELDS:
            hosts = defaultdict(list)
            for h, left, right in rows:
                hosts[h].append(right[metric] - left[metric])
            summary[metric] = {
                "base": sum(left[metric] for _, left, _ in rows),
                "final": sum(right[metric] for _, _, right in rows),
                "by_primary_host": cluster_differences({key: (len(d), sum(d)) for key, d in hosts.items()}),
            }
        result[label] = summary
    return result


def summarize(datasets: dict[str, Task], saved: dict) -> dict:
    report = {}
    for task, spec in datasets.items():
        items = spec.items
        block = saved[task]
        if fingerprint(items) != block["items_sha256"]:
            raise ValueError("Questions or ordering changed")
        pairs = []
        trials = {}
        for seed in spec.seeds:
            left, right = (restore(items, block[str(seed)][arm]) for arm in ARMS)
            pairs.append((left, right))
            record = {"base": totals(left), "final": totals(right)}
            if items[0].split in ("evidence_swap", "evidence_missing"):
                record["triplets"] = compare_triplets(items, left, right)
            else:
                record["strict_pairs"] = paired_counts(
                    [b["strict_grounded_ok"] - a["strict_grounded_ok"] for a, b in zip(left, right, strict=True)]
                )
            trials[str(seed)] = record
        report[task] = {
            "runs": trials,
            "pooled": {name: totals([row for pair in pairs for row in pair[i]]) for i, name in enumerate(ARMS)},
        }
        if task in ("web", "web_check", "reverse"):
            report[task]["by_verdict"] = by_verdict(items, pairs)
        if task == "web":
            report[task]["stability"] = paired_hosts(items, pairs)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--study", type=Study, choices=tuple(Study), default=Study.PAIRED)
    parser.add_argument("--outcomes", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, help="If set, recompute outcomes from base/ and final/ data")
    args = parser.parse_args()
    web = [GroundCheckItem.from_dict(r) for split in SPLITS for r in load_jsonl(args.data / f"{split}.jsonl")]
    datasets = tasks(args.study, web)
    if args.predictions:
        saved = {
            task: {
                "items_sha256": fingerprint(spec.items),
                **{
                    str(seed): {
                        arm: strip_rows(spec.items, load_jsonl(args.predictions / arm / f"{task}_s{seed}.jsonl"))
                        for arm in ARMS
                    }
                    for seed in spec.seeds
                },
            }
            for task, spec in datasets.items()
        }
        args.outcomes.write_text(json.dumps(saved, separators=(",", ":")) + "\n")
    else:
        saved = json.loads(args.outcomes.read_text())
    print(json.dumps(summarize(datasets, saved), indent=2, sort_keys=True))  # noqa: T201


if __name__ == "__main__":
    main()
