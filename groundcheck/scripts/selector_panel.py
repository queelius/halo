"""Prepare blinded checks for paired web citations and summarize the resulting anonymous votes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from groundcheck import VERDICTS, GroundCheckItem, load_jsonl, save_jsonl, verify_prediction
from groundcheck.cascade import replay
from groundcheck.compare import cluster_differences, paired_counts
from groundcheck.references import passages, render
from groundcheck.scripts.matched import ARMS, fingerprint, rotate
from groundcheck.scripts.panel_summary import READERS, ordered_votes
from groundcheck.scripts.quote_panel import SPLITS, quote_inputs
from groundcheck.scripts.restore_lines import restore_quotes


def variants(items: list[GroundCheckItem], root: Path) -> dict[str, list[dict]]:
    sources = {(it.split, it.problem_id): it.docs for it in items}
    runs = {}
    for arm in ARMS:
        direct = load_jsonl(root / "paired" / arm / "web_s42.jsonl")
        references = load_jsonl(root / "references" / arm / "web_s42.jsonl")
        runs[f"{arm}_direct"] = direct
        runs[f"{arm}_restored"] = [
            {**r, "content": restore_quotes(r["content"], sources[r["split"], r["problem_id"]])} for r in direct
        ]
        runs[f"{arm}_checklist"] = load_jsonl(root / "followup" / arm / "web_check_s42.jsonl")
        runs[f"{arm}_references"] = references
        runs[f"{arm}_cascade"] = replay(items, direct, references)
        runs[f"{arm}_reverse"] = load_jsonl(root / "references" / arm / "reverse_s42.jsonl")
        runs[f"{arm}_rotated"] = [
            {**r, "content": render(r["raw_content"], rotate(passages(sources[r["split"], r["problem_id"]]))) or ""}
            for r in references
        ]
    return runs


def strip_votes(items: list[GroundCheckItem], runs: dict[str, list[dict]], responses: Path) -> dict:
    questions, index = quote_inputs(items, runs)
    wanted = {q.problem_id for q in questions}
    votes = {}
    for model in READERS:
        rows = load_jsonl(responses / f"review_{model.split('/')[-1]}.jsonl")
        values = ordered_votes(questions, [r for r in rows if r["problem_id"] in wanted], model)
        votes[model] = {q.problem_id: v for q, v in zip(questions, values, strict=True)}
    lookup = {(r["arm"], r["split"], r["problem_id"]): r["quote_key"] for r in index}
    result = {}
    for label, rows in runs.items():
        content = {(r["split"], r["problem_id"]): r["content"] for r in rows}
        passed = [verify_prediction(content[it.split, it.problem_id], it).strict_grounded_ok for it in items]
        order = [lookup.get((label, it.split, it.problem_id)) for it in items]
        result[label] = {
            "strict": passed,
            "votes": {model: [vote.get(key) for key in order] for model, vote in votes.items()},
        }
    return {"items_sha256": fingerprint(items), "unique_sets": len(questions), "arms": result}


def summarize(items: list[GroundCheckItem], saved: dict, full: dict) -> dict:
    if fingerprint(items) != saved["items_sha256"]:
        raise ValueError("Item order mismatch")
    for panel in [full, *(entry["votes"] for entry in saved["arms"].values())]:
        if set(panel) != set(READERS) or any(
            len(values) != len(items) or any(v is not None and v not in VERDICTS for v in values)
            for values in panel.values()
        ):
            raise ValueError("Incomplete or invalid reader votes")
    for entry in saved["arms"].values():
        if len(entry["strict"]) != len(items) or not all(isinstance(p, bool) for p in entry["strict"]):
            raise ValueError("Incomplete or invalid strict passes")
    evidence = [i for i, it in enumerate(items) if it.verdict != "UNVERIFIABLE"]
    agreed = [i for i in evidence if all(full[m][i] == items[i].verdict for m in READERS)]
    result = {}
    for name, subset in (("all_evidence", evidence), ("full_agreement", agreed)):
        counts = {}
        for arm, data in saved["arms"].items():
            counts[arm] = [
                data["strict"][i] and all(data["votes"][m][i] == items[i].verdict for m in READERS) for i in subset
            ]
        pairs = {}
        cascades = {}
        for arm in ARMS:
            direct = counts[f"{arm}_direct"]
            refs = counts[f"{arm}_references"]
            cascade = counts[f"{arm}_cascade"]
            cascades[arm] = paired_counts([b - a for a, b in zip(direct, cascade, strict=True)])
            pairs[arm] = paired_counts([b - a for a, b in zip(direct, refs, strict=True)])
        policies = {}
        for method in ("direct", "references", "cascade"):
            left, right = (counts[f"{arm}_{method}"] for arm in ARMS)
            changes = [b - a for a, b in zip(left, right, strict=True)]
            by_host = {}
            for i, delta in zip(subset, changes, strict=True):
                by_host.setdefault(items[i].host, []).append(delta)
            joint = [
                j for j, i in enumerate(subset) if all(saved["arms"][f"{arm}_{method}"]["strict"][i] for arm in ARMS)
            ]
            policies[method] = {
                "base_to_final": paired_counts(changes),
                "by_primary_host": cluster_differences({h: (len(v), sum(v)) for h, v in by_host.items()})
                if by_host
                else {},
                "when_both_strict": {
                    "items": len(joint),
                    "base": sum(left[j] for j in joint),
                    "final": sum(right[j] for j in joint),
                },
            }
        result[name] = {
            "policy_pairs": policies,
            "strict": {arm: sum(data["strict"][i] for i in subset) for arm, data in saved["arms"].items()},
            "items": len(subset),
            "passed": {arm: sum(out) for arm, out in counts.items()},
            "direct_to_references": pairs,
            "direct_to_cascade": cascades,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, help="Parent of paired/, followup/ and references/")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--queue", type=Path, help="Prepare new queries from raw predictions")
    action.add_argument("--responses", type=Path, help="Read Nebius replies and replace the saved votes")
    artifacts = Path(__file__).resolve().parents[1] / "artifacts"
    parser.add_argument("--votes", type=Path, default=artifacts / "selector_votes.json")
    parser.add_argument("--full", type=Path, default=artifacts / "panel_votes.json")
    args = parser.parse_args()
    items = [GroundCheckItem.from_dict(r) for s in SPLITS for r in load_jsonl(args.data / f"{s}.jsonl")]
    if args.queue or args.responses:
        if not args.predictions:
            parser.error("Raw predictions are required here")
        runs = variants(items, args.predictions)
        if args.queue:
            queries, _ = quote_inputs(items, runs)
            save_jsonl(args.queue, [q.to_dict() for q in queries])
            return
        saved = strip_votes(items, runs, args.responses)
        args.votes.write_text(json.dumps(saved, separators=(",", ":")) + "\n")
    saved = json.loads(args.votes.read_text())
    full = json.loads(args.full.read_text())["full"]
    print(json.dumps(summarize(items, saved, full), indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
