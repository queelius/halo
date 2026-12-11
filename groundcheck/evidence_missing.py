"""Follow-up counterfactuals in which an unrelated field takes the place of a missing fact."""

from __future__ import annotations

import argparse
from pathlib import Path
from random import Random

from .evidence_swap import Layout
from .schema import VERDICTS, GroundCheckItem, save_jsonl


def _triplet(rng: Random, layout: Layout, serial: int) -> list[GroundCheckItem]:
    n = rng.randint(6, 11)
    codes = [f"Orchid-{v}" for v in rng.sample(range(1000, 4000), n)]
    amounts = [str(v) for v in rng.sample(range(5000, 9000), n)]
    order = rng.sample(range(n), n)
    primary = codes[0]
    subject = primary
    extra = ""
    extra_anchors: list[str] = []
    date = ""
    if layout == Layout.JOIN:
        aliases = [f"Client-{v}" for v in rng.sample(range(1000, 4000), n)]
        subject = aliases[0]
        lines = ["# Client profiles"]
        lines.extend(f"{aliases[i]} uses the configuration of {codes[i]}." for i in rng.sample(range(n), n))
        extra = "\n".join(lines)
        extra_anchors = [subject, primary]
    if layout == Layout.REPLACEMENT:
        old = rng.sample(amounts, n)
        lines = ["# January 2026 configuration"]
        lines.extend(f"For {codes[i]} the page size is {old[i]} records." for i in rng.sample(range(n), n))
        extra = "\n".join(lines)
        date = " in June 2026"
    reverse = rng.choice((False, True))
    claim = f"The page size for {subject}{date} is {amounts[0]} records."
    questions = []
    for target, verdict in enumerate(VERDICTS):
        # Only exchange complete entity names between three facts. All word counts stay fixed.
        names = codes.copy()
        names[0], names[target] = names[target], names[0]
        if layout == Layout.TABLE:
            lines = ["# Project settings", "| Project | Setting | Value |", "| --- | --- | --- |"]
        elif layout == Layout.REPLACEMENT:
            lines = [
                "# June 2026 configuration",
                "This edition supersedes every earlier configuration. No settings carry over.",
            ]
        else:
            lines = ["# Project settings"]
        for i in order:
            prop, unit = ("request timeout", "seconds") if i == 2 else ("page size", "records")
            if layout == Layout.TABLE:
                lines.append(f"| {names[i]} | {prop} | {amounts[i]} {unit} |")
            else:
                lines.append(f"For {names[i]} the {prop} is {amounts[i]} {unit}.")
        sources = [("\n".join(lines), [primary, amounts[target]])]
        if extra:
            sources.append((extra, extra_anchors))
        if reverse:
            sources.reverse()
        docs = {f"DOC {i}": text for i, (text, _) in enumerate(sources, 1)}
        anchors = {f"DOC {i}": keys for i, (_, keys) in enumerate(sources, 1) if keys and verdict != "UNVERIFIABLE"}
        questions.append(
            GroundCheckItem(
                problem_id=f"{layout}_{serial:03d}_{target}",
                split="evidence_missing",
                regime=layout.value,
                host="synthetic.invalid",
                url="",
                verdict=verdict,
                claim=claim,
                docs=docs,
                gold_doc_ids=list(anchors),
                gold_anchors_by_doc=anchors,
                claimed_value=amounts[0] if verdict == "CONTRADICTED" else "",
                doc_value=amounts[1] if verdict == "CONTRADICTED" else "",
            )
        )
    return questions


def build_items(*, seed: int = 20261212, per_layout: int = 30) -> list[GroundCheckItem]:
    if per_layout < 1:
        raise ValueError("Expected a positive count")
    rng = Random(seed)
    rows = [item for layout in Layout for i in range(per_layout) for item in _triplet(rng, layout, i)]
    rng.shuffle(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    save_jsonl(args.dataset, [item.to_dict() for item in build_items()])


if __name__ == "__main__":
    main()
