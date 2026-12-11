"""Compute host-cluster sensitivity for changes to the evidence interface."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from groundcheck import GroundCheckItem, load_jsonl
from groundcheck.scripts.matched import ARMS, SEEDS, fingerprint, restore
from groundcheck.scripts.quote_panel import SPLITS
from groundcheck.scripts.stability import paired_hosts


def web_runs(web: list[GroundCheckItem], artifacts: Path) -> dict[str, list[list[dict]]]:
    """Load each seed in the same order and check the input hash before indexing."""
    runs = {}
    digest = fingerprint(web)
    for study in ("matched", "references", "cascade"):
        block = json.loads((artifacts / f"{study}_outcomes.json").read_text())["web"]
        if block["items_sha256"] != digest:
            raise ValueError("Inputs changed")
        for arm in ARMS:
            runs[f"{study}_{arm}"] = [restore(web, block[str(seed)][arm]) for seed in SEEDS]
    return runs


def compare(web: list[GroundCheckItem], runs: dict[str, list[list[dict]]], jobs: int = 1, draws: int = 25000) -> dict:
    tests = [(f"matched_{arm}", f"{policy}_{arm}") for arm in ARMS for policy in ("references", "cascade")] + [
        ("cascade_base", "cascade_final"),
        ("cascade_base", "matched_final"),
        ("references_base", "references_final"),
        ("matched_base", "matched_final"),
    ]
    with ProcessPoolExecutor(max_workers=jobs) as proc:
        work = {
            f"{a}_to_{b}": proc.submit(paired_hosts, web, list(zip(runs[a], runs[b], strict=True)), draws=draws)
            for a, b in tests
        }
        return {k: f.result() for k, f in work.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--artifacts", type=Path, default=Path("groundcheck/artifacts"))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    web = [GroundCheckItem.from_dict(r) for s in SPLITS for r in load_jsonl(args.data / f"{s}.jsonl")]
    print(json.dumps(compare(web, web_runs(web, args.artifacts), jobs=args.jobs), indent=2, sort_keys=True))  # noqa: T201


if __name__ == "__main__":
    main()
