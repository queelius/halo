"""Evaluate Qwen3-0.6B or one compatible adapter on whole requests."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import hf_hub_download, snapshot_download

from lastcall.metrics import summary
from lastcall.probes import SEEDS, permute
from lastcall.protocol import filtered
from lastcall.score import engine, evaluate, hardware
from lastcall.task import BASE, REV, Case, load

DATA = "queelius/lastcall-halo"
DATA_REV = "1b997d2f72eaab43af547af6c7f13e84a29132fd"
ADAPTER = "queelius/lastcall-qwen3-06b-halo"
ADAPTER_REV = "34c1750bfd13fe9e6eb643d6bf7a0bbb81849e4b"
SHA = {
    "train.jsonl": "8afc09c3bac1ed0a716d627830a5155cf9b268825337e0ae736303916e6ae174",
    "sft.jsonl": "7308a7072c363e8e655796b82fe3f480340ea47ed4a9265e439ed31d4ecdd1a7",
    "original.jsonl": "99873c1ea3a361cb6d79b1194b5015ae54733836ae547279b09e1bce97df36f9",
    "strict.jsonl": "fc9d5dadafe40b81ee96840cdba5625251f01f67a1dc02a49c92d8af1607c7c0",
    "adapter_config.json": "e529bb7fac36cb46e1163f9ec01f6e5e0a3176d9575d0924ba67aade86468569",
    "adapter_model.safetensors": "93f08a33f9bb27dc693d8f62f4cbcfc3e19ff25ebd14053c7a72c4716b3dec3f",
}


@dataclass(frozen=True)
class Panel:
    cases: list[Case]
    training: list[Case]
    retained: set[str]


def checked(path: Path) -> Path:
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA[path.name]:
        raise ValueError(f"Digest mismatch for {path.name}")
    return path


def datafile(name: str, folder: Path | None = None) -> Path:
    path = (
        folder / name
        if folder is not None
        else Path(hf_hub_download(DATA, filename=name, repo_type="dataset", revision=DATA_REV))
    )
    return checked(path)


def panel(folder: Path | None, custom: Path | None) -> Panel:
    if custom is not None:
        cases = load(custom)
        return Panel(cases, [], {c.uid for c in cases})
    cases = load(datafile("original.jsonl", folder))
    strict = load(datafile("strict.jsonl", folder))
    train = load(datafile("train.jsonl", folder))
    ids = {c.uid for c in strict}
    if not ids or [c for c in cases if c.uid in ids] != strict:
        raise ValueError("Conservative cohort does not match the source")
    return Panel(cases, train, ids)


def open_model(name: str, base_dir: Path | None = None) -> tuple[Any, Any]:
    adapter = None
    if name == ADAPTER:
        patterns = ["adapter_config.json", "adapter_model.safetensors"]
        root = Path(snapshot_download(ADAPTER, revision=ADAPTER_REV, allow_patterns=patterns))
        for filename in patterns:
            checked(root / filename)
        adapter = str(root)
    elif name != BASE:
        adapter = name
    if base_dir is not None:
        return engine(str(base_dir), None, adapter)
    return engine(BASE, REV, adapter)


def measure(model: Any, tok: Any, data: Panel, seeds: list[int], batch: int) -> dict:
    """Use the same batches as measurement, then subset. Never filter on a prediction."""
    if not seeds or len(set(seeds)) != len(seeds) or batch < 1:
        raise ValueError("Specify distinct seeds and a positive batch size")
    runs = []
    for seed in seeds:
        torch.manual_seed(seed)
        items = [permute(c, seed) for c in data.cases]
        result = evaluate(model, tok, items, data.training, batch)
        rows = result["rows"]
        if [r["id"] for r in rows] != [c.uid for c in items]:
            raise ValueError("Missing or unordered results")
        subset = filtered(rows, data.retained)
        if len(subset) != len(data.retained) or not subset:
            raise ValueError("Incomplete cohort")
        runs.append(
            {
                "seed": seed,
                "input_sha256": result["hash"],
                "exact_set": summary(subset),
                "greedy_first": summary(subset, "greedy"),
                "original": summary(rows),
                "rows": rows,
            }
        )
    correct = sum(r["exact_set"]["exact"] for r in runs)
    n = sum(r["exact_set"]["n"] for r in runs)
    return {
        "correct": correct,
        "total": n,
        "exact_fraction": correct / n,
        "distinct_requests": len(data.retained),
        "batch": batch,
        "runs": runs,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default=ADAPTER, help="Base ID, candidate ID, or compatible PEFT adapter directory or ID"
    )
    parser.add_argument("--base-dir", type=Path, help="Local snapshot of the pinned base for offline runs")
    parser.add_argument("--data-dir", type=Path, help="Local copies of the pinned data files")
    parser.add_argument(
        "--cases", type=Path, help="Score every case in a fresh JSONL file without any reference filtering"
    )
    parser.add_argument("--out", type=Path, default=Path("/tmp/lastcall-eval.json"))
    parser.add_argument("--batch", type=int, default=96)
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int)
    seeds.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args(argv)
    dataset = panel(args.data_dir, args.cases)
    model, tok = open_model(args.model, args.base_dir)
    selected = args.seeds if args.seed is None else [args.seed]
    result = measure(model, tok, dataset, selected, args.batch)
    result.update(model=args.model, hardware=hardware(), cohort="custom" if args.cases else "strict")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, allow_nan=False) + "\n")
    report = {k: v for k, v in result.items() if k != "runs"}
    report["per_seed"] = {str(r["seed"]): r["exact_set"]["exact"] for r in result["runs"]}
    sys.stdout.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
