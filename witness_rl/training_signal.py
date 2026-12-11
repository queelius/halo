"""Replay the one-epoch runs' group normalization and sampler, checking each logged gradient norm."""

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from itertools import batched
from pathlib import Path

import yaml

from halo.trainers.grpo.objective.advantages import compute_group_advantages
from halo.trainers.grpo.offline.group_sampler import MultiGroupSampler
from witness_rl.rewards import ARMS, FORMAT_CONTROL


@dataclass(frozen=True)
class Signal:
    rewards: list[list[float]]
    advantages: list[float]
    order: list[tuple[int, ...]]
    by_step: list[bool]

    @property
    def stats(self) -> dict:
        return {
            "groups": len(self.rewards),
            "varying_groups": sum(max(group) != min(group) for group in self.rewards),
            "rows": len(self.advantages),
            "nonzero_advantages": sum(bool(x) for x in self.advantages),
            "steps": len(self.order),
            "steps_with_nonzero_advantage": sum(self.by_step),
        }

    def check_steps(self, rows: list[dict]) -> dict:
        """Verify this empirical relation for these runs only. A nonzero advantage need not imply a gradient."""
        tokens = 0
        for i, (row, active) in enumerate(zip(rows, self.by_step, strict=True), 1):
            norm = row["grad_norm"]
            seen = row["num_unmasked_output_tokens_seen"]
            if row["step"] != i or not math.isfinite(norm) or norm < 0 or (norm > 0) != active:
                raise ValueError(f"Step or gradient mismatch on step {i}")
            if type(seen) is not int or seen <= tokens:
                raise ValueError(f"Invalid token counter on step {i}")
            tokens = seen
        return {
            "matched_steps": len(rows),
            "tokens": tokens,
            "nonzero_grad_norm": sum(r["grad_norm"] > 0 for r in rows),
        }


def summarize(groups: list[list[float]], config: dict) -> Signal:
    """Use the same normalized advantages and single-rank shuffled row indices as offline GRPO."""
    if not groups or any(len(g) < 2 for g in groups):
        raise ValueError("Expected nonempty reward groups with repeated samples")
    advantages = [
        advantage
        for group in groups
        for advantage in compute_group_advantages(
            group, config["advantage_method"], config.get("best_completion_emphasis", 0.0)
        )
    ]
    indices = [i for i, group in enumerate(groups) for _ in group]
    sampler = MultiGroupSampler(indices, rank=0, world_size=1, shuffle=True, seed=config["data_seed"])
    order = list(batched(sampler, config["gradient_accumulation_steps"]))
    return Signal(groups, advantages, order, [any(advantages[i] for i in step) for step in order])


def compare(left: Signal, right: Signal) -> dict:
    if left.order != right.order or list(map(len, left.rewards)) != list(map(len, right.rewards)):
        raise ValueError("Expected matched group sizes and sampling order")
    edited = 0
    for before, after in zip(left.rewards, right.rewards, strict=True):
        edited += sum(a != b for a, b in zip(before, after, strict=True))
    pairs = list(zip(left.advantages, right.advantages, strict=True))
    changed = {i for i, (a, b) in enumerate(pairs) if a != b}
    denominator = math.hypot(*left.advantages) * math.hypot(*right.advantages)
    return {
        "edited_groups": sum(a != b for a, b in zip(left.rewards, right.rewards, strict=True)),
        "edited_rewards": edited,
        "changed_advantages": len(changed),
        "opposite_signs": sum(a * b < 0 for a, b in pairs),
        "affected_steps": sum(not changed.isdisjoint(step) for step in left.order),
        "cosine": math.fsum(a * b for a, b in pairs) / denominator if denominator else None,
    }


def replay_signal(datasets: Path, steps: Path) -> dict:
    """Require the expected order, batch sizes and training recipes before interpreting the logs."""
    logs = json.loads(steps.read_text(encoding="utf-8"))
    results, signals = {}, {}
    same_prompts, same_tokens = {}, {}
    shared_settings = None
    for name, record in logs.items():
        path = Path(__file__).with_name("configs") / f"offline_grpo_{name}_aws_retrain.yaml"
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        if (
            config["num_train_epochs"] != 1
            or config["per_device_train_batch_size"] != 1
            or config["kl_beta"] != 0
            or config.get("drop_degenerate_groups", False)
            or hashlib.sha256(path.read_bytes()).hexdigest() != record["config_sha256"]
        ):
            raise ValueError(f"Unmatched one-epoch configuration for {name}")
        settings = {k: v for k, v in config.items() if k not in ("dataset", "output_dir")}
        if shared_settings is None:
            shared_settings = settings
        elif shared_settings != settings:
            raise ValueError(f"Training settings differ for {name}")
        (source,) = config["dataset"]
        path = datasets / Path(source).name
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["dataset_sha256"]:
            raise ValueError(f"Dataset mismatch for {name}")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        arm = next(a for a in (*ARMS, FORMAT_CONTROL) if a.filename == path.name)
        traces = [(r["prompt"], r["completions"]) for r in rows]
        if traces != same_prompts.setdefault(arm.placement, traces):
            raise ValueError("Training data changed across rescorings")
        signal = summarize([row["rewards"] for row in rows], config)
        results[name] = {**signal.stats, **signal.check_steps(record["steps"])}
        seen = [r["num_unmasked_output_tokens_seen"] for r in record["steps"]]
        if seen != same_tokens.setdefault(arm.placement, seen):
            raise ValueError("Cumulative token counts changed across rescorings")
        signals[arm] = signal
    if set(signals) != {*ARMS, FORMAT_CONTROL}:
        raise ValueError("Expected every one-epoch arm")
    (witness,) = (arm for arm in ARMS if arm.witness)
    return {
        "steps_sha256": hashlib.sha256(steps.read_bytes()).hexdigest(),
        "runs": results,
        "format_to_witness": compare(signals[FORMAT_CONTROL], signals[witness]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, required=True)
    parser.add_argument("--steps", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = replay_signal(args.datasets, args.steps)
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(result, target, indent=2, allow_nan=False)
        target.write("\n")


if __name__ == "__main__":
    main()
