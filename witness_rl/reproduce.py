"""Recompute the results from archived completions and numeric logs, without GPU inference."""

import argparse
import hashlib
import json
import sys
import tarfile
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from witness_rl import CHECKPOINT_ID, MODEL_ID, PINNED_REVISIONS
from witness_rl.data import GSM_URL, SVAMP_URL, load_train
from witness_rl.reader_score import replay_reader
from witness_rl.replay import replay
from witness_rl.rewards import build_arms
from witness_rl.training_signal import replay_signal
from witness_rl.transfer_score import agreement, replay_paired
from witness_rl.verification_gap import summarize as verification_gap

ARTIFACTS = Path(__file__).with_name("artifacts")
HUB = (
    "https://huggingface.co/datasets/queelius/witness-rl-gemma4-halo/resolve/406ad8c48d5286cb71c6a2a4a11651e56833d7f4"
)


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    digest: str

    def fetch(self, cache: Path) -> Path:
        path = cache / self.name
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(self.url, timeout=90) as response:
                data = response.read(16 * 1024 * 1024)
        if hashlib.sha256(data).hexdigest() != self.digest:
            raise ValueError(f"Unexpected source digest for {self.name}")
        if not path.exists():
            with path.open("xb") as target:
                target.write(data)
        return path


GSM = Source(
    "gsm8k_gold.jsonl", f"{GSM_URL}/test.jsonl", "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
)
SVAMP = Source("svamp_gold.json", SVAMP_URL, "9b5590fce66ea78ecfc7d0fc4a91fb801ffe289340269f8d9d28b21acad04ae6")
POOL = Source(
    "rollout_pool.jsonl",
    f"{HUB}/rollout_pool.jsonl",
    "83dc8d68bb10ad3b8c066a6aa4850a5b27b4e5152bf66d68f65c609699e04f94",
)
ARCHIVE = Source(
    "trajectories.tar.gz",
    f"{HUB}/trajectories.tar.gz",
    "70dd1fae3b0cd25b998bf2a0091e90fa0b47523920be0a9da8ebe4d762594e99",
)


def _read(archive: tarfile.TarFile, name: str) -> bytes:
    info = archive.getmember(name)
    if not info.isfile() or info.size > 16 * 1024 * 1024:
        raise ValueError(f"Unexpected archive member {name}")
    with archive.extractfile(info) as stream:
        return stream.read()


def archived(source: Path, folder: Path) -> dict[str, Path]:
    """Read only regular files named by the original metrics and require an exact hash match."""
    reports = {}
    with tarfile.open(source, "r:gz") as archive:
        metadata = json.loads(_read(archive, "verified_metrics.json"))
        for key, run in metadata["evaluations"].items():
            name = Path(run["path"]).name
            data = _read(archive, f"evals/{name}")
            if hashlib.sha256(data).hexdigest() != run["sha256"]:
                raise ValueError(f"Unexpected report digest for {key}")
            path = folder / name
            with path.open("xb") as target:
                target.write(data)
            reports[key] = path
    return reports


def reproduce(cache: Path) -> dict:
    """Recompute every published table. The caller controls a writable source cache."""
    cache.mkdir(exist_ok=True, parents=True)
    gsm, svamp, pool, archive = (src.fetch(cache) for src in (GSM, SVAMP, POOL, ARCHIVE))
    with TemporaryDirectory() as temp:
        root = Path(temp)
        datasets = root / "arms"
        with pool.open(encoding="utf-8") as file:
            build_arms((json.loads(line) for line in file), load_train(), datasets, include_control=True)
        training = replay_signal(datasets, ARTIFACTS / "training_steps.json")
        paths = archived(archive, root)
        paths["prepend_format"] = ARTIFACTS / "h200" / "format.json"
        ordered = [paths[name] for name in sorted(paths, key=lambda key: (not key.startswith("base_"), key))]
        h200 = replay(gsm, svamp, list(combinations(ordered, 2)))
        gaps = {
            "h200": verification_gap(
                {
                    "base": paths["base_prepend"],
                    "answer": paths["prepend_answer"],
                    "format": paths["prepend_format"],
                    "witness": paths["prepend_witness"],
                }
            )
        }
    left, right = ARTIFACTS / "g4" / "base", ARTIFACTS / "g4" / "witness"
    g4_paths = (left / "heldout.json", right / "heldout.json")
    conditions = []
    for path, model in zip(g4_paths, (MODEL_ID, CHECKPOINT_ID), strict=True):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["model"] != model or report["model_revision"] != PINNED_REVISIONS[model]:
            raise ValueError(f"Unexpected checkpoint in {path}")
        conditions.append({k: v for k, v in report["runtime"].items() if k not in ("model", "revision")})
    g4 = replay(gsm, svamp, [g4_paths])
    if h200["conditions"] != g4["conditions"] or conditions[0] != conditions[1]:
        raise ValueError("Replication conditions differ")
    paired = replay_paired(ARTIFACTS / "paired", gsm, svamp)
    if paired["heldout"]["conditions"] != g4["conditions"]:
        raise ValueError("Unmatched held-out replication conditions")
    for platform in ("g4", "paired"):
        gaps[platform] = verification_gap(
            {arm: ARTIFACTS / platform / arm / "heldout.json" for arm in ("base", "witness")}
        )
    stability = {
        arm: agreement(
            json.loads((ARTIFACTS / "g4" / arm / "heldout.json").read_text()),
            json.loads((ARTIFACTS / "paired" / arm / "heldout.json").read_text()),
        )
        for arm in ("base", "witness")
    }
    return {
        "verification_gap": gaps,
        "paired": paired["heldout"],
        "transfer": paired["transfer"],
        "stability": stability,
        "h200": h200,
        "g4": g4,
        "training_signal": training,
        "order": replay_reader(left / "order.json", right / "order.json"),
        "stress": replay_reader(left / "stress.json", right / "stress.json", stress=True),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, required=True, help="Verified public inputs. Download missing files once."
    )
    parser.add_argument("--output-dir", type=Path, help="Optional fresh directory for all recomputed JSON tables")
    args = parser.parse_args()
    if any(p and p.resolve().is_relative_to(ARTIFACTS.parents[1]) for p in (args.cache, args.output_dir)):
        parser.error("Use scratch paths outside the repository")
    if args.output_dir:
        args.output_dir.mkdir(parents=True)
    for key, report in reproduce(args.cache).items():
        name = f"{key}.json"
        if args.output_dir:
            (args.output_dir / name).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        expected = json.loads((ARTIFACTS / "scores" / name).read_text(encoding="utf-8"))
        if expected != report:
            raise ValueError(f"Recomputed table differs from {name}")
        sys.stdout.write(f"Verified {name}\n")


if __name__ == "__main__":
    main()
