"""Run MBPP rollouts, paired offline GRPO and evaluation on one Modal H200 per GPU stage.

Start with `modal run mbpp_h2/modal/run_modal_gptoss.py --action smoke`.
`rollout` requires --judge-model and a named --judge-secret with the provider's environment key.
`train`, `eval` and `upload_hf` use the same --run-id and --arm. Use --arm base for base evaluation.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import modal

WORKSPACE = Path("/workspace")
LOCAL = Path(__file__).resolve().parent.parent.parent if modal.is_local() else WORKSPACE
MOUNT = Path("/mnt/halo-gptoss")
CONFIGS = WORKSPACE / "mbpp_h2/configs"
ARMS = tuple(
    sorted(
        recipe.name.removeprefix("offline_grpo_").removesuffix("_aws_retrain.yaml")
        for recipe in (LOCAL / "mbpp_h2/configs").glob("offline_grpo_*_aws_retrain.yaml")
    )
)
app = modal.App("halo-gptoss-mbpp")
volume = modal.Volume.from_name("halo-gptoss-vol", create_if_missing=True, version=2)
mounts = {str(MOUNT): volume}


def _add_sources(image: modal.Image) -> modal.Image:
    image = image.add_local_dir(
        LOCAL / "mbpp_h2",
        remote_path="/workspace/mbpp_h2",
        ignore=lambda path: Path(path).name != "configs" and Path(path).suffix not in {".py", ".yaml"},
    )
    return image.add_local_file(
        LOCAL / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
        remote_path="/workspace/jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
    )


env = {"HF_HOME": str(MOUNT / "hf"), "HF_DATASETS_CACHE": str(MOUNT / "hf/datasets")}
train_image = _add_sources(
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({**env, "HALO_DATA_ROOT": str(MOUNT), "CUDA_DEVICE_MAX_CONNECTIONS": "1"})
)
serve_image = _add_sources(
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    # Halo's sitecustomize loads the Harmony patches. Keep the image PYTHONPATH and install Modal's client.
    .run_commands(
        'command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env({**env, "VLLM_SERVER_DEV_MODE": "0"})
)


def _run_path(run_id: str) -> Path:
    if not run_id or run_id in {".", ".."} or Path(run_id).name != run_id:
        raise ValueError("--run-id must be a single directory name")
    return MOUNT / "runs" / run_id


def _invoke(*args: str | Path) -> None:
    subprocess.run([sys.executable, *map(str, args)], cwd=WORKSPACE, check=True)


@app.function(image=serve_image, gpu="H200", cpu=4, volumes=mounts, timeout=24 * 3600)
def generate_pool(run_id: str, smoke: bool = False) -> str:
    volume.reload()
    run = _run_path(run_id)
    run.mkdir(parents=True, exist_ok=True)
    out = run / "pool"
    if not out.exists():
        if smoke:
            _invoke(
                "-c",
                "from mbpp_h2.data import MbppTask\n"
                "from mbpp_h2.sandbox import eval_mbpp_code_decoupled\n"
                "task = MbppTask(0, 'Copy an integer.', ('assert f(1) == 1', 'assert f(2) == 2'))\n"
                "if eval_mbpp_code_decoupled('def f(x): return x', task) != (True, True):\n"
                "    raise RuntimeError('MBPP sandbox failed the identity-function preflight')",
            )
        with tempfile.TemporaryDirectory(dir=run) as tmp:
            staging = Path(tmp) / "pool"
            staging.mkdir()
            args = ["--n", "2", "--limit", "2", "--t0-output", str(staging / "t0.jsonl")] if smoke else []
            _invoke("-m", "mbpp_h2.rollout", "generate", "--output", staging / "rollout.jsonl", *args)
            staging.rename(out)
        volume.commit()
    return str(out / "rollout.jsonl")


def _last_checkpoint(output: Path) -> Path:
    checkpoints = []
    for state in output.glob("checkpoint-*/trainer_state.json"):
        metadata = json.loads(state.read_text())
        if metadata["global_step"] > 0 and metadata["global_step"] == metadata["max_steps"]:
            checkpoints.append(state.parent)
    if len(checkpoints) != 1:
        raise RuntimeError(f"Expected one completed final training checkpoint under {output}")
    checkpoint = checkpoints[0]
    index = checkpoint / "model.safetensors.index.json"
    names = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if not names or not all((checkpoint / name).is_file() for name in {*names, "config.json", "tokenizer.json"}):
        raise RuntimeError(f"Incomplete merged model in {checkpoint}")
    return checkpoint


@app.function(image=train_image, gpu="H200", memory=131072, volumes=mounts, timeout=24 * 3600)
def train_arm(run_id: str, arm: str, smoke: bool = False) -> str:
    import yaml  # noqa: PLC0415 -- installed in the Halo image

    if arm not in ARMS:
        raise ValueError(f"Unknown training arm {arm!r}")
    volume.reload()
    run = _run_path(run_id)
    config_path = CONFIGS / f"offline_grpo_{arm}_aws_retrain.yaml"
    config = yaml.safe_load(config_path.read_text())
    source = run / "pool/t0.jsonl" if smoke else run / "datasets" / Path(config["dataset"][0]).name
    if not source.is_file():
        raise FileNotFoundError(f"Missing paired training data at {source}; run the rollout stage first.")
    output = run / arm
    if output.is_dir():
        return str(_last_checkpoint(output))
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        staging = Path(tmp) / arm
        config.update(dataset=[str(source)], output_dir=str(staging))
        if smoke:
            config.update(
                max_steps=1, gradient_accumulation_steps=2, warmup_steps=0, save_strategy="steps", save_steps=1
            )
        adapted = Path(tmp) / config_path.name
        adapted.write_text(yaml.safe_dump(config))
        _invoke("scripts/training/grpo/offline.py", adapted)
        checkpoint = _last_checkpoint(staging)
        staging.rename(output)
    volume.commit()
    return str(output / checkpoint.name)


@app.function(image=serve_image, gpu="H200", cpu=4, volumes=mounts, timeout=24 * 3600)
def evaluate_arm(run_id: str, arm: str, split: str, seeds: str) -> str:
    if arm not in (*ARMS, "base") or split not in ("eval_unseen", "eval_fresh", "all"):
        raise ValueError(f"Unknown evaluation arm or split: {arm}, {split}")
    volume.reload()
    run = _run_path(run_id)
    output = run / "evals"
    output.mkdir(parents=True, exist_ok=True)
    seed_ids = [int(seed) for seed in seeds.split(",")]
    report = output / f"{arm}-{split}-{'-'.join(map(str, seed_ids))}.json"
    model_args = [] if arm == "base" else ["--model", str(_last_checkpoint(run / arm))]
    _invoke("-m", "mbpp_h2.eval", *model_args, "--split", split, "--seeds", seeds, "--output", report)
    volume.commit()
    return str(report)


@app.cls(image=train_image, volumes=mounts, timeout=24 * 3600)
class Artifacts:
    """Only these CPU jobs receive the named judge or Hub secret."""

    @modal.method()
    def score(self, run_id: str, judge_base: str, judge_model: str) -> str:
        volume.reload()
        run = _run_path(run_id)
        out = run / "datasets"
        request = {"judge_base": judge_base, "judge_model": judge_model}
        if out.exists():
            if json.loads((out / "judge.json").read_text()) != request:
                raise ValueError("This run already uses another judge. Supply a fresh --run-id.")
        else:
            try:
                with tempfile.TemporaryDirectory(dir=run) as tmp:
                    staging = Path(tmp) / "datasets"
                    staging.mkdir()
                    _invoke(
                        "-m",
                        "mbpp_h2.rollout",
                        "score",
                        "--pool",
                        run / "pool/rollout.jsonl",
                        "--output-dir",
                        staging,
                        "--score-cache",
                        run / "judge-scores",
                        "--judge-base",
                        judge_base,
                        "--judge-model",
                        judge_model,
                    )
                    (staging / "judge.json").write_text(json.dumps(request) + "\n")
                    staging.rename(out)
            finally:
                volume.commit()
        return str(out)

    @modal.method()
    def upload(self, run_id: str, arm: str, repo_id: str, dataset_repo: str) -> list[str]:
        from huggingface_hub import CommitOperationAdd, HfApi  # noqa: PLC0415 -- supplied by the Halo image

        volume.reload()
        run = _run_path(run_id)
        api = HfApi(token=os.environ["HF_TOKEN"])
        revisions = []
        for destination, kind in ((repo_id, "model"), (dataset_repo, "dataset")):
            if not destination:
                continue
            if kind == "model":
                checkpoint = _last_checkpoint(run / arm)
                files = [
                    p
                    for p in checkpoint.iterdir()
                    if p.is_file()
                    and (
                        p.suffix in {".safetensors", ".jinja"}
                        or p.name
                        in {
                            "config.json",
                            "generation_config.json",
                            "model.safetensors.index.json",
                            "tokenizer.json",
                            "tokenizer_config.json",
                            "special_tokens_map.json",
                        }
                    )
                ]
                card = (
                    "---\nbase_model: unsloth/gpt-oss-20b-BF16\ndatasets:\n- google-research-datasets/mbpp\n---\n"
                    f"# MBPP offline GRPO\n\nWhite Circle Halo Competition, ft-gpt-oss. Reward arm: {arm}.\n"
                )
            else:
                files = sorted((run / "datasets").glob("grpo_arm*.jsonl"))
                if len(files) != len(ARMS):
                    raise ValueError("Run the rollout and scoring stage before uploading the paired datasets")
                configs = "\n".join(
                    f"- config_name: {p.stem}\n  data_files:\n  - split: train\n    path: {p.name}" for p in files
                )
                card = (
                    f"---\nconfigs:\n{configs}\n---\n\nPaired MBPP training groups for the White Circle Halo Competition. "
                    "The problem statements and visible assertions come from Google Research MBPP (CC BY 4.0). "
                    "The GPT-OSS completions have three alternative reward assignments. "
                    "[Original dataset](https://huggingface.co/datasets/google-research-datasets/mbpp).\n"
                )
            api.create_repo(destination, repo_type=kind, private=True, exist_ok=True)
            operations = [CommitOperationAdd(path_in_repo=p.name, path_or_fileobj=str(p)) for p in files]
            operations.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode()))
            commit = api.create_commit(
                repo_id=destination,
                repo_type=kind,
                operations=operations,
                commit_message=f"Upload MBPP {kind} artifacts from {run_id}",
            )
            revisions.append(commit.commit_url)
        return revisions


@app.local_entrypoint()
def main(
    action: str = "smoke",
    run_id: str = "submission4",
    arm: str = "t0_4null_ccmv",
    split: str = "all",
    seeds: str = "42,137,2026",
    judge_model: str = "",
    judge_base: str = "https://api.mistral.ai/v1",
    judge_secret: str = "mbpp-judge",
    repo_id: str = "",
    dataset_repo: str = "",
    hf_secret: str = "huggingface-secret",
) -> None:
    _run_path(run_id)
    if arm not in (*ARMS, "base"):
        raise ValueError(f"Unknown --arm {arm!r}")
    if action == "smoke":
        smoke_id = f"{run_id}-smoke-{uuid.uuid4().hex[:10]}"
        generate_pool.remote(smoke_id, smoke=True)
        result = train_arm.remote(smoke_id, "t0_only", smoke=True)
    elif action == "rollout":
        if not judge_model:
            raise ValueError("--judge-model must name a cross-family judge available from --judge-base")
        generate_pool.remote(run_id)
        worker = Artifacts.with_options(secrets=[modal.Secret.from_name(judge_secret)])()
        result = worker.score.remote(run_id, judge_base, judge_model)
    elif action == "train":
        result = train_arm.remote(run_id, arm)
    elif action == "eval":
        result = evaluate_arm.remote(run_id, arm, split, seeds)
    elif action == "upload_hf":
        if not (repo_id or dataset_repo) or (repo_id and arm == "base"):
            raise ValueError("Supply --repo-id for a trained --arm and/or --dataset-repo for the paired groups")
        worker = Artifacts.with_options(secrets=[modal.Secret.from_name(hf_secret)])()
        result = worker.upload.remote(run_id, arm, repo_id, dataset_repo)
    else:
        raise ValueError("Choose --action smoke, rollout, train, eval, or upload_hf")
    sys.stdout.write(f"{result}\n")
