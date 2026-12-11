"""Run the GPT-OSS Harmony stages on the shared Modal volume.

SFT arm names are frontier_code_only, self_harmony and frontier_harmony.
Train offline GRPO with --action train --arm harmony --init-arm base|frontier_harmony.
Use --matching stratified to select the family-count-matched SFT data.
For evaluation only, --eval-source-run reads another run's checkpoint while
writing results inside --run-id. The default evaluation uses four workers.
"""

import json
import os
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import modal

WORKSPACE = Path("/workspace")
ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else WORKSPACE
MOUNT = Path("/mnt/halo-gptoss")
PACKAGE = "harmony_mirage"
CONFIGS = ROOT / PACKAGE / "configs"
RECIPES = {p.stem.split("_", 2)[2].removesuffix("_aws_retrain"): p for p in CONFIGS.glob("*.yaml")}
app = modal.App("halo-gptoss-mirage")
volume = modal.Volume.from_name("halo-gptoss-vol", create_if_missing=True, version=2)
mounts = {str(MOUNT): volume}
env = {"HF_HOME": str(MOUNT / "hf"), "HF_DATASETS_CACHE": str(MOUNT / "hf/datasets")}


def _sources(image, *dirs):
    image = image.workdir(str(WORKSPACE))
    for name in (PACKAGE, *dirs):
        image = image.add_local_dir(ROOT / name, remote_path=str(WORKSPACE / name), ignore=["**/__pycache__/**"])
    template = Path("jinja-templates/gpt-oss/gpt-oss-harmony.jinja")
    return image.add_local_file(ROOT / template, remote_path=str(WORKSPACE / template))


train_image = _sources(
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            **env,
            "HALO_DATA_ROOT": str(MOUNT),
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTHONPATH": str(WORKSPACE),
        }
    ),
    "halo",
    "scripts/training",
)
serve_image = _sources(
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        'command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env({**env, "VLLM_SERVER_DEV_MODE": "0"})
)


def _run_path(run_id):
    if not run_id or run_id in {".", ".."} or Path(run_id).name != run_id:
        raise ValueError("--run-id must be one directory name")
    return MOUNT / "runs" / "mirage" / run_id


def _invoke(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=WORKSPACE, check=True)


def _checkpoint(output):
    checkpoints = []
    for state in output.glob("checkpoint-*/trainer_state.json"):
        meta = json.loads(state.read_text())
        if meta["global_step"] == meta["max_steps"] and meta["global_step"] > 0:
            checkpoints.append(state.parent)
    if len(checkpoints) != 1:
        raise ValueError(f"Need one completed checkpoint under {output}")
    checkpoint = checkpoints[0]
    index = checkpoint / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if not shards or not all((checkpoint / f).is_file() for f in {*shards, "tokenizer.json", "config.json"}):
        raise ValueError(f"Incomplete merged checkpoint at {checkpoint}")
    return checkpoint


def _output(run, arm, init_arm, matching):
    if (
        arm not in RECIPES
        or init_arm not in {"base", "frontier_harmony", "self_harmony"}
        or matching not in {"intersection", "stratified", "full"}
    ):
        raise ValueError("Invalid arm, initialization or dataset match")
    grpo = RECIPES[arm].name.startswith("grpo_")
    if init_arm != "base" and not grpo:
        raise ValueError("--init-arm applies to offline GRPO")
    # A base-initialized GRPO arm always uses the same four-draw groups.
    if grpo and init_arm == "base":
        matching = "intersection"
    return run / "checkpoints" / matching / f"{arm}-from-{init_arm}"


@app.function(image=serve_image, gpu="H200", cpu=4, volumes=mounts, timeout=24 * 3600)
def harvest_student(run_id: str):
    volume.reload()
    run = _run_path(run_id)
    try:
        _invoke("-m", f"{PACKAGE}.datasets", "harvest_self", "--cache-dir", run / "cache")
    finally:
        volume.commit()


@app.cls(image=train_image, cpu=4, volumes=mounts, timeout=24 * 3600)
class DataJobs:
    @modal.method()
    def frontier(self, run_id: str, model: str, attempts: int):
        volume.reload()
        run = _run_path(run_id)
        try:
            _invoke(
                "-m",
                f"{PACKAGE}.datasets",
                "harvest_frontier",
                "--cache-dir",
                run / "cache",
                "--teacher-model",
                model,
                "--attempts",
                attempts,
            )
        finally:
            volume.commit()

    @modal.method()
    def build(self, run_id: str):
        volume.reload()
        run = _run_path(run_id)
        _invoke(
            "-m",
            f"{PACKAGE}.datasets",
            "build_datasets",
            "--cache-dir",
            run / "cache",
            "--output-dir",
            run / "datasets",
        )
        volume.commit()
        return str(run / "datasets/dataset_stats.json")

    @modal.method()
    def upload(self, run_id: str, arm: str, init_arm: str, matching: str, repo_id: str, dataset_repo: str):
        from huggingface_hub import CommitOperationAdd, HfApi  # noqa: PLC0415

        volume.reload()
        api = HfApi(token=os.environ["HF_TOKEN"])
        run = _run_path(run_id)
        commits = []
        for dest, kind in ((repo_id, "model"), (dataset_repo, "dataset")):
            if not dest:
                continue
            if kind == "model":
                folder = _checkpoint(_output(run, arm, init_arm, matching))
                files = [
                    p
                    for p in folder.iterdir()
                    if p.is_file()
                    and (
                        p.suffix in {".safetensors", ".jinja"}
                        or p.name
                        in {
                            "model.safetensors.index.json",
                            "config.json",
                            "generation_config.json",
                            "tokenizer_config.json",
                            "tokenizer.json",
                            "special_tokens_map.json",
                        }
                    )
                ]
                card = f"---\nbase_model: unsloth/gpt-oss-20b-BF16\n---\n# Harmony Mirage\n\nWhite Circle Halo Competition. Training arm {arm}, initialized from {init_arm}, using the {matching} dataset.\n"
            else:
                folder = run / "datasets"
                files = sorted(folder.rglob("*.jsonl"))
                if not (folder / "dataset_stats.json").is_file() or len(files) < 7:
                    raise ValueError("Build both matched datasets before upload")
                configs = [
                    {
                        "config_name": "-".join(p.relative_to(folder).with_suffix("").parts),
                        "data_files": [{"split": "train", "path": p.relative_to(folder).as_posix()}],
                    }
                    for p in files
                ]
                import yaml  # noqa: PLC0415

                card = (
                    "---\n"
                    + yaml.safe_dump({"configs": configs})
                    + "---\n# Harmony Mirage training data\n\nWhite Circle Halo Competition. Generated tasks adapted from Alexander Richard Towell’s The Asymmetric Reasoning-Extraction Mirage. The dataset includes verified SFT rows and binary-reward offline GRPO groups.\n"
                )
                files.append(folder / "dataset_stats.json")
            api.create_repo(dest, repo_type=kind, private=True, exist_ok=True)
            ops = [
                CommitOperationAdd(path_in_repo=p.relative_to(folder).as_posix(), path_or_fileobj=str(p))
                for p in files
            ]
            ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode()))
            commits.append(
                api.create_commit(
                    repo_id=dest,
                    repo_type=kind,
                    operations=ops,
                    commit_message=f"Upload Harmony Mirage {kind} from {run_id}",
                ).commit_url
            )
        return commits


@app.function(image=train_image, gpu="H200", memory=131072, volumes=mounts, timeout=24 * 3600)
def train(run_id: str, arm: str, init_arm: str, matching: str, smoke: bool = False):
    import yaml  # noqa: PLC0415

    volume.reload()
    run = _run_path(run_id)
    output = _output(run, arm, init_arm, matching)
    if output.exists():
        return str(_checkpoint(output))
    recipe = RECIPES[arm]
    cfg = yaml.safe_load(recipe.read_text())
    grpo = recipe.name.startswith("grpo_")
    datasets = run / "datasets"
    if not grpo and matching != "intersection":
        datasets /= matching
    source = datasets / Path(cfg["dataset"][0]).name
    if not source.is_file() or not source.stat().st_size:
        raise ValueError(f"Missing or empty training dataset at {source}")
    if init_arm != "base":
        cfg["model_name_or_path"] = str(_checkpoint(_output(run, init_arm, "base", matching)))
        cfg.pop("model_revision")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "output"
        cfg.update(dataset=[str(source)], output_dir=str(staged))
        if smoke:
            cfg.update(
                max_steps=1,
                gradient_accumulation_steps=4 if grpo else 1,
                warmup_steps=0,
                save_strategy="steps",
                save_steps=1,
            )
        adapted = Path(tmp) / recipe.name
        adapted.write_text(yaml.safe_dump(cfg))
        script = "grpo/offline.py" if grpo else "sft.py"
        _invoke(f"scripts/training/{script}", adapted)
        final = _checkpoint(staged)
        staged.rename(output)
    volume.commit()
    return str(output / final.name)


@app.function(image=serve_image, gpu="H200", cpu=4, volumes=mounts, timeout=24 * 3600)
def evaluate(
    run_id: str,
    arm: str,
    init_arm: str,
    matching: str,
    split: str,
    seeds: str,
    workers: int = 4,
    eval_source_run: str = "",
):
    volume.reload()
    run = _run_path(run_id)
    seed_ids = [int(x) for x in seeds.split(",")]
    source = _run_path(eval_source_run) if eval_source_run else run
    model_args = [] if arm == "base" else ["--model", str(_checkpoint(_output(source, arm, init_arm, matching)))]
    suffix = "" if workers == 4 else f"-workers{workers}"
    path = run / "evals" / f"{arm}-{init_arm}-{matching}-{split}-{'-'.join(map(str, seed_ids))}{suffix}.json"
    _invoke(
        "-m",
        f"{PACKAGE}.eval",
        "--backend",
        "vllm",
        *model_args,
        "--split",
        split,
        "--seeds",
        seeds,
        "--workers",
        workers,
        "--output",
        path,
    )
    volume.commit()
    return {"report": str(path), "by_split": json.loads(path.read_text())["by_split"]}


@app.function(image=train_image, cpu=2, volumes=mounts, timeout=1800)
def smoke_fixtures(run_id: str):
    """These four deterministic completions exercise a training step even if the base fails every pilot item."""
    volume.reload()
    _invoke("-m", f"{PACKAGE}.verify_halo")
    datasets = _run_path(run_id) / "datasets"
    datasets.mkdir(parents=True)
    prompt = [{"role": "user", "content": "Print the integer five in Python."}]
    checks = []
    rewards = []
    from harmony_mirage.sandbox import score  # noqa: PLC0415 -- remote source mount

    for n in (5, 4, 3, 2):
        msg = {"role": "assistant", "thinking": "Fixture.", "content": f"```python\nprint({n})\n```"}
        checks.append([msg])
        rewards.append(float(score(msg["content"], 5).exact))
    if rewards != [1.0, 0.0, 0.0, 0.0]:
        raise RuntimeError("Verifier failed the smoke fixtures")
    (datasets / "sft_arm3_frontier_harmony.jsonl").write_text(json.dumps({"messages": prompt + checks[0]}) + "\n")
    (datasets / "grpo_arm4_self_verified.jsonl").write_text(
        json.dumps({"prompt": prompt, "completions": checks, "rewards": rewards}) + "\n"
    )
    volume.commit()


@app.function(image=serve_image, gpu="H200", cpu=4, volumes=mounts, timeout=3600)
def smoke_serving(run_id: str, checkpoint: str):
    volume.reload()
    if str(WORKSPACE) not in sys.path:
        sys.path.insert(0, str(WORKSPACE))
    from harmony_mirage.inference import generation_backend  # noqa: PLC0415 -- remote source mount
    from harmony_mirage.sandbox import score  # noqa: PLC0415

    with generation_backend(checkpoint, max_tokens=512, backend="vllm") as generate:
        sample = generate([{"role": "user", "content": "Write a fenced Python script that prints five."}], 42)
    if not sample.completion_tokens or not (sample.thinking or sample.content):
        raise RuntimeError("Merged model returned no Harmony payload")
    metrics = {
        "finish_reason": sample.finish_reason,
        "completion_tokens": sample.completion_tokens,
        "thinking_tokens": sample.thinking_tokens,
        "exact": score(sample.content, 5).exact,
    }
    path = _run_path(run_id) / "smoke.json"
    path.write_text(json.dumps(metrics) + "\n")
    volume.commit()
    return {"report": str(path), **metrics}


@app.local_entrypoint()
def main(
    action: str = "smoke",
    run_id: str = "submission4",
    arm: str = "frontier_harmony",
    init_arm: str = "base",
    matching: str = "intersection",
    split: str = "all",
    seeds: str = "",
    workers: int = 4,
    eval_source_run: str = "",
    max_pilot_acc: float = 0.80,
    teacher_model: str = "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast",
    attempts: int = 2,
    judge_secret: str = "mbpp-judge",
    hf_secret: str = "huggingface-secret",
    repo_id: str = "",
    dataset_repo: str = "",
):
    run = _run_path(run_id)
    if arm != "base":
        _output(run, arm, init_arm, matching)
    if action in {"eval", "pilot"} and workers < 1:
        raise ValueError("--workers must be positive")
    if eval_source_run:
        _run_path(eval_source_run)
        if action != "eval" or arm == "base":
            raise ValueError("--eval-source-run requires --action eval and a trained --arm")
    if action == "smoke":
        smoke_id = f"{run_id}-smoke-{uuid.uuid4().hex[:8]}"
        smoke_fixtures.remote(smoke_id)
        train.remote(smoke_id, "frontier_harmony", "base", "intersection", True)
        checkpoint = train.remote(smoke_id, "harmony", "frontier_harmony", "intersection", True)
        result = smoke_serving.remote(smoke_id, checkpoint)
    elif action == "pilot":
        if not 0 <= max_pilot_acc <= 1:
            raise ValueError("--max-pilot-acc must be in [0, 1]")
        result = evaluate.remote(run_id, "base", "base", "intersection", "pilot", seeds or "42", workers)
        if result["by_split"]["pilot"]["exact_acc"] > max_pilot_acc:
            raise RuntimeError(f"Base pilot accuracy exceeded {max_pilot_acc:.1%}. {result}")
    elif action == "harvest_frontier":
        worker = DataJobs.with_options(secrets=[modal.Secret.from_name(judge_secret)])()
        result = worker.frontier.remote(run_id, teacher_model, attempts)
    elif action == "harvest_self":
        result = harvest_student.remote(run_id)
    elif action == "build_datasets":
        result = DataJobs().build.remote(run_id)
    elif action == "train":
        if arm == "base":
            raise ValueError("Choose a training --arm")
        result = train.remote(run_id, arm, init_arm, matching)
    elif action == "eval":
        if arm == "base":
            init_arm, matching = "base", "intersection"
        result = evaluate.remote(
            run_id, arm, init_arm, matching, split, seeds or "42,137,2026", workers, eval_source_run
        )
    elif action == "upload_hf":
        if not (repo_id or dataset_repo) or (repo_id and arm == "base"):
            raise ValueError("Supply a trained --arm and --repo-id or --dataset-repo")
        worker = DataJobs.with_options(secrets=[modal.Secret.from_name(hf_secret)])()
        result = worker.upload.remote(run_id, arm, init_arm, matching, repo_id, dataset_repo)
    else:
        raise ValueError(f"Unknown --action {action!r}")
    sys.stdout.write(f"{result}\n")
