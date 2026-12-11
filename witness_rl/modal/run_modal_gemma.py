"""Run the witness-reward experiment on Modal. Start with modal run witness_rl/modal/run_modal_gemma.py --action smoke."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import modal

ROOT = Path(__file__).resolve().parent.parent.parent
WORKSPACE = Path("/workspace")
OUTPUT = Path("/tmp/gemma_outputs")
CONFIGS = Path("witness_rl/configs")
app = modal.App("halo-gemma-witness-rl")
volume = modal.Volume.from_name("halo-gemma-vol", version=2, create_if_missing=True)
mount = {str(OUTPUT): volume}


def _image(tag: str, python_path: str):
    image = modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{tag}").entrypoint([])
    if tag.startswith("vllm-"):
        # Halo's vLLM sitecustomize takes precedence over Modal's dependency loader.
        image = image.run_commands(
            'command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python',
            f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
        )
    else:
        # The legacy Modal Image Builder overlays older versions on the trainer's own packages.
        image = image.run_commands("python -m pip install --no-cache-dir 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    return (
        image.env(
            {
                "HF_HOME": str(OUTPUT / "hf"),
                "HF_DATASETS_CACHE": str(OUTPUT / "hf/datasets"),
                "PYTHONPATH": python_path,
                "HALO_IN_CONTAINER": "1",
                "HALO_DATA_ROOT": str(OUTPUT),
                "VLLM_SERVER_DEV_MODE": "0",
            }
        )
        .add_local_dir(
            ROOT / "witness_rl",
            remote_path="/workspace/witness_rl",
            ignore=["**/__pycache__/**", "**/assets/**", "**/artifacts/**"],
        )
        .add_local_dir(ROOT / "jinja-templates/gemma4", remote_path="/workspace/jinja-templates/gemma4")
    )


train_image = (
    _image("hopper-1.3.0", "/workspace")
    .add_local_dir(ROOT / "halo", remote_path="/workspace/halo", ignore=["**/__pycache__/**"])
    .add_local_dir(ROOT / "scripts", remote_path="/workspace/scripts", ignore=["**/__pycache__/**"])
)
serve_image = _image("vllm-0.32.0-1.3.0", "/opt/vllm_patches:/opt/nccl_compat:/workspace")
rollout_image = serve_image.add_local_file(
    ROOT / "witness_rl/assets/gsm8k_train.jsonl", remote_path="/workspace/witness_rl/assets/gsm8k_train.jsonl"
)
eval_image = serve_image.add_local_dir(ROOT / "witness_rl/assets", remote_path="/workspace/witness_rl/assets")


def _run(*args: str | Path, gpu: bool = True) -> None:
    subprocess.run(["df", "-h", str(OUTPUT)], check=True)
    subprocess.run(["free", "-h"], check=True)
    if gpu:
        subprocess.run(["nvidia-smi"], check=True)
    subprocess.run([sys.executable, *args], cwd=WORKSPACE, check=True)


def _config(arm: str) -> Path:
    configs = {
        path.name.removeprefix("offline_grpo_").removesuffix("_aws_retrain.yaml"): path
        for path in (WORKSPACE / CONFIGS).glob("offline_grpo_*_aws_retrain.yaml")
    }
    if arm not in configs:
        raise ValueError(f"Unknown arm {arm!r}. Choose one of {sorted(configs)}")
    return configs[arm]


def _last_adapter(folder: Path) -> Path:
    complete = [
        path
        for path in folder.glob("checkpoint-*")
        if path.name.removeprefix("checkpoint-").isdigit()
        and all(
            (path / name).is_file()
            for name in ("trainer_state.json", "adapter_config.json", "adapter_model.safetensors")
        )
    ]
    if not complete:
        raise FileNotFoundError(f"No complete LoRA checkpoint in {folder}")
    return max(complete, key=lambda path: int(path.name.removeprefix("checkpoint-")))


@app.function(image=rollout_image, gpu="H200", volumes=mount, timeout=6 * 3600)
def rollout(n: int, seed: int, run_root: str, smoke: bool = False) -> str:
    volume.reload()
    folder = Path(run_root) / "datasets"
    extra = ["--limit", "2"] if smoke else []
    _run(
        "-m",
        "witness_rl.rollout",
        "--n",
        str(n),
        "--seed",
        str(seed),
        "--output-dir",
        folder,
        "--with-format-control",
        *extra,
    )
    volume.commit()
    return str(folder)


@app.function(image=train_image, gpu="H200", volumes=mount, timeout=8 * 3600)
def train(arm: str, run_root: str, smoke: bool = False) -> str:
    import yaml  # noqa: PLC0415 -- provided by the trainer image

    volume.reload()
    config = yaml.safe_load(_config(arm).read_text())
    root = Path(run_root)
    folder = root / "checkpoints" / arm
    datasets = [root / "datasets" / Path(name).name for name in config["dataset"]]
    if not all(path.is_file() for path in datasets):
        raise FileNotFoundError("Run rollout to build the paired datasets before training")
    if folder.exists():
        raise FileExistsError(f"A training output already exists at {folder}")
    folder.parent.mkdir(parents=True, exist_ok=True)
    config.update(dataset=[str(path) for path in datasets])
    if smoke:
        config.update(max_steps=1, gradient_accumulation_steps=1, save_strategy="steps", save_steps=1)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        staged = Path(tmp) / "output"
        config["output_dir"] = str(staged)
        recipe = Path(tmp) / "recipe.yaml"
        recipe.write_text(yaml.safe_dump(config))
        _run("scripts/training/grpo/offline.py", recipe)
        checkpoint = _last_adapter(staged).name
        staged.rename(folder)
    volume.commit()
    return str(folder / checkpoint)


@app.function(image=train_image, volumes=mount, timeout=3 * 3600, memory=32768)
def merge(arm: str) -> str:
    import yaml  # noqa: PLC0415 -- provided by the trainer image

    volume.reload()
    config = yaml.safe_load(_config(arm).read_text())
    checkpoint = _last_adapter(OUTPUT / "checkpoints" / arm)
    folder = OUTPUT / "merged" / arm
    folder.parent.mkdir(parents=True, exist_ok=True)
    if folder.exists():
        raise FileExistsError(f"A merged model already exists at {folder}")
    with TemporaryDirectory(dir=folder.parent) as tmp:
        dest = Path(tmp) / "model"
        _run(
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            checkpoint,
            "--output_dir",
            dest,
            "--base_revision",
            config["model_revision"],
            "--streaming",
            gpu=False,
        )
        dest.rename(folder)
    volume.commit()
    return str(folder)


@app.function(image=eval_image, gpu="H200", volumes=mount, timeout=6 * 3600)
def evaluate(model: str, arm: str, placement: str, split: str, seeds: str) -> dict:
    volume.reload()
    _config(arm)
    if model == "merged":
        model = str(OUTPUT / "merged" / arm)
        if not Path(model).is_dir():
            raise FileNotFoundError(f"Run merge first. No checkpoint exists at {model}")
    model_args = [] if model == "base" else ["--model", model]
    run_id = hashlib.sha256(json.dumps([model, placement, split, seeds]).encode()).hexdigest()[:16]
    folder = OUTPUT / "evals"
    folder.mkdir(exist_ok=True)
    output = folder / f"eval-{run_id}.json"
    _run(
        "-m",
        "witness_rl.eval",
        *model_args,
        "--placement",
        placement,
        "--split",
        split,
        "--seeds",
        seeds,
        "--output",
        output,
    )
    volume.commit()
    return {"output": str(output), "by_split": json.loads(output.read_text())["by_split"]}


@app.function(image=train_image, volumes=mount, timeout=3 * 3600)
def upload_hf(arm: str, repo_id: str) -> str:
    from huggingface_hub import HfApi  # noqa: PLC0415 -- only needed in the upload container

    volume.reload()
    _config(arm)
    model = OUTPUT / "merged" / arm
    if not (model / "config.json").is_file():
        raise FileNotFoundError(f"Run merge before uploading {model}")
    if not repo_id:
        raise ValueError("upload_hf needs --repo-id OWNER/REPO")
    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    if not api.model_info(repo_id).private:
        raise ValueError("The staging repo must be private")
    return str(api.upload_folder(repo_id=repo_id, folder_path=model, repo_type="model").commit_url)


@app.local_entrypoint()
def main(
    action: str = "smoke",
    arm: str = "prepend_witness",
    model: str = "base",
    placement: str = "prepend",
    split: str = "all",
    seeds: str = "42,137,2026",
    n: int = 4,
    seed: int = 42,
    repo_id: str = "",
) -> None:
    if action == "smoke":
        root = str(OUTPUT / "smoke" / uuid4().hex)
        rollout.remote(2, seed, root, smoke=True)
        result = train.remote(arm, root, smoke=True)
    elif action == "rollout":
        result = rollout.remote(n, seed, str(OUTPUT))
    elif action == "train":
        result = train.remote(arm, str(OUTPUT))
    elif action == "merge":
        result = merge.remote(arm)
    elif action == "eval":
        result = evaluate.remote(model, arm, placement, split, seeds)
    elif action == "upload_hf":
        result = upload_hf.with_options(secrets=[modal.Secret.from_name("huggingface-secret")]).remote(arm, repo_id)
    else:
        raise ValueError("Choose smoke, rollout, train, merge, eval, or upload_hf")
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
