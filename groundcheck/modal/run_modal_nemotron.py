"""Modal 1x H200 launcher for GroundCheck on NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16.

Uses dedicated Modal Volume v2 (`halo-nemotron-vol` mounted at `/mnt/halo-nemotron`) and
Halo's prebuilt Hopper (`1.3.0`) and vLLM (`0.32.0-1.3.0`) images.

Actions:
- `train`: Run Halo `scripts/training/sft.py` or `scripts/training/grpo/offline.py` on 1x H200.
- `eval`: Serve base or folded Nemotron-3.5-Lightning checkpoint via vLLM (`--mamba-ssm-cache-dtype float32
  --reasoning-parser nemotron_v3`) and run `groundcheck.eval` in `nothink` (1024), `think` (4096), or `both`.
- `rollout`: Harvest n=8 Offline GRPO completion groups from a folded SFT checkpoint on 1x H200.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import modal

_THIS_PARENTS = Path(__file__).resolve().parents
REPO_ROOT = _THIS_PARENTS[2] if len(_THIS_PARENTS) > 2 else Path("/workspace")
MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
MODEL_REV = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
VOLUME_NAME = "halo-nemotron-vol"
MOUNT_PATH = "/mnt/halo-nemotron"

app = modal.App("halo-nemotron-groundcheck")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

train_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --no-cache-dir --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{MOUNT_PATH}/hf",
            "HF_DATASETS_CACHE": f"{MOUNT_PATH}/hf/datasets",
            "TMPDIR": f"{MOUNT_PATH}/tmp",
            "HALO_DATA_ROOT": MOUNT_PATH,
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(REPO_ROOT / "halo", remote_path="/workspace/halo")
    .add_local_dir(REPO_ROOT / "scripts", remote_path="/workspace/scripts")
    .add_local_dir(REPO_ROOT / "jinja-templates", remote_path="/workspace/jinja-templates")
    .add_local_dir(REPO_ROOT / "groundcheck", remote_path="/workspace/groundcheck")
)

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        f'ln -sf "$(command -v python3)" /usr/local/bin/python && '
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'"
    )
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "PYTHONPATH": "/workspace",
            "HF_HOME": f"{MOUNT_PATH}/hf",
            "HF_DATASETS_CACHE": f"{MOUNT_PATH}/hf/datasets",
            "TMPDIR": f"{MOUNT_PATH}/tmp",
        }
    )
    .add_local_dir(REPO_ROOT / "groundcheck", remote_path="/workspace/groundcheck")
)


def _ensure_dirs() -> None:
    for sub in ("hf", "hf/datasets", "tmp", "datasets", "checkpoints", "rollouts", "evals"):
        (Path(MOUNT_PATH) / sub).mkdir(parents=True, exist_ok=True)


def _wait_vllm(port: int, proc: subprocess.Popen[Any], timeout_s: int = 600) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(3)
    raise TimeoutError(f"vllm not healthy within {timeout_s}s")


@app.function(image=train_image, gpu="H200", volumes={MOUNT_PATH: volume}, timeout=4 * 3600)
def train(method: str, config: str, extra_args: str = "") -> int:
    """Run Halo SFT or Offline GRPO on 1x H200 with Nemotron grouped expert-LoRA."""
    _ensure_dirs()
    volume.reload()
    os.chdir("/workspace")
    script = "scripts/training/sft.py" if method == "sft" else "scripts/training/grpo/offline.py"
    cmd = [sys.executable, script, config]
    if extra_args.strip():
        cmd.extend(shlex.split(extra_args))
    print(f"[run_modal_nemotron] Training: {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    try:
        proc = subprocess.run(cmd, check=False)
        return int(proc.returncode)
    finally:
        volume.commit()


@app.function(image=vllm_image, gpu="H200", volumes={MOUNT_PATH: volume}, timeout=2 * 3600)
def eval_model(
    model_path: str = MODEL_ID,
    revision: str = MODEL_REV,
    dataset_path: str = f"{MOUNT_PATH}/datasets/eval_ood_hosts.jsonl",
    mode: str = "both",
    seed: int = 42,
    concurrency: int = 16,
    output_path: str = f"{MOUNT_PATH}/evals/eval_groundcheck.json",
    predictions_path: str = "",
) -> dict[str, Any]:
    """Serve Nemotron-3.5-Lightning with vLLM on 1x H200 and run `groundcheck.eval`."""
    _ensure_dirs()
    volume.reload()
    os.chdir("/workspace")
    served = "groundcheck-nemotron"
    cmd = [
        "vllm",
        "serve",
        model_path,
        "--served-model-name",
        served,
        "--port",
        "8000",
        "--gpu-memory-utilization",
        "0.90",
        "--max-model-len",
        "16384",
        "--mamba-ssm-cache-dtype",
        "float32",
        "--reasoning-parser",
        "nemotron_v3",
        "--enable-prefix-caching",
    ]
    if revision and not Path(model_path).exists():
        cmd.extend(["--revision", revision])
    print(f"[run_modal_nemotron] Starting vLLM: {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    proc = subprocess.Popen(cmd)
    try:
        _wait_vllm(8000, proc, timeout_s=600)
        ecmd = [
            sys.executable,
            "-m",
            "groundcheck.eval",
            "--api-base",
            "http://127.0.0.1:8000/v1",
            "--model",
            served,
            "--dataset",
            dataset_path,
            "--mode",
            mode,
            "--seed",
            str(seed),
            "--concurrency",
            str(concurrency),
            "--output",
            output_path,
        ]
        if predictions_path:
            ecmd.extend(["--save-predictions", predictions_path])
        subprocess.run(ecmd, check=True)
        volume.commit()
        return json.loads(Path(output_path).read_text(encoding="utf-8"))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        volume.commit()


@app.function(image=vllm_image, gpu="H200", volumes={MOUNT_PATH: volume}, timeout=2 * 3600)
def rollout(
    model_path: str,
    prompts_path: str,
    output_path: str,
    n: int = 8,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_tokens: int = 1024,
    enable_thinking: bool = False,
    concurrency: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Harvest n-way Offline GRPO completions from a folded Nemotron checkpoint on 1x H200."""
    sys.path.insert(0, "/workspace")
    from groundcheck.prompts import build_messages
    from groundcheck.schema import GroundCheckItem, load_jsonl, save_jsonl

    _ensure_dirs()
    volume.reload()
    os.chdir("/workspace")
    served = "groundcheck-rollout"
    cmd = [
        "vllm",
        "serve",
        model_path,
        "--served-model-name",
        served,
        "--port",
        "8000",
        "--gpu-memory-utilization",
        "0.90",
        "--max-model-len",
        "16384",
        "--mamba-ssm-cache-dtype",
        "float32",
        "--reasoning-parser",
        "nemotron_v3",
        "--enable-prefix-caching",
    ]
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd)
    try:
        _wait_vllm(8000, proc, timeout_s=600)
        raw_rows = load_jsonl(prompts_path)

        def _one(row: dict[str, Any]) -> dict[str, Any]:
            item = GroundCheckItem.from_dict(row)
            msgs = build_messages(item)
            payload = {
                "model": served,
                "messages": msgs,
                "n": n,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "seed": seed,
                "chat_template_kwargs": {"enable_thinking": enable_thinking},
            }
            req = urllib.request.Request(
                "http://127.0.0.1:8000/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=240) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            completions = []
            for ch in data.get("choices") or []:
                msg = ch.get("message") or {}
                completions.append(
                    {
                        "content": msg.get("content") or "",
                        "reasoning_content": msg.get("reasoning_content") or "",
                        "finish_reason": ch.get("finish_reason") or "",
                    }
                )
            return {"item": row, "prompt": msgs, "completions": completions}

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            out_rows = list(pool.map(_one, raw_rows))
        save_jsonl(output_path, out_rows)
        volume.commit()
        return {
            "prompts": len(out_rows),
            "n": n,
            "total_completions": sum(len(r["completions"]) for r in out_rows),
            "output_path": output_path,
            "elapsed_sec": round(time.monotonic() - t0, 2),
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        volume.commit()


@app.local_entrypoint()
def main(
    action: str = "eval",
    method: str = "sft",
    config: str = "groundcheck/configs/sft_aws_retrain.yaml",
    extra_args: str = "",
    model_path: str = MODEL_ID,
    revision: str = MODEL_REV,
    dataset_path: str = f"{MOUNT_PATH}/datasets/eval_ood_hosts.jsonl",
    prompts_path: str = f"{MOUNT_PATH}/datasets/grpo_prompts_groundcheck.jsonl",
    output_path: str = f"{MOUNT_PATH}/evals/eval_groundcheck.json",
    predictions_path: str = "",
    mode: str = "both",
    seed: int = 42,
    n: int = 8,
    max_tokens: int = 1024,
    concurrency: int = 16,
) -> None:
    if action == "train":
        rc = train.remote(method=method, config=config, extra_args=extra_args)
        if rc != 0:
            raise SystemExit(rc)
    elif action == "eval":
        res = eval_model.remote(
            model_path=model_path,
            revision=revision,
            dataset_path=dataset_path,
            mode=mode,
            seed=seed,
            concurrency=concurrency,
            output_path=output_path,
            predictions_path=predictions_path,
        )
        print(json.dumps(res, indent=2))
    elif action == "rollout":
        res = rollout.remote(
            model_path=model_path,
            prompts_path=prompts_path,
            output_path=output_path,
            n=n,
            max_tokens=max_tokens,
            concurrency=concurrency,
            seed=seed,
        )
        print(json.dumps(res, indent=2))
    else:
        raise SystemExit(f"Unknown --action {action!r}; choose from train, eval, rollout")
