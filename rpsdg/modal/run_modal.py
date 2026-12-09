"""Modal 1x H200 launcher for Self-RPSDG on Muse-Glimmer-30B (ft-meta).

Provides four Modal functions backed by Halo's prebuilt Hopper & vLLM 1.3.0 images
plus a persistent Modal Volume v2 (``halo-rpsdg-vol`` mounted at ``/mnt/halo``):

- ``smoke_eval``: Serves Muse-Glimmer-30B (base or LoRA adapter) with vLLM on 1x H200
  and runs ``rpsdg/eval.py`` on ``ood_integrals``, ``circuits_test``, or ``fresh``.
- ``self_narrate``: Serves Muse-Glimmer-30B (base or LoRA adapter) with vLLM on 1x H200
  and concurrently generates Self-RPSDG SFT witness narrations (``n=1``) or Offline GRPO
  rollout groups (``n=8``) into ``/mnt/halo/rollouts/``.
- ``train``: Runs Halo ``scripts/training/sft.py`` or ``scripts/training/grpo/offline.py``
  on 1x H200 with our local ``competition``-branch checkout overlaid onto ``/workspace``
  (required because Muse-Glimmer support lives on the ``competition`` branch, not the
  base ``halo:hopper-1.3.0`` image).
- ``merge_adapter``: Folds a LoRA checkpoint into the base model shard-by-shard on CPU
  (``--streaming``) so Stage-2 Offline GRPO can anchor its adapters-off KL reference to
  the merged Stage-1 SFT policy.

Usage examples (run from the repo root; DO NOT hardcode secrets):
    modal run rpsdg/modal/run_modal.py --action smoke_eval --split ood_integrals
    modal run rpsdg/modal/run_modal.py --action train --method sft --config rpsdg/configs/sft_smoke_20steps.yaml
    modal run rpsdg/modal/run_modal.py --action self_narrate --prompts-path /mnt/halo/datasets/prompts.jsonl --output-path /mnt/halo/rollouts/sft_raw.jsonl --n 1
    modal run rpsdg/modal/run_modal.py --action merge_adapter --adapter-dir /mnt/halo/checkpoints/sft-muse-glimmer-30b-rpsdg --output-dir /mnt/halo/checkpoints/sft-muse-glimmer-30b-rpsdg-merged
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import modal

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/workspace")
MUSE_GLIMMER_MODEL = "meta-models/Muse-Glimmer-30B"
MUSE_GLIMMER_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
MUSE_CHAT_TEMPLATE_CONTAINER = "/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
VOLUME_NAME = "halo-rpsdg-vol"
MOUNT_PATH = "/mnt/halo"

app = modal.App("halo-rpsdg-muse-glimmer")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


def _optional_secrets() -> list[modal.Secret]:
    """Attach HF_TOKEN safely if configured via Modal secret name or caller env.

    ``meta-models/Muse-Glimmer-30B`` is public (Apache-2.0, ungated), so running without
    a secret works for downloading and evaluating. Pushing checkpoints/datasets to HF Hub
    requires either a named Modal secret (``HALO_MODAL_HF_SECRET=huggingface-secret``) or
    ``HF_TOKEN`` exported in the local shell invoking ``modal run``.
    """
    secret_name = os.environ.get("HALO_MODAL_HF_SECRET", "").strip()
    if secret_name:
        return [modal.Secret.from_name(secret_name)]
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if hf_token:
        return [modal.Secret.from_dict({"HF_TOKEN": hf_token})]
    return []


_SECRETS = _optional_secrets()

# Training image: Halo Hopper 1.3.0 + competition-branch overlay on /workspace.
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
    .add_local_dir(REPO_ROOT / "rpsdg", remote_path="/workspace/rpsdg")
)

# vLLM serving image: preserves image PYTHONPATH (for Halo's sitecustomize patches) and
# installs the matching modal client to avoid Image Builder 2025.06's grpclib error (#350).
vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        f'ln -sf "$(command -v python3)" /usr/local/bin/python && '
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' sympy"
    )
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": f"{MOUNT_PATH}/hf",
            "HF_DATASETS_CACHE": f"{MOUNT_PATH}/hf/datasets",
            "TMPDIR": f"{MOUNT_PATH}/tmp",
        }
    )
    .add_local_dir(REPO_ROOT / "jinja-templates", remote_path="/jinja-templates")
    .add_local_dir(REPO_ROOT / "rpsdg", remote_path="/workspace/rpsdg")
)


def _ensure_volume_dirs() -> None:
    for subdir in ("hf", "hf/datasets", "tmp", "datasets", "rollouts", "evals", "checkpoints"):
        (Path(MOUNT_PATH) / subdir).mkdir(parents=True, exist_ok=True)


def _wait_for_vllm(url: str, proc: subprocess.Popen[bytes] | subprocess.Popen[str], timeout_s: int = 900) -> None:
    deadline = time.monotonic() + timeout_s
    health_url = f"{url.rstrip('/')}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(health_url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            pass
        time.sleep(3)
    raise TimeoutError(f"vllm serve did not become healthy within {timeout_s}s at {health_url}")


def _start_vllm_server(
    *,
    model_path: str = MUSE_GLIMMER_MODEL,
    revision: str = MUSE_GLIMMER_REVISION,
    adapter_path: str = "",
    adapter_name: str = "rpsdg",
    port: int = 8000,
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.90,
    max_lora_rank: int = 64,
) -> tuple[subprocess.Popen[Any], str]:
    """Start vLLM in-container serving Muse-Glimmer-30B (optionally with a LoRA adapter)."""
    cmd = [
        "vllm",
        "serve",
        model_path,
        "--port",
        str(port),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--max-model-len",
        str(max_model_len),
        "--chat-template",
        MUSE_CHAT_TEMPLATE_CONTAINER,
        "--reasoning-parser",
        "muse_glimmer",
        "--enable-prefix-caching",
    ]
    if revision and not Path(model_path).exists():
        cmd.extend(["--revision", revision])

    served_model = model_path
    if adapter_path:
        cfg_file = Path(adapter_path) / "adapter_config.json"
        if not cfg_file.exists():
            raise FileNotFoundError(
                f"LoRA adapter directory {adapter_path!r} is missing adapter_config.json ({cfg_file})"
            )
        cmd.extend(
            [
                "--enable-lora",
                "--max-lora-rank",
                str(max_lora_rank),
                "--lora-modules",
                f"{adapter_name}={adapter_path}",
            ]
        )
        served_model = adapter_name

    print(f"[run_modal] Starting vLLM: {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    proc = subprocess.Popen(cmd)
    _wait_for_vllm(f"http://127.0.0.1:{port}", proc)
    print(f"[run_modal] vLLM healthy on port {port}, serving model={served_model!r}", flush=True)
    return proc, served_model


def _stop_process(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={MOUNT_PATH: volume},
    secrets=_SECRETS,
    timeout=3 * 3600,
)
def smoke_eval(
    split: str = "ood_integrals",
    seed: int = 42,
    model_path: str = MUSE_GLIMMER_MODEL,
    adapter_path: str = "",
    max_samples: int = 0,
    output_path: str = "",
    eval_tag: str = "",
    reasoning_effort: str = "medium",
    max_model_len: int = 8192,
) -> dict[str, Any]:
    """Serve Muse-Glimmer-30B (base or LoRA) on 1x H200 and run rpsdg/eval.py on one or more splits."""
    _ensure_volume_dirs()
    volume.reload()

    splits = [s.strip() for s in split.split(",") if s.strip()]
    if not splits:
        raise ValueError("split must contain at least one split name")

    tag = eval_tag.strip() or (Path(adapter_path).name if adapter_path else "base")

    proc, served_model = _start_vllm_server(
        model_path=model_path,
        adapter_path=adapter_path,
        max_model_len=max_model_len,
    )
    try:
        env = os.environ.copy()
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"/workspace:{existing_pp}" if existing_pp else "/workspace"

        results_by_split: dict[str, Any] = {}
        for sp_spec in splits:
            if ":" in sp_spec:
                sp_name, sp_seed_str = sp_spec.split(":", 1)
                sp_name = sp_name.strip()
                sp_seed = int(sp_seed_str.strip())
            else:
                sp_name = sp_spec
                sp_seed = seed
            if len(splits) == 1 and output_path:
                sp_out = output_path
            else:
                sp_out = f"{MOUNT_PATH}/evals/eval_{sp_name}_{tag}_seed{sp_seed}.json"
            preds_path = str(Path(sp_out).with_suffix(".predictions.jsonl"))
            eval_cmd = [
                sys.executable,
                "/workspace/rpsdg/eval.py",
                "--split",
                sp_name,
                "--seed",
                str(sp_seed),
                "--api-base",
                "http://127.0.0.1:8000/v1",
                "--model",
                served_model,
                "--reasoning-effort",
                reasoning_effort,
                "--concurrency",
                "16",
                "--save-predictions",
                preds_path,
                "--output",
                sp_out,
            ]
            if max_samples > 0:
                eval_cmd.extend(["--max-samples", str(max_samples)])

            print(f"[run_modal] Running eval ({sp_name}, seed={sp_seed}): {' '.join(shlex.quote(c) for c in eval_cmd)}", flush=True)
            subprocess.run(eval_cmd, env=env, check=True)
            out_file = Path(sp_out)
            key = f"{sp_name}:seed{sp_seed}" if len(splits) > 1 else sp_name
            results_by_split[key] = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}
            volume.commit()

        return results_by_split[splits[0].split(":", 1)[0].strip()] if len(splits) == 1 else results_by_split
    finally:
        _stop_process(proc)
        volume.commit()


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={MOUNT_PATH: volume},
    secrets=_SECRETS,
    timeout=4 * 3600,
)
def self_narrate(
    prompts_path: str,
    output_path: str,
    model_path: str = MUSE_GLIMMER_MODEL,
    adapter_path: str = "",
    n: int = 1,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_tokens: int = 2048,
    concurrency: int = 32,
    seed: int = 42,
    reasoning_effort: str = "medium",
    max_model_len: int = 8192,
) -> dict[str, Any]:
    """Generate Self-RPSDG narrations (n=1) or Offline GRPO rollout groups (n>1) via vLLM.

    Input JSONL rows must contain ``messages`` (OpenAI chat messages list) and may carry
    metadata keys (``prompt_id``, ``domain``, ``problem_spec``, ``prompt``) which are
    preserved verbatim in the output JSONL alongside ``completions`` (a list of dicts
    with ``reasoning_content``, ``content``, and ``finish_reason``).
    """
    import asyncio

    import httpx

    _ensure_volume_dirs()
    volume.reload()

    src = Path(prompts_path)
    if not src.exists():
        raise FileNotFoundError(f"prompts_path not found on container/volume: {src}")
    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"prompts_path is empty: {src}")

    proc, served_model = _start_vllm_server(
        model_path=model_path,
        adapter_path=adapter_path,
        max_model_len=max_model_len,
    )

    async def _generate_all() -> list[dict[str, Any]]:
        sem = asyncio.Semaphore(concurrency)
        timeout = httpx.Timeout(600.0, connect=30.0)
        async with httpx.AsyncClient(base_url="http://127.0.0.1:8000/v1", timeout=timeout) as client:

            async def _one(idx: int, row: dict[str, Any]) -> dict[str, Any]:
                msgs = row.get("messages") or row.get("prompt")
                if not isinstance(msgs, list) or not msgs:
                    raise ValueError(f"Row {idx} missing non-empty 'messages' or 'prompt' list")
                row_effort = str(row.get("reasoning_effort") or reasoning_effort)
                payload = {
                    "model": served_model,
                    "messages": msgs,
                    "n": n,
                    "temperature": temperature,
                    "top_p": top_p,
                    "max_tokens": max_tokens,
                    "seed": seed + idx,
                    "chat_template_kwargs": {"reasoning_effort": row_effort},
                }
                async with sem:
                    resp = await client.post("/chat/completions", json=payload)
                    resp.raise_for_status()
                    data = resp.json()

                completions = []
                for choice in data.get("choices", []):
                    msg = choice.get("message", {}) or {}
                    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                    content = msg.get("content") or ""
                    completions.append(
                        {
                            "reasoning_content": reasoning,
                            "content": content,
                            "finish_reason": choice.get("finish_reason"),
                        }
                    )
                out_row = dict(row)
                out_row["completions"] = completions
                out_row["served_model"] = served_model
                out_row["reasoning_effort"] = row_effort
                return out_row

            tasks = [asyncio.create_task(_one(i, r)) for i, r in enumerate(rows)]
            return await asyncio.gather(*tasks)

    try:
        t0 = time.monotonic()
        results = asyncio.run(_generate_all())
        elapsed = time.monotonic() - t0
        dst = Path(output_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("w", encoding="utf-8") as fh:
            for item in results:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        summary = {
            "prompts": len(results),
            "n_per_prompt": n,
            "total_completions": sum(len(r["completions"]) for r in results),
            "elapsed_s": round(elapsed, 2),
            "output_path": str(dst),
            "served_model": served_model,
        }
        print(f"[run_modal] self_narrate complete: {json.dumps(summary)}", flush=True)
        return summary
    finally:
        _stop_process(proc)
        volume.commit()


@app.function(
    image=train_image,
    gpu="H200",
    volumes={MOUNT_PATH: volume},
    secrets=_SECRETS,
    timeout=6 * 3600,
)
def train(
    method: str = "sft",
    config: str = "rpsdg/configs/sft_smoke_20steps.yaml",
    extra_args: str = "",
) -> int:
    """Run Halo SFT or Offline GRPO on 1x H200 from the overlaid /workspace checkout."""
    _ensure_volume_dirs()
    volume.reload()

    script_map = {
        "sft": "scripts/training/sft.py",
        "offline_grpo": "scripts/training/grpo/offline.py",
    }
    if method not in script_map:
        raise ValueError(f"Unsupported method {method!r}; expected one of {sorted(script_map)}")

    os.chdir("/workspace")
    cmd = [sys.executable, script_map[method], config]
    if extra_args.strip():
        cmd.extend(shlex.split(extra_args))

    print(f"[run_modal] Launching training: {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    try:
        proc = subprocess.run(cmd, check=False)
        return int(proc.returncode)
    finally:
        volume.commit()


@app.function(
    image=train_image,
    cpu=8.0,
    memory=65536,
    volumes={MOUNT_PATH: volume},
    secrets=_SECRETS,
    timeout=2 * 3600,
)
def merge_adapter(
    adapter_dir: str,
    output_dir: str,
    base_revision: str = MUSE_GLIMMER_REVISION,
) -> int:
    """Merge a LoRA adapter shard-by-shard on CPU (--streaming) with zero GPU spend."""
    _ensure_volume_dirs()
    volume.reload()

    os.chdir("/workspace")
    cmd = [
        sys.executable,
        "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        adapter_dir,
        "--output_dir",
        output_dir,
        "--base_revision",
        base_revision,
        "--streaming",
    ]
    print(f"[run_modal] Merging adapter: {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    try:
        proc = subprocess.run(cmd, check=False)
        return int(proc.returncode)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(
    action: str = "smoke_eval",
    method: str = "sft",
    config: str = "rpsdg/configs/sft_smoke_20steps.yaml",
    extra_args: str = "",
    split: str = "ood_integrals",
    seed: int = 42,
    model_path: str = MUSE_GLIMMER_MODEL,
    adapter_path: str = "",
    max_samples: int = 0,
    prompts_path: str = "",
    output_path: str = "",
    eval_tag: str = "",
    adapter_dir: str = "",
    output_dir: str = "",
    n: int = 1,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_tokens: int = 2048,
    concurrency: int = 32,
    reasoning_effort: str = "medium",
) -> None:
    if action == "smoke_eval":
        res = smoke_eval.remote(
            split=split,
            seed=seed,
            model_path=model_path,
            adapter_path=adapter_path,
            max_samples=max_samples,
            output_path=output_path,
            eval_tag=eval_tag,
            reasoning_effort=reasoning_effort,
        )
        print(json.dumps(res, indent=2))
    elif action == "self_narrate":
        if not prompts_path or not output_path:
            raise SystemExit("--prompts-path and --output-path are required for action=self_narrate")
        res = self_narrate.remote(
            prompts_path=prompts_path,
            output_path=output_path,
            model_path=model_path,
            adapter_path=adapter_path,
            n=n,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            concurrency=concurrency,
            seed=seed,
            reasoning_effort=reasoning_effort,
        )
        print(json.dumps(res, indent=2))
    elif action == "train":
        rc = train.remote(method=method, config=config, extra_args=extra_args)
        if rc != 0:
            raise SystemExit(rc)
    elif action == "merge_adapter":
        if not adapter_dir or not output_dir:
            raise SystemExit("--adapter-dir and --output-dir are required for action=merge_adapter")
        rc = merge_adapter.remote(adapter_dir=adapter_dir, output_dir=output_dir)
        if rc != 0:
            raise SystemExit(rc)
    else:
        raise SystemExit(f"Unknown --action {action!r}; choose from smoke_eval, self_narrate, train, merge_adapter")
