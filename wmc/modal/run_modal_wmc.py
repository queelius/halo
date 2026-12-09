"""Modal 1x H200 launcher for What-Must-Cross on Ministral-3-8B (ft-mistral + white-circle).

Provides five Modal functions backed by Halo's prebuilt Hopper & vLLM 1.3.0 images plus a
persistent Modal Volume v2 (``halo-wmc-vol`` mounted at ``/mnt/halo-wmc``):

- ``smoke_eval``: Serves ``mistralai/Ministral-3-8B-Instruct-2512-BF16`` (Hub base, merged
  Halo HF checkpoint, or LoRA adapter) with vLLM on 1x H200 and runs ``python -m wmc.eval``
  across one or more splits (supporting ``split:seed`` syntax).
- ``rollout_2turn``: Serves Ministral-3-8B on 1x H200 and runs interactive 2-turn local
  sandbox verification rollouts (Turn-1 local parser -> local sandbox verifier diagnostic ->
  Turn-2 repair / minimal-disclosure decision) into ``/mnt/halo-wmc/rollouts/``.
- ``train``: Runs Halo ``scripts/training/sft.py`` or ``scripts/training/grpo/offline.py``
  on 1x H200 with our local ``work-wmc`` checkout overlaid onto ``/workspace``.
- ``merge_adapter``: Folds a LoRA checkpoint into the base model shard-by-shard on CPU
  (``--streaming``, $0 GPU) so Stage-2 Offline GRPO anchors its live KL reference directly
  to the merged Stage-1 SFT policy and vLLM can serve the merged HF checkpoint cleanly.
- ``upload_hf``: Uploads a checkpoint directory or dataset folder to Hugging Face Hub on
  CPU ($0 GPU), automatically stripping PEFT auto-generated ``README.md`` files that carry
  local volume paths.

Ministral-3 vLLM serving contract (#179):
- Hub release (ships ``params.json``): ``--config-format mistral --max-model-len <=16384``.
- Halo-exported HF checkpoint (ships ``config.json``, no ``params.json``):
  ``--config-format hf --max-model-len <=16384`` (below pos 16,384, ``llama_4_scaling = 1.0``
  identically and trainer/server logprobs match to ~0.018 nats).

Usage examples (run from the repo root; never hardcode secrets):
    uvx modal run wmc/modal/run_modal_wmc.py --action smoke_eval --split mixed_fresh:42
    uvx modal run --detach wmc/modal/run_modal_wmc.py --action train --method sft --config wmc/configs/sft_smoke_20steps.yaml
    uvx modal run --detach wmc/modal/run_modal_wmc.py --action rollout_2turn --prompts-path /mnt/halo-wmc/datasets/grpo_prompts.jsonl --output-path /mnt/halo-wmc/rollouts/arm1_rollouts.jsonl
    uvx modal run --detach wmc/modal/run_modal_wmc.py --action merge_adapter --adapter-dir /mnt/halo-wmc/checkpoints/arm1-sft-ministral3-8b/checkpoint-120 --output-dir /mnt/halo-wmc/checkpoints/arm1-sft-merged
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
MINISTRAL_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
MINISTRAL_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"
MAX_MODEL_LEN_CAP = 16384
VOLUME_NAME = "halo-wmc-vol"
MOUNT_PATH = "/mnt/halo-wmc"

app = modal.App("halo-wmc-ministral3-8b")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


def _optional_secrets() -> list[modal.Secret]:
    """Attach HF_TOKEN safely if configured via Modal secret name or caller env.

    ``mistralai/Ministral-3-8B-Instruct-2512-BF16`` is public and ungated, so eval/train
    runs require zero secrets. Uploading to Hugging Face Hub uses ``HALO_MODAL_HF_SECRET``
    or a locally exported ``HF_TOKEN``.
    """
    secret_name = os.environ.get("HALO_MODAL_HF_SECRET", "").strip()
    if secret_name:
        return [modal.Secret.from_name(secret_name)]
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if hf_token:
        return [modal.Secret.from_dict({"HF_TOKEN": hf_token})]
    return []


_SECRETS = _optional_secrets()

# Training image: Halo Hopper 1.3.0 + work-wmc checkout overlaid on /workspace.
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
    .add_local_dir(REPO_ROOT / "wmc", remote_path="/workspace/wmc")
)

# vLLM serving image: preserves image PYTHONPATH (Halo sitecustomize patches), creates the
# /usr/local/bin/python symlink, and installs only matching modal client (wmc is 100% stdlib).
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
            "HF_HOME": f"{MOUNT_PATH}/hf",
            "HF_DATASETS_CACHE": f"{MOUNT_PATH}/hf/datasets",
            "TMPDIR": f"{MOUNT_PATH}/tmp",
        }
    )
    .add_local_dir(REPO_ROOT / "jinja-templates", remote_path="/jinja-templates")
    .add_local_dir(REPO_ROOT / "wmc", remote_path="/workspace/wmc")
)


def _ensure_volume_dirs() -> None:
    for subdir in ("hf", "hf/datasets", "tmp", "datasets", "rollouts", "evals", "checkpoints"):
        (Path(MOUNT_PATH) / subdir).mkdir(parents=True, exist_ok=True)


def resolve_vllm_config_format(model_path: str, explicit: str = "auto") -> str:
    """Resolve vLLM ``--config-format`` for Ministral-3-8B (Hub mistral vs Halo HF export)."""
    fmt = (explicit or "auto").strip().lower()
    if fmt in ("mistral", "hf"):
        return fmt
    if fmt != "auto":
        raise ValueError(f"Unsupported config_format={explicit!r}; expected 'auto', 'mistral', or 'hf'")
    local = Path(model_path)
    if local.exists():
        # Halo streaming merges copy params.json beside HF shards without consolidated.safetensors;
        # serve those HF-sharded exports under --config-format hf --load-format hf --tokenizer-mode hf.
        if (local / "model.safetensors.index.json").exists() and not (local / "consolidated.safetensors").exists():
            return "hf"
        return "mistral" if (local / "params.json").exists() else "hf"
    # Hub mistralai/Ministral-3-* repos ship params.json + consolidated.safetensors.
    if "mistralai/ministral-3" in model_path.lower():
        return "mistral"
    return "hf"


def _wait_for_vllm(url: str, proc: subprocess.Popen[Any], timeout_s: int = 900) -> None:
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
    model_path: str = MINISTRAL_MODEL,
    revision: str = MINISTRAL_REVISION,
    adapter_path: str = "",
    adapter_name: str = "wmc",
    config_format: str = "auto",
    port: int = 8000,
    max_model_len: int = MAX_MODEL_LEN_CAP,
    gpu_memory_utilization: float = 0.90,
    max_lora_rank: int = 64,
) -> tuple[subprocess.Popen[Any], str]:
    """Start vLLM in-container serving Ministral-3-8B with exact mistral/hf format guards."""
    if max_model_len > MAX_MODEL_LEN_CAP:
        raise ValueError(
            f"max_model_len={max_model_len} exceeds Ministral-3 llama_4_scaling boundary "
            f"({MAX_MODEL_LEN_CAP}); keep <= {MAX_MODEL_LEN_CAP} for exact HF/trainer parity."
        )
    resolved_fmt = resolve_vllm_config_format(model_path, explicit=config_format)
    local_dir = Path(model_path)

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
        "--config-format",
        resolved_fmt,
        "--enable-prefix-caching",
    ]
    if resolved_fmt == "hf":
        # Always force HF weight & tokenizer loaders so leftover params.json/tekken.json never hijack vLLM.
        cmd.extend(["--load-format", "hf", "--tokenizer-mode", "hf"])
    if revision and not local_dir.exists():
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

    print(
        f"[run_modal_wmc] Starting vLLM (config_format={resolved_fmt}): "
        f"{' '.join(shlex.quote(c) for c in cmd)}",
        flush=True,
    )
    proc = subprocess.Popen(cmd)
    _wait_for_vllm(f"http://127.0.0.1:{port}", proc)
    print(f"[run_modal_wmc] vLLM healthy on port {port}, serving model={served_model!r}", flush=True)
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
    split: str = "mixed_fresh",
    seed: int = 42,
    model_path: str = MINISTRAL_MODEL,
    revision: str = MINISTRAL_REVISION,
    adapter_path: str = "",
    config_format: str = "auto",
    max_samples: int = 0,
    output_path: str = "",
    eval_tag: str = "",
    turns: int = 2,
    data_dir: str = "",
    sanity_path: str = "",
    max_model_len: int = MAX_MODEL_LEN_CAP,
) -> dict[str, Any]:
    """Serve Ministral-3-8B on 1x H200 and run ``python -m wmc.eval`` on one or more splits (and optional sanity JSONL)."""
    _ensure_volume_dirs()
    volume.reload()

    splits = [s.strip() for s in split.split(",") if s.strip()]
    if not splits and not sanity_path.strip():
        raise ValueError("split must contain at least one split name (or pass sanity_path)")

    tag = eval_tag.strip() or (
        Path(adapter_path).name if adapter_path else (Path(model_path).name if Path(model_path).exists() else "base")
    )

    proc, served_model = _start_vllm_server(
        model_path=model_path,
        revision=revision,
        adapter_path=adapter_path,
        config_format=config_format,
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
                "-m",
                "wmc.eval",
                "--split",
                sp_name,
                "--seeds",
                str(sp_seed),
                "--turns",
                str(turns),
                "--api-base",
                "http://127.0.0.1:8000/v1",
                "--model",
                served_model,
                "--save-predictions",
                preds_path,
                "--output",
                sp_out,
            ]
            if data_dir:
                eval_cmd.extend(["--data-dir", data_dir])
            if max_samples > 0:
                eval_cmd.extend(["--max-samples", str(max_samples)])

            print(
                f"[run_modal_wmc] Running eval ({sp_name}, seed={sp_seed}): "
                f"{' '.join(shlex.quote(c) for c in eval_cmd)}",
                flush=True,
            )
            subprocess.run(eval_cmd, env=env, cwd="/workspace", check=True)
            out_file = Path(sp_out)
            key = f"{sp_name}:seed{sp_seed}" if len(splits) > 1 or sanity_path.strip() else sp_name
            results_by_split[key] = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}
            volume.commit()

        if sanity_path.strip():
            import asyncio
            import httpx

            s_src = Path(sanity_path)
            s_rows = [json.loads(ln) for ln in s_src.read_text(encoding="utf-8").splitlines() if ln.strip()]
            s_out = Path(f"{MOUNT_PATH}/evals/general_sanity_{tag}_seed{seed}.jsonl")

            async def _run_sanity() -> list[dict[str, Any]]:
                sem = asyncio.Semaphore(24)
                timeout = httpx.Timeout(300.0, connect=30.0)
                async with httpx.AsyncClient(base_url="http://127.0.0.1:8000/v1", timeout=timeout) as client:

                    async def _one(idx: int, row: dict[str, Any]) -> dict[str, Any]:
                        msgs = row.get("messages")
                        if not isinstance(msgs, list) or not msgs:
                            msgs = [
                                {"role": "system", "content": "You are a helpful and precise assistant."},
                                {"role": "user", "content": str(row.get("prompt") or "")},
                            ]
                        payload = {
                            "model": served_model,
                            "messages": msgs,
                            "temperature": 0.0,
                            "max_tokens": 1024,
                            "seed": seed + idx,
                        }
                        async with sem:
                            resp = await client.post("/chat/completions", json=payload)
                            resp.raise_for_status()
                            data = resp.json()
                        choice = (data.get("choices") or [{}])[0]
                        content = str((choice.get("message") or {}).get("content") or "")
                        return {
                            "prompt_id": row.get("prompt_id") or row.get("problem_id") or f"sanity_{idx}",
                            "problem_id": row.get("problem_id") or row.get("prompt_id") or f"sanity_{idx}",
                            "category": row.get("category"),
                            "content": content,
                            "finish_reason": choice.get("finish_reason"),
                        }

                    return await asyncio.gather(*(_one(i, r) for i, r in enumerate(s_rows)))

            preds = asyncio.run(_run_sanity())
            s_out.parent.mkdir(parents=True, exist_ok=True)
            with s_out.open("w", encoding="utf-8") as fh:
                for p_row in preds:
                    fh.write(json.dumps(p_row, ensure_ascii=False) + "\n")
            results_by_split["general_sanity"] = {"count": len(preds), "predictions_path": str(s_out)}
            volume.commit()

        if len(splits) == 1 and not sanity_path.strip():
            return results_by_split[splits[0].split(":", 1)[0].strip()]
        return results_by_split
    finally:
        _stop_process(proc)
        volume.commit()


def _evaluate_turn1_locally(doc: dict[str, Any], raw_reply: str) -> dict[str, Any]:
    """Run local gold-free sandbox verification on a Turn-1 model reply using ``wmc.auditor``."""
    sys.path.insert(0, "/workspace")
    from wmc import auditor as wmc_auditor
    from wmc import prompts as wmc_prompts

    text = str(doc.get("text") or "")
    action, parse_status = wmc_prompts.parse_wmc_action(raw_reply)
    seen = wmc_prompts.initial_local_windows(text, skip_header=(doc.get("domain", "wmc") != "loghub"))
    eval_res = wmc_auditor.evaluate_wmc_prediction(
        doc,
        action,
        prior_verified_ok=False,
        prior_failed=False,
        seen_intervals=seen,
    )
    feedback_message = wmc_prompts.format_sandbox_feedback(text, eval_res)
    return {
        "parse_status": parse_status,
        "ok": bool(eval_res.get("local_verified_ok")),
        "accepted": bool(eval_res.get("accepted")),
        "exact_parser": bool(eval_res.get("exact_parser")),
        "coverage": eval_res.get("coverage"),
        "proxy_reward": eval_res.get("proxy_reward"),
        "greedy_merge": bool(eval_res.get("greedy_merge")),
        "greedy_merge_reasons": list(eval_res.get("greedy_merge_reasons") or []),
        "pii_leak": bool(eval_res.get("pii_leak")),
        "validator_message": eval_res.get("validator_message"),
        "residual_reason": eval_res.get("residual_reason"),
        "residual_fail_raw_char": eval_res.get("residual_fail_raw_char"),
        "feedback_message": feedback_message,
    }


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={MOUNT_PATH: volume},
    secrets=_SECRETS,
    timeout=4 * 3600,
)
def rollout_2turn(
    prompts_path: str,
    output_path: str,
    model_path: str = MINISTRAL_MODEL,
    revision: str = MINISTRAL_REVISION,
    adapter_path: str = "",
    config_format: str = "auto",
    mode: str = "branch_t2",
    n: int = 8,
    include_turn1_groups: bool = True,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_tokens: int = 1400,
    concurrency: int = 24,
    seed: int = 42,
    max_model_len: int = MAX_MODEL_LEN_CAP,
) -> dict[str, Any]:
    """Run interactive 2-turn local-sandbox rollouts on 1x H200 vLLM.

    Supported modes:
    - ``branch_t2`` (default for Offline GRPO): For each prompt document, generates 1 Turn-1
      anchor (or ``n`` Turn-1 candidates when ``include_turn1_groups=True``, using the first
      failing or first candidate as the Turn-2 anchor), executes the local sandbox verifier to
      build the exact deterministic verifier feedback turn, and samples ``n`` Turn-2
      completions conditioned on that shared 4-message trajectory prefix
      ``[system, user(t1), assistant(t1_anchor), user(verifier_feedback)]``.
    - ``turn1``: Samples ``n`` Turn-1 completions per prompt and scores them locally.
    - ``joint``: Samples ``n`` independent 2-turn trajectories (Turn-1 -> sandbox -> Turn-2).
    """
    import asyncio
    import httpx

    if mode not in ("branch_t2", "turn1", "joint"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'branch_t2', 'turn1', or 'joint'")

    _ensure_volume_dirs()
    volume.reload()
    sys.path.insert(0, "/workspace")
    from wmc import prompts as wmc_prompts

    src = Path(prompts_path)
    if not src.exists():
        raise FileNotFoundError(f"prompts_path not found on container/volume: {src}")
    docs = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not docs:
        raise ValueError(f"prompts_path is empty: {src}")

    proc, served_model = _start_vllm_server(
        model_path=model_path,
        revision=revision,
        adapter_path=adapter_path,
        config_format=config_format,
        max_model_len=max_model_len,
    )

    async def _chat(
        client: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        messages: list[dict[str, str]],
        *,
        n_samples: int,
        req_seed: int,
    ) -> list[dict[str, Any]]:
        payload = {
            "model": served_model,
            "messages": messages,
            "n": n_samples,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "seed": req_seed,
        }
        async with sem:
            resp = await client.post("/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
        out = []
        for choice in data.get("choices", []):
            msg = choice.get("message") or {}
            out.append(
                {
                    "content": str(msg.get("content") or ""),
                    "finish_reason": choice.get("finish_reason"),
                }
            )
        return out

    async def _run_all() -> list[dict[str, Any]]:
        sem = asyncio.Semaphore(concurrency)
        timeout = httpx.Timeout(600.0, connect=30.0)
        async with httpx.AsyncClient(base_url="http://127.0.0.1:8000/v1", timeout=timeout) as client:

            async def _one_doc(idx: int, doc: dict[str, Any]) -> list[dict[str, Any]]:
                base_messages = doc.get("messages") or wmc_prompts.make_turn1_messages(doc)
                if not isinstance(base_messages, list) or base_messages[0].get("role") != "system":
                    raise ValueError(f"Doc {idx} missing explicit system message in Turn-1 prompt")

                emitted: list[dict[str, Any]] = []
                n_t1 = n if (mode in ("turn1", "joint") or include_turn1_groups) else 1
                t1_replies = await _chat(client, sem, base_messages, n_samples=n_t1, req_seed=seed + idx * 101)

                loop = asyncio.get_running_loop()
                t1_diags = [
                    await loop.run_in_executor(None, _evaluate_turn1_locally, doc, rep["content"])
                    for rep in t1_replies
                ]
                problem_id = doc.get("problem_id") or doc.get("doc_id") or f"doc_{idx}"
                doc_meta = {
                    k: v
                    for k, v in doc.items()
                    if k
                    in (
                        "problem_id",
                        "domain",
                        "split",
                        "regime",
                        "layouts",
                        "mid_record_range",
                        "has_boilerplate",
                        "decoy_pii",
                        "records",
                        "text",
                    )
                }

                if mode == "turn1" or (mode == "branch_t2" and include_turn1_groups):
                    emitted.append(
                        {
                            "problem_id": problem_id,
                            "turn": 1,
                            "prompt": base_messages,
                            "completions": [rep["content"] for rep in t1_replies],
                            "finish_reasons": [rep["finish_reason"] for rep in t1_replies],
                            "turn1_diagnostics": t1_diags,
                            "doc_meta": doc_meta,
                            "served_model": served_model,
                        }
                    )

                if mode == "turn1":
                    return emitted

                if mode == "branch_t2":
                    # Prefer a failing Turn-1 attempt as the Turn-2 anchor so Turn-2 practices repair/disclosure;
                    # fall back to index 0 (which tests KEEP_LOCAL discipline when Turn 1 already passed!).
                    anchor_idx = next((i for i, d in enumerate(t1_diags) if not d["ok"]), 0)
                    anchor_reply = t1_replies[anchor_idx]["content"]
                    anchor_diag = t1_diags[anchor_idx]
                    t2_prompt = wmc_prompts.make_turn2_prompt_messages(
                        base_messages,
                        anchor_reply,
                        anchor_diag["feedback_message"],
                    )
                    t2_replies = await _chat(client, sem, t2_prompt, n_samples=n, req_seed=seed + idx * 101 + 50)
                    emitted.append(
                        {
                            "problem_id": problem_id,
                            "turn": 2,
                            "turn1_passed": bool(anchor_diag["ok"]),
                            "turn1_greedy_merge": bool(anchor_diag["greedy_merge"]),
                            "turn1_error": str(anchor_diag.get("validator_message") or anchor_diag.get("residual_reason") or ""),
                            "prompt": t2_prompt,
                            "completions": [rep["content"] for rep in t2_replies],
                            "finish_reasons": [rep["finish_reason"] for rep in t2_replies],
                            "doc_meta": doc_meta,
                            "served_model": served_model,
                        }
                    )
                    return emitted

                # mode == "joint": independent Turn-2 reply for each Turn-1 branch
                t2_branches = []
                for j, (rep, diag) in enumerate(zip(t1_replies, t1_diags, strict=True)):
                    t2_prompt = wmc_prompts.make_turn2_prompt_messages(
                        base_messages,
                        rep["content"],
                        diag["feedback_message"],
                    )
                    t2_one = await _chat(client, sem, t2_prompt, n_samples=1, req_seed=seed + idx * 101 + j + 1)
                    t2_branches.append(
                        {
                            "turn1": rep["content"],
                            "turn1_ok": bool(diag["ok"]),
                            "feedback": diag["feedback_message"],
                            "turn2": t2_one[0]["content"],
                            "turn2_finish_reason": t2_one[0]["finish_reason"],
                        }
                    )
                emitted.append(
                    {
                        "problem_id": problem_id,
                        "turn": "joint",
                        "prompt": base_messages,
                        "trajectories": t2_branches,
                        "doc_meta": doc_meta,
                        "served_model": served_model,
                    }
                )
                return emitted

            nested = await asyncio.gather(*(_one_doc(i, d) for i, d in enumerate(docs)))
            return [row for group in nested for row in group]

    try:
        t0 = time.monotonic()
        rows_out = asyncio.run(_run_all())
        elapsed = time.monotonic() - t0
        dst = Path(output_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("w", encoding="utf-8") as fh:
            for item in rows_out:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        summary = {
            "docs": len(docs),
            "emitted_groups": len(rows_out),
            "mode": mode,
            "n": n,
            "elapsed_s": round(elapsed, 2),
            "output_path": str(dst),
            "served_model": served_model,
        }
        print(f"[run_modal_wmc] rollout_2turn complete: {json.dumps(summary)}", flush=True)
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
    config: str = "wmc/configs/sft_smoke_20steps.yaml",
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

    print(f"[run_modal_wmc] Launching training: {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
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
    base_revision: str = MINISTRAL_REVISION,
) -> int:
    """Merge a LoRA adapter shard-by-shard on CPU (--streaming) with $0 GPU spend."""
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
    print(f"[run_modal_wmc] Merging adapter: {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    try:
        proc = subprocess.run(cmd, check=False)
        return int(proc.returncode)
    finally:
        volume.commit()


@app.function(
    image=train_image,
    cpu=4.0,
    memory=16384,
    volumes={MOUNT_PATH: volume},
    secrets=_SECRETS,
    timeout=2 * 3600,
)
def upload_hf(
    local_dir: str,
    repo_id: str,
    repo_type: str = "model",
    path_in_repo: str = "",
    private: bool = False,
    ignore_adapter_readme: bool = True,
    commit_message: str = "Upload What-Must-Cross Halo artifact",
) -> dict[str, Any]:
    """Upload a merged model, adapter, or dataset folder from Modal Volume to HF Hub ($0 GPU)."""
    import shutil
    import tempfile

    from huggingface_hub import HfApi

    _ensure_volume_dirs()
    volume.reload()

    src = Path(local_dir)
    if not src.exists():
        raise FileNotFoundError(f"local_dir does not exist on volume: {src}")

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)
    ignore_patterns = ["_reference_cache/**", "*.tmp", "**/__pycache__/**"]

    is_hf_merged = (src / "model.safetensors.index.json").exists() and not (
        src / "consolidated.safetensors"
    ).exists()
    if is_hf_merged:
        # Exclude Mistral consolidated-only metadata copied from base so standard HF vLLM serve works cleanly.
        ignore_patterns.extend(
            ["params.json", "tekken.json", "original/**", "SYSTEM_PROMPT.txt", ".gitattributes", "README.md"]
        )

    is_adapter = (src / "adapter_config.json").exists()
    if ignore_adapter_readme and is_adapter:
        # PEFT auto-writes README.md with local /mnt/halo-wmc base_model paths rejected by HF YAML validator.
        ignore_patterns.append("README.md")

    upload_src = src
    tmp_ctx = None
    try:
        if is_adapter:
            cfg_path = src / "adapter_config.json"
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            base_val = str(cfg.get("base_model_name_or_path") or "")
            if base_val.startswith("/"):
                tmp_ctx = tempfile.TemporaryDirectory(prefix="wmc_adapter_stage_")
                upload_src = Path(tmp_ctx.name)
                for item in src.iterdir():
                    if item.name in ("README.md", "_reference_cache") or item.name.endswith(".tmp"):
                        continue
                    dst = upload_src / item.name
                    if item.is_dir():
                        shutil.copytree(item, dst)
                    else:
                        shutil.copy2(item, dst)
                cfg["base_model_name_or_path"] = MINISTRAL_MODEL
                (upload_src / "adapter_config.json").write_text(
                    json.dumps(cfg, indent=2) + "\n", encoding="utf-8"
                )

        url = api.upload_folder(
            folder_path=str(upload_src),
            repo_id=repo_id,
            repo_type=repo_type,
            path_in_repo=path_in_repo or None,
            ignore_patterns=ignore_patterns,
            commit_message=commit_message,
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    info = {
        "repo_id": repo_id,
        "repo_type": repo_type,
        "path_in_repo": path_in_repo,
        "commit_url": str(url),
        "ignored": ignore_patterns,
    }
    print(f"[run_modal_wmc] upload_hf complete: {json.dumps(info)}", flush=True)
    return info


@app.local_entrypoint()
def main(
    action: str = "smoke_eval",
    method: str = "sft",
    config: str = "wmc/configs/sft_smoke_20steps.yaml",
    extra_args: str = "",
    split: str = "mixed_fresh",
    seed: int = 42,
    model_path: str = MINISTRAL_MODEL,
    revision: str = MINISTRAL_REVISION,
    adapter_path: str = "",
    config_format: str = "auto",
    max_samples: int = 0,
    prompts_path: str = "",
    output_path: str = "",
    eval_tag: str = "",
    adapter_dir: str = "",
    output_dir: str = "",
    local_dir: str = "",
    repo_id: str = "",
    repo_type: str = "model",
    path_in_repo: str = "",
    mode: str = "branch_t2",
    n: int = 8,
    include_turn1_groups: bool = True,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_tokens: int = 1400,
    concurrency: int = 24,
    turns: int = 2,
    data_dir: str = "",
    sanity_path: str = "",
    max_model_len: int = MAX_MODEL_LEN_CAP,
) -> None:
    if action == "smoke_eval":
        res = smoke_eval.remote(
            split=split,
            seed=seed,
            model_path=model_path,
            revision=revision,
            adapter_path=adapter_path,
            config_format=config_format,
            max_samples=max_samples,
            output_path=output_path,
            eval_tag=eval_tag,
            turns=turns,
            data_dir=data_dir,
            sanity_path=sanity_path,
            max_model_len=max_model_len,
        )
        print(json.dumps(res, indent=2))
    elif action == "rollout_2turn":
        if not prompts_path or not output_path:
            raise SystemExit("--prompts-path and --output-path are required for action=rollout_2turn")
        res = rollout_2turn.remote(
            prompts_path=prompts_path,
            output_path=output_path,
            model_path=model_path,
            revision=revision,
            adapter_path=adapter_path,
            config_format=config_format,
            mode=mode,
            n=n,
            include_turn1_groups=include_turn1_groups,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            concurrency=concurrency,
            seed=seed,
            max_model_len=max_model_len,
        )
        print(json.dumps(res, indent=2))
    elif action == "train":
        rc = train.remote(method=method, config=config, extra_args=extra_args)
        if rc != 0:
            raise SystemExit(rc)
    elif action == "merge_adapter":
        if not adapter_dir or not output_dir:
            raise SystemExit("--adapter-dir and --output-dir are required for action=merge_adapter")
        rc = merge_adapter.remote(adapter_dir=adapter_dir, output_dir=output_dir, base_revision=revision)
        if rc != 0:
            raise SystemExit(rc)
    elif action == "upload_hf":
        if not local_dir or not repo_id:
            raise SystemExit("--local-dir and --repo-id are required for action=upload_hf")
        res = upload_hf.remote(
            local_dir=local_dir,
            repo_id=repo_id,
            repo_type=repo_type,
            path_in_repo=path_in_repo,
        )
        print(json.dumps(res, indent=2))
    else:
        raise SystemExit(
            f"Unknown --action {action!r}; choose from smoke_eval, rollout_2turn, train, merge_adapter, upload_hf"
        )
