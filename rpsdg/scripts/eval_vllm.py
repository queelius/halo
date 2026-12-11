#!/usr/bin/env python3
"""Standalone tokenless vLLM evaluation wrapper for Self-RPSDG (Muse-Glimmer-30B).

Mirrors the exact measured vLLM serving path used in all reported benchmarks:
  1. Checks that ``vllm`` is available on PATH (clean actionable error if missing).
  2. Launches ``vllm serve <model>`` on a free localhost port with Halo's
     ``muse-glimmer-reasoning-effort.jinja`` chat template and ``--reasoning-parser muse_glimmer``.
  3. Waits for ``/health`` (HTTP 200).
  4. Runs ``python -m rpsdg.eval --api-base http://127.0.0.1:<port>/v1 --concurrency 16``.
  5. Cleanly terminates the vLLM subprocess in ``finally:``.

Usage (zero API keys required; writes output outside the repo tree by default):
  python rpsdg/scripts/eval_vllm.py \
      --model queelius/muse-glimmer-30b-self-rpsdg-grpo \
      --split all --seed 42 --output /tmp/rpsdg_eval.json
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHAT_TEMPLATE_REL = Path("jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")
CONTAINER_CHAT_TEMPLATE = Path("/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")


def resolve_chat_template(explicit: str | None = None) -> str:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"Specified --chat-template does not exist: {p}")
        return str(p)
    repo_cand = REPO_ROOT / DEFAULT_CHAT_TEMPLATE_REL
    if repo_cand.is_file():
        return str(repo_cand)
    if CONTAINER_CHAT_TEMPLATE.is_file():
        return str(CONTAINER_CHAT_TEMPLATE)
    raise FileNotFoundError(
        f"Could not locate Muse-Glimmer Jinja chat template at {repo_cand} or {CONTAINER_CHAT_TEMPLATE}; "
        "pass --chat-template explicitly."
    )


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def build_vllm_cmd(
    *,
    model: str,
    port: int,
    chat_template: str,
    revision: str = "",
    adapter: str = "",
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.90,
    max_lora_rank: int = 64,
) -> tuple[list[str], str]:
    cmd = [
        "vllm",
        "serve",
        model,
        "--port",
        str(port),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--max-model-len",
        str(max_model_len),
        "--chat-template",
        chat_template,
        "--reasoning-parser",
        "muse_glimmer",
        "--enable-prefix-caching",
    ]
    if revision and not Path(model).exists():
        cmd.extend(["--revision", revision, "--tokenizer-revision", revision])
    served_model = model
    if adapter:
        cfg_file = Path(adapter) / "adapter_config.json"
        if not cfg_file.exists():
            raise FileNotFoundError(f"LoRA adapter directory {adapter!r} is missing adapter_config.json")
        cmd.extend(
            [
                "--enable-lora",
                "--max-lora-rank",
                str(max_lora_rank),
                "--lora-modules",
                f"rpsdg={adapter}",
            ]
        )
        served_model = "rpsdg"
    return cmd, served_model


def wait_for_vllm(base_url: str, proc: subprocess.Popen[Any], timeout_s: int = 900) -> None:
    health_url = f"{base_url.rstrip('/')}/health"
    deadline = time.monotonic() + timeout_s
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


def stop_vllm(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Standalone vLLM evaluator for Self-RPSDG (Muse-Glimmer-30B)."
    )
    parser.add_argument("--model", type=str, required=True, help="HF model ID or local merged checkpoint.")
    parser.add_argument("--revision", type=str, default="", help="Optional HF revision SHA.")
    parser.add_argument("--adapter", type=str, default="", help="Optional local PEFT LoRA adapter directory.")
    parser.add_argument(
        "--split",
        type=str,
        default="all",
        choices=["ood_integrals", "circuits_test", "circuits_extrap", "fresh", "heldout", "all"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds (e.g. 42,137,2026).")
    parser.add_argument("--visible-only", action="store_true", help="Score only the visible answer.")
    parser.add_argument("--reasoning-effort", type=str, default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=1600)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--chat-template", type=str, default=None)
    parser.add_argument("--vllm-startup-timeout", type=int, default=900)
    parser.add_argument("--save-predictions", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("/tmp/rpsdg_eval.json"))
    args = parser.parse_args(argv)

    if shutil.which("vllm") is None:
        raise RuntimeError(
            "'vllm' executable was not found on PATH. Run this wrapper inside a Halo vLLM image "
            "(public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0) or start vLLM externally and call "
            "python -m rpsdg.eval --api-base http://127.0.0.1:8000/v1."
        )

    chat_template = resolve_chat_template(args.chat_template)
    port = pick_free_port()
    vllm_cmd, served_model = build_vllm_cmd(
        model=args.model,
        port=port,
        chat_template=chat_template,
        revision=args.revision,
        adapter=args.adapter,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )

    eval_cmd = [
        sys.executable,
        "-m",
        "rpsdg.eval",
        "--split",
        args.split,
        "--api-base",
        f"http://127.0.0.1:{port}/v1",
        "--model",
        served_model,
        "--reasoning-effort",
        args.reasoning_effort,
        "--max-tokens",
        str(args.max_tokens),
        "--temperature",
        str(args.temperature),
        "--concurrency",
        str(args.concurrency),
        "--output",
        str(args.output),
    ]
    if args.visible_only:
        eval_cmd.append("--visible-only")
    if args.seeds:
        eval_cmd.extend(["--seeds", args.seeds])
    else:
        eval_cmd.extend(["--seed", str(args.seed)])
    if args.max_samples is not None:
        eval_cmd.extend(["--max-samples", str(args.max_samples)])
    if args.save_predictions is not None:
        eval_cmd.extend(["--save-predictions", str(args.save_predictions)])

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    repo_str = str(REPO_ROOT)
    env["PYTHONPATH"] = f"{repo_str}:{existing_pp}" if existing_pp else repo_str

    print(f"[eval_vllm] Starting vLLM: {' '.join(shlex.quote(c) for c in vllm_cmd)}", file=sys.stderr, flush=True)
    proc = subprocess.Popen(vllm_cmd, env=env)
    try:
        wait_for_vllm(f"http://127.0.0.1:{port}", proc, timeout_s=args.vllm_startup_timeout)
        print(f"[eval_vllm] Running eval: {' '.join(shlex.quote(c) for c in eval_cmd)}", file=sys.stderr, flush=True)
        subprocess.run(eval_cmd, env=env, check=True)
    finally:
        stop_vllm(proc)


if __name__ == "__main__":
    main()
