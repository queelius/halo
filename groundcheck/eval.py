"""Standalone tokenless evaluator for GroundCheck on Nemotron-3.5-Lightning.

Features:
- 100% Python stdlib when using an OpenAI-compatible endpoint (vLLM or Nebius Token Factory).
- Auto-server mode: if --api-base is omitted, detects `shutil.which("vllm")` and launches
  `vllm serve <model> --mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3` automatically,
  or falls back cleanly to local Hugging Face `transformers` generation when vLLM is unavailable.
- Anti-confound dual-mode protocol: `--mode nothink` (max_tokens=1024, enable_thinking=False),
  `--mode think` (max_tokens=4096, enable_thinking=True), or `--mode both` (runs both in one command).
- Writes outputs under `/tmp/` by default so read-only workspaces never fail.
- The two published models and the public dataset default to pinned Hub revisions
  (`PINNED_MODEL_REVISIONS`, `PINNED_DATASET_REVISIONS`); `--revision` and `--hf-dataset-revision` override them.
- Optional `--live-firecrawl <URL> --claim "<text>"` mode scrapes a live URL via Firecrawl v2
  (using `FIRECRAWL_API_KEY` from the environment) and verifies every cited quote deterministically.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from .prompts import build_messages, extract_dense_window
from .schema import GroundCheckItem, load_jsonl, normalize_ws, parse_json_obj, save_jsonl
from .verifier import aggregate_results, verify_prediction

DEFAULT_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
CHAMPION_MODEL = "queelius/nemotron-3.5-lightning-groundcheck-grpo"
DEFAULT_HF_DATASET = "queelius/groundcheck-firecrawl-2026"
DEFAULT_OUTPUT = "/tmp/groundcheck_eval.json"
UNPINNED_REVISION = "main"

# Hub commits the reported numbers were scored against; a model or dataset outside these tables resolves to `main`.
PINNED_MODEL_REVISIONS: dict[str, str] = {
    DEFAULT_MODEL: "a9904d24bcc1d289a1950fa9d2b978c47cf903b9",
    CHAMPION_MODEL: "14f46f0a8876c585ef3a8105bb16948d97407108",
}
PINNED_DATASET_REVISIONS: dict[str, str] = {
    DEFAULT_HF_DATASET: "564e7a7679d41eb1f6575d385751043350fd167c",
}
SEED_MEAN_METRICS = ("strict_grounded_acc", "quote_fabrication_rate", "verdict_acc", "avg_completion_tokens")

MODE_PRESETS: dict[str, dict[str, Any]] = {
    "nothink": {
        "label": "nothink_1024",
        "max_tokens": 1024,
        "enable_thinking": False,
    },
    "think": {
        "label": "think_4096",
        "max_tokens": 4096,
        "enable_thinking": True,
    },
}


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_vllm_healthy(port: int, proc: subprocess.Popen[Any], timeout_s: int = 600) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(3)
    raise TimeoutError(f"vllm server did not become healthy on port {port} within {timeout_s}s")


def _launch_vllm_server(
    model: str,
    *,
    revision: str = "",
    port: int,
    max_model_len: int = 16384,
    gpu_memory_utilization: float = 0.90,
) -> subprocess.Popen[Any]:
    vllm_bin = shutil.which("vllm")
    if not vllm_bin:
        raise FileNotFoundError("vllm binary not found on PATH")
    cmd = [
        vllm_bin,
        "serve",
        model,
        "--port",
        str(port),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--max-model-len",
        str(max_model_len),
        "--mamba-ssm-cache-dtype",
        "float32",
        "--reasoning-parser",
        "nemotron_v3",
        "--enable-prefix-caching",
    ]
    if revision and not Path(model).exists():
        cmd.extend(["--revision", revision])
    print(f"[groundcheck.eval] Starting vLLM: {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    return subprocess.Popen(cmd)


def resolve_model_revision(model: str, revision: str = "") -> str:
    """Return the Hub revision to load `model` at: the explicit one, else its pin, else `main`; "" for a local path."""
    if Path(model).exists():
        return ""
    return revision or PINNED_MODEL_REVISIONS.get(model, UNPINNED_REVISION)


def resolve_dataset_revision(hf_dataset: str, revision: str = "") -> str:
    """Return the Hub revision to read `hf_dataset` at: the explicit one, else its pin, else `main`."""
    return revision or PINNED_DATASET_REVISIONS.get(hf_dataset, UNPINNED_REVISION)


def _fetch_hf_jsonl_tokenless(hf_dataset: str, split: str, revision: str) -> list[dict[str, Any]]:
    """Fetch a public HF dataset JSONL split at `revision` over HTTPS without HF_TOKEN or third-party deps."""
    candidates = [
        f"https://huggingface.co/datasets/{hf_dataset}/resolve/{revision}/data/{split}.jsonl",
        f"https://huggingface.co/datasets/{hf_dataset}/resolve/{revision}/{split}.jsonl",
    ]
    last_err: Exception | None = None
    for url in candidates:
        req = urllib.request.Request(url, headers={"User-Agent": "groundcheck-eval/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = resp.read().decode("utf-8")
            rows = [json.loads(ln) for ln in body.splitlines() if ln.strip()]
            if rows:
                return rows
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download tokenless split {split!r} from {hf_dataset}@{revision}: {last_err}")


def _load_items(
    *,
    dataset_path: str | None,
    hf_dataset: str,
    split: str,
    revision: str = "",
    max_samples: int = 0,
) -> list[GroundCheckItem]:
    if dataset_path:
        raw_rows = load_jsonl(dataset_path)
    else:
        rev = resolve_dataset_revision(hf_dataset, revision)
        splits = ("eval_ood_hosts", "eval_fresh_live") if split == "all" else (split,)
        raw_rows = [row for sp in splits for row in _fetch_hf_jsonl_tokenless(hf_dataset, sp, rev)]
    items = [GroundCheckItem.from_dict(r) for r in raw_rows]
    if max_samples > 0:
        items = items[:max_samples]
    return items


def _call_chat_completion(
    api_base: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float,
    seed: int,
    enable_thinking: bool,
    api_key: str = "",
    timeout_s: int = 240,
) -> dict[str, Any]:
    url = api_base.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    headers = {"Content-Type": "application/json", "User-Agent": "groundcheck-eval/1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err: Exception | None = None
    for attempt in range(3):
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            usage = data.get("usage") or {}
            return {
                "content": msg.get("content") or "",
                "reasoning_content": msg.get("reasoning_content") or "",
                "finish_reason": choice.get("finish_reason") or "",
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
            }
        except Exception as exc:
            last_err = exc
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    return {
        "content": "",
        "reasoning_content": "",
        "finish_reason": "error",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "error": str(last_err),
    }


def _build_hf_generator(model_path: str, revision: str = "") -> Any:
    """Lazy Hugging Face transformers fallback when vLLM binary is unavailable."""
    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    kwargs: dict[str, Any] = {"trust_remote_code": True}
    if revision and not Path(model_path).exists():
        kwargs["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(model_path, **kwargs)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        **kwargs,
    )
    model.eval()

    def _generate(
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
        seed: int,
        enable_thinking: bool,
    ) -> dict[str, Any]:
        torch.manual_seed(seed)
        try:
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        in_len = int(inputs["input_ids"].shape[-1])
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
        with torch.no_grad():
            out_ids = model.generate(**inputs, **gen_kwargs)
        new_ids = out_ids[0][in_len:]
        text = tokenizer.decode(new_ids, skip_special_tokens=True)
        finish_reason = "length" if len(new_ids) >= max_tokens else "stop"
        return {
            "content": text,
            "reasoning_content": "",
            "finish_reason": finish_reason,
            "prompt_tokens": in_len,
            "completion_tokens": int(len(new_ids)),
        }

    return _generate


def evaluate_mode(
    items: list[GroundCheckItem],
    *,
    mode: str,
    api_base: str | None,
    model: str,
    max_tokens_override: int | None = None,
    temperature: float = 0.0,
    seed: int = 42,
    concurrency: int = 16,
    api_key: str = "",
    hf_generator: Any | None = None,
    save_predictions_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate all items in a single reasoning mode (`nothink` or `think`)."""
    preset = MODE_PRESETS[mode]
    max_tokens = max_tokens_override if max_tokens_override is not None else int(preset["max_tokens"])
    enable_thinking = bool(preset["enable_thinking"])
    t0 = time.monotonic()

    def _run_one(item: GroundCheckItem) -> dict[str, Any]:
        msgs = build_messages(item)
        if hf_generator is not None:
            resp = hf_generator(
                msgs,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                enable_thinking=enable_thinking,
            )
        else:
            assert api_base is not None
            resp = _call_chat_completion(
                api_base,
                model,
                msgs,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                enable_thinking=enable_thinking,
                api_key=api_key,
            )
        ver = verify_prediction(resp.get("content") or "", item)
        rec = {
            "problem_id": item.problem_id,
            "split": item.split,
            "regime": item.regime,
            "host": item.host,
            "url": item.url,
            "gold_verdict": item.verdict,
            "mode": mode,
            "max_tokens": max_tokens,
            "enable_thinking": enable_thinking,
            "finish_reason": resp.get("finish_reason", ""),
            "prompt_tokens": resp.get("prompt_tokens", 0),
            "completion_tokens": resp.get("completion_tokens", 0),
            "content": resp.get("content", ""),
            "reasoning_content": resp.get("reasoning_content", ""),
            **ver.to_dict(),
        }
        return rec

    if hf_generator is not None or concurrency <= 1:
        records = [_run_one(it) for it in items]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            records = list(pool.map(_run_one, items))

    if save_predictions_path is not None:
        save_jsonl(save_predictions_path, records)

    summary = aggregate_results(records)
    summary["mode"] = mode
    summary["mode_label"] = preset["label"]
    summary["max_tokens"] = max_tokens
    summary["enable_thinking"] = enable_thinking
    summary["seed"] = seed
    summary["model"] = model
    summary["elapsed_sec"] = round(time.monotonic() - t0, 2)
    return summary


def scrape_firecrawl_live(url: str, *, api_key: str, timeout_s: int = 60) -> str:
    """Scrape a live URL to clean markdown via Firecrawl v2 `/v2/scrape`."""
    req = urllib.request.Request(
        "https://api.firecrawl.dev/v2/scrape",
        data=json.dumps({"url": url, "formats": ["markdown"], "onlyMainContent": True}).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "groundcheck-live/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    data = body.get("data") or {}
    md = str(data.get("markdown") or "").strip()
    if not md:
        raise RuntimeError(f"Firecrawl v2 returned empty markdown for {url}")
    return md


def run_live_firecrawl(
    url: str,
    claim: str,
    *,
    api_base: str | None,
    model: str,
    mode: str,
    temperature: float,
    seed: int,
    api_key: str,
    firecrawl_key: str,
    hf_generator: Any | None = None,
) -> dict[str, Any]:
    """Live Firecrawl v2 scrape + GroundCheck verification on an arbitrary URL & claim."""
    markdown = scrape_firecrawl_live(url, api_key=firecrawl_key)
    excerpt = extract_dense_window(markdown, max_chars=3400)
    host = urllib.parse.urlparse(url).netloc
    live_item = GroundCheckItem(
        problem_id="live_firecrawl_001",
        split="live_firecrawl",
        host=host,
        url=url,
        verdict="SUPPORTED",  # placeholder; live mode reports raw JSON + verbatim quote audit
        claim=claim,
        docs={"DOC 1": excerpt},
    )
    preset = MODE_PRESETS["nothink" if mode == "both" else mode]
    msgs = build_messages(live_item)
    if hf_generator is not None:
        resp = hf_generator(
            msgs,
            max_tokens=int(preset["max_tokens"]),
            temperature=temperature,
            seed=seed,
            enable_thinking=bool(preset["enable_thinking"]),
        )
    else:
        assert api_base is not None
        resp = _call_chat_completion(
            api_base,
            model,
            msgs,
            max_tokens=int(preset["max_tokens"]),
            temperature=temperature,
            seed=seed,
            enable_thinking=bool(preset["enable_thinking"]),
            api_key=api_key,
        )
    pred = parse_json_obj(resp.get("content") or "")
    doc_norm = normalize_ws(excerpt)
    quote_audit: list[dict[str, Any]] = []
    fabricated = False
    if isinstance(pred, dict) and isinstance(pred.get("evidence"), list):
        for ev in pred["evidence"]:
            q = normalize_ws(str((ev or {}).get("quote") or ""))
            ok = (20 <= len(q) <= 360) and (q in doc_norm)
            if not ok:
                fabricated = True
            quote_audit.append({"doc_id": (ev or {}).get("doc_id"), "quote": q, "verbatim_in_live_doc": ok})
    return {
        "live_firecrawl": True,
        "url": url,
        "claim": claim,
        "scraped_chars": len(markdown),
        "window_chars": len(excerpt),
        "model": model,
        "mode": preset["label"],
        "parsed_prediction": pred,
        "quote_audit": quote_audit,
        "any_quote_fabricated": fabricated,
        "completion_tokens": resp.get("completion_tokens", 0),
        "finish_reason": resp.get("finish_reason", ""),
    }


def _seed_mean(per_seed_modes: list[dict[str, dict[str, Any]]]) -> dict[str, dict[str, float]]:
    """Average each headline metric over seeds, per mode label; every seed scores the same items."""
    return {
        label: {
            metric: round(sum(modes[label][metric] for modes in per_seed_modes) / len(per_seed_modes), 4)
            for metric in SEED_MEAN_METRICS
        }
        for label in per_seed_modes[0]
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Standalone GroundCheck evaluator for Nemotron-3.5-Lightning.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model ID or local merged checkpoint path.")
    parser.add_argument("--revision", default="", help="HF revision of --model. Default: the pinned commit of the two published models, `main` for any other.")
    parser.add_argument("--api-base", default="", help="Existing OpenAI-compatible API base URL (e.g. http://127.0.0.1:8000/v1).")
    parser.add_argument("--api-key-env", default="", help="Optional env var name holding Bearer API key (never pass key literals).")
    parser.add_argument("--backend", choices=("auto", "vllm", "hf"), default="auto", help="Backend when --api-base is omitted.")
    parser.add_argument("--dataset", default="", help="Local JSONL dataset path; if omitted, fetches tokenless from --hf-dataset.")
    parser.add_argument("--hf-dataset", default=DEFAULT_HF_DATASET, help="Public HF dataset repo for tokenless fallback.")
    parser.add_argument("--hf-dataset-revision", default="", help="HF revision of --hf-dataset. Default: the pinned commit of the public dataset, `main` for any other.")
    parser.add_argument("--split", default="eval_ood_hosts", help="Split name when fetching from --hf-dataset (`eval_ood_hosts`, `eval_fresh_live`, or `all`).")
    parser.add_argument("--mode", choices=("nothink", "think", "both"), default="both", help="Evaluation reasoning mode.")
    parser.add_argument("--max-tokens", type=int, default=None, help="Optional max_tokens override for single-mode runs.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0 = deterministic greedy).")
    parser.add_argument("--seed", type=int, default=42, help="Single random seed (used when --seeds is omitted).")
    parser.add_argument("--seeds", default="", help="Optional comma-separated seeds for multi-seed evaluation (e.g. 42,137,2026).")
    parser.add_argument("--concurrency", type=int, default=16, help="Concurrent HTTP requests for OpenAI-compatible server.")
    parser.add_argument("--max-samples", type=int, default=0, help="Optional cap on evaluated items (0 = all).")
    parser.add_argument("--max-model-len", type=int, default=16384, help="Auto-launched vLLM max_model_len.")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90, help="Auto-launched vLLM GPU memory fraction.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output JSON summary path (default under /tmp/).")
    parser.add_argument("--save-predictions", default="", help="Optional prefix/path to save per-item JSONL predictions.")
    parser.add_argument("--live-firecrawl", default="", help="Optional live URL to scrape via Firecrawl v2 and verify against --claim.")
    parser.add_argument("--claim", default="", help="Claim to verify when using --live-firecrawl.")
    args = parser.parse_args(argv)

    api_key = os.environ.get(args.api_key_env, "").strip() if args.api_key_env else ""
    api_base = args.api_base.strip() or None
    model_revision = resolve_model_revision(args.model, args.revision)
    dataset_revision = resolve_dataset_revision(args.hf_dataset, args.hf_dataset_revision)
    if api_base is None and model_revision == UNPINNED_REVISION:
        print(f"[groundcheck.eval] WARNING: {args.model} has no pinned revision; loading `main`. Pass --revision to pin it.", flush=True)
    if not args.dataset and not args.live_firecrawl and dataset_revision == UNPINNED_REVISION:
        print(f"[groundcheck.eval] WARNING: {args.hf_dataset} has no pinned revision; reading `main`. Pass --hf-dataset-revision to pin it.", flush=True)
    vllm_proc: subprocess.Popen[Any] | None = None
    hf_gen: Any | None = None

    try:
        if api_base is None:
            use_vllm = args.backend == "vllm" or (args.backend == "auto" and shutil.which("vllm") is not None)
            if use_vllm:
                port = _find_free_port()
                vllm_proc = _launch_vllm_server(
                    args.model,
                    revision=model_revision,
                    port=port,
                    max_model_len=args.max_model_len,
                    gpu_memory_utilization=args.gpu_memory_utilization,
                )
                _wait_vllm_healthy(port, vllm_proc, timeout_s=600)
                api_base = f"http://127.0.0.1:{port}/v1"
            else:
                print("[groundcheck.eval] vllm binary unavailable or --backend=hf selected; falling back to transformers.", flush=True)
                hf_gen = _build_hf_generator(args.model, revision=model_revision)

        if args.live_firecrawl:
            if not args.claim:
                raise SystemExit("--claim is required when using --live-firecrawl")
            fc_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
            if not fc_key:
                raise SystemExit("FIRECRAWL_API_KEY must be set in environment for --live-firecrawl")
            result = run_live_firecrawl(
                args.live_firecrawl,
                args.claim,
                api_base=api_base,
                model=args.model,
                mode=args.mode,
                temperature=args.temperature,
                seed=args.seed,
                api_key=api_key,
                firecrawl_key=fc_key,
                hf_generator=hf_gen,
            )
        else:
            items = _load_items(
                dataset_path=args.dataset or None,
                hf_dataset=args.hf_dataset,
                split=args.split,
                revision=dataset_revision,
                max_samples=args.max_samples,
            )
            seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] if args.seeds.strip() else [args.seed]
            modes_to_run = ["nothink", "think"] if args.mode == "both" else [args.mode]

            seed_modes: list[dict[str, dict[str, Any]]] = []

            def _eval_one_seed(sd: int) -> dict[str, Any]:
                mode_results: dict[str, dict[str, Any]] = {}
                for m in modes_to_run:
                    pred_path: Path | None = None
                    if args.save_predictions:
                        p = Path(args.save_predictions)
                        suffix_parts = []
                        if len(seeds) > 1:
                            suffix_parts.append(f"s{sd}")
                        if len(modes_to_run) > 1:
                            suffix_parts.append(m)
                        tag_s = ("_" + "_".join(suffix_parts)) if suffix_parts else ""
                        pred_path = p.with_name(f"{p.stem}{tag_s}{p.suffix or '.jsonl'}")
                    mode_results[MODE_PRESETS[m]["label"]] = evaluate_mode(
                        items,
                        mode=m,
                        api_base=api_base,
                        model=args.model,
                        max_tokens_override=args.max_tokens if len(modes_to_run) == 1 else None,
                        temperature=args.temperature,
                        seed=sd,
                        concurrency=args.concurrency,
                        api_key=api_key,
                        hf_generator=hf_gen,
                        save_predictions_path=pred_path,
                    )
                seed_modes.append(mode_results)
                if len(modes_to_run) == 1:
                    return next(iter(mode_results.values()))
                primary = mode_results["nothink_1024"]
                return {
                    "model": args.model,
                    "dataset": args.dataset or f"{args.hf_dataset}:{args.split}",
                    "seed": sd,
                    "total": primary["total"],
                    "by_split": {
                        sp: {
                            "nothink_1024": primary["by_split"][sp],
                            "think_4096": mode_results["think_4096"]["by_split"][sp],
                        }
                        for sp in sorted(primary.get("by_split", {}).keys())
                    },
                    "modes": mode_results,
                }

            if len(seeds) == 1:
                result = _eval_one_seed(seeds[0])
            else:
                per_seed = {str(sd): _eval_one_seed(sd) for sd in seeds}
                result = {
                    "model": args.model,
                    "dataset": args.dataset or f"{args.hf_dataset}:{args.split}",
                    "seeds": seeds,
                    "total": len(items),
                    "seed_mean": _seed_mean(seed_modes),
                    "per_seed": per_seed,
                }
            if not args.api_base.strip():
                result["model_revision"] = model_revision or "local"
            if not args.dataset:
                result["dataset_revision"] = dataset_revision

        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    finally:
        if vllm_proc is not None:
            vllm_proc.terminate()
            try:
                vllm_proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                vllm_proc.kill()
                vllm_proc.wait(timeout=10)


if __name__ == "__main__":
    raise SystemExit(main())
