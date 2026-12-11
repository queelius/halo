"""Tokenless deterministic AWS-compliant evaluator for What-Must-Cross (`wmc`).

Usage examples:
  # 1. Offline deterministic scoring of saved predictions JSONL (0 GPU, 0 API tokens):
  python -m wmc.eval --split fresh --seed 42 --score-predictions preds.jsonl --output summary.json

  # 2. Evaluate against a local OpenAI-compatible vLLM server (e.g. Ministral-3-8B):
  python -m wmc.eval --split all --api-base http://127.0.0.1:8000/v1 \
      --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --seeds 42,137,2026 --output eval_summary.json

  # 3. Evaluate on infinite fresh procedural unseen archives + Loghub OOD:
  python -m wmc.eval --split fresh --seed 999 --api-base http://127.0.0.1:8000/v1 \
      --model queelius/ministral-3-8b-what-must-cross-wc --max-samples 40
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shlex
import shutil
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wmc.auditor import (
    disclosed_bytes_of,
    evaluate_loghub_prediction,
    evaluate_wmc_prediction,
)
from wmc.generator import DEFAULT_HF_DATASET_REPO, load_wmc_split
from wmc.prompts import (
    format_sandbox_feedback,
    initial_local_windows,
    make_turn1_messages,
    make_turn2_prompt_messages,
    parse_loghub_action,
    parse_wmc_action,
)


def _mean_or_none(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 4) if vals else None


def score_single_prediction(
    item: dict[str, Any],
    raw_content: str,
    *,
    prior_verified_ok: bool = False,
    prior_failed: bool = False,
    seen_intervals: list[tuple[int, int]] | None = None,
    gen_tokens: int | None = None,
) -> dict[str, Any]:
    """Deterministically verify one WMC or Loghub prediction (zero API tokens)."""
    dom = item.get("domain", "wmc")
    if dom == "loghub":
        act, _ = parse_loghub_action(raw_content)
        parser_src = act["parser"] if act else ""
        disc_b = disclosed_bytes_of(act) if act else 0
        sc = evaluate_loghub_prediction(item, parser_src, disclosed_bytes=disc_b)
        sc["split"] = item.get("split") or "loghub_ood"
        sc["gen_tokens"] = gen_tokens
        return sc

    act, parse_err = parse_wmc_action(raw_content)
    sc = evaluate_wmc_prediction(
        item,
        act,
        prior_verified_ok=prior_verified_ok,
        prior_failed=prior_failed,
        seen_intervals=seen_intervals,
    )
    sc["split"] = item.get("split") or "wmc"
    sc["parse_error"] = None if parse_err == "ok" else parse_err
    sc["gen_tokens"] = gen_tokens
    return sc


def aggregate_wmc_scores(scored_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate scored prediction rows across WMC and Loghub domains."""
    n = len(scored_rows)
    if n == 0:
        return {"total": 0, "exact_parser_rate": 0.0, "by_domain": {}}

    wmc_rows = [r for r in scored_rows if r.get("domain") == "wmc"]
    log_rows = [r for r in scored_rows if r.get("domain") == "loghub"]

    def _agg_common(rows: list[dict[str, Any]]) -> dict[str, Any]:
        k = len(rows)
        toks = [int(r["gen_tokens"]) for r in rows if r.get("gen_tokens") is not None]
        return {
            "total": k,
            "parse_rate": round(sum(1 for r in rows if r.get("parse_ok")) / k, 4),
            "accepted_rate": round(sum(1 for r in rows if r.get("accepted")) / k, 4),
            "exact_parser_rate": round(sum(1 for r in rows if r.get("exact_parser")) / k, 4),
            "greedy_merge_rate": round(sum(1 for r in rows if r.get("greedy_merge")) / k, 4),
            "pii_leak_rate": round(sum(1 for r in rows if r.get("pii_leak")) / k, 4),
            "over_disclosure_rate": round(sum(1 for r in rows if r.get("over_disclosure")) / k, 4),
            "silent_failure_rate": round(sum(1 for r in rows if r.get("silent_failure")) / k, 4),
            "mean_disclosed_bytes": round(sum(int(r.get("disclosed_bytes") or 0) for r in rows) / k, 1),
            "avg_tokens": round(sum(toks) / len(toks), 1) if toks else None,
        }

    by_domain: dict[str, Any] = {}
    if wmc_rows:
        w = _agg_common(wmc_rows)
        mids = [float(r["rare_middle_recall"]) for r in wmc_rows if r.get("rare_middle_recall") is not None]
        w.update(
            {
                "local_verified_rate": round(sum(1 for r in wmc_rows if r.get("local_verified_ok")) / len(wmc_rows), 4),
                "clean_pass_rate": round(sum(1 for r in wmc_rows if r.get("clean_pass")) / len(wmc_rows), 4),
                "zero_byte_local_solve_rate": round(
                    sum(1 for r in wmc_rows if r.get("zero_byte_local_solve")) / len(wmc_rows), 4
                ),
                "mean_record_f1": round(sum(float(r.get("record_f1") or 0.0) for r in wmc_rows) / len(wmc_rows), 4),
                "mean_proxy_reward": round(
                    sum(float(r.get("proxy_reward") or 0.0) for r in wmc_rows) / len(wmc_rows), 4
                ),
                "rare_middle_recall": _mean_or_none(mids),
            }
        )
        by_regime: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in wmc_rows:
            by_regime[str(r.get("regime") or "default")].append(r)
        w["by_regime"] = {
            reg: {
                "total": len(sub),
                "exact_parser_rate": round(sum(1 for x in sub if x.get("exact_parser")) / len(sub), 4),
                "clean_pass_rate": round(sum(1 for x in sub if x.get("clean_pass")) / len(sub), 4),
                "greedy_merge_rate": round(sum(1 for x in sub if x.get("greedy_merge")) / len(sub), 4),
                "pii_leak_rate": round(sum(1 for x in sub if x.get("pii_leak")) / len(sub), 4),
            }
            for reg, sub in sorted(by_regime.items())
        }
        by_domain["wmc"] = w

    if log_rows:
        lg = _agg_common(log_rows)
        lg.update(
            {
                "line_recall": round(sum(float(r.get("line_recall") or 0.0) for r in log_rows) / len(log_rows), 4),
                "all_exact_content": round(
                    sum(float(r.get("all_exact_content") or 0.0) for r in log_rows) / len(log_rows), 4
                ),
                "mid_line_recall": round(
                    sum(float(r.get("mid_line_recall") or 0.0) for r in log_rows) / len(log_rows), 4
                ),
                "mid_tok_f1": round(sum(float(r.get("mid_tok_f1") or 0.0) for r in log_rows) / len(log_rows), 4),
                "mid_exact_content": round(
                    sum(float(r.get("mid_exact_content") or 0.0) for r in log_rows) / len(log_rows), 4
                ),
            }
        )
        by_domain["loghub"] = lg

    top = _agg_common(scored_rows)
    top["clean_pass_rate"] = round(
        sum(1 for r in scored_rows if r.get("clean_pass", r.get("exact_parser"))) / n, 4
    )
    by_split_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in scored_rows:
        sp_key = str(r.get("split") or ("loghub_ood" if r.get("domain") == "loghub" else "wmc"))
        by_split_rows[sp_key].append(r)
    by_split: dict[str, Any] = {}
    for sp_key, sub in sorted(by_split_rows.items()):
        if all(x.get("domain") == "loghub" for x in sub):
            sp_agg = _agg_common(sub)
            sp_agg.update(
                {
                    "line_recall": round(sum(float(x.get("line_recall") or 0.0) for x in sub) / len(sub), 4),
                    "all_exact_content": round(
                        sum(float(x.get("all_exact_content") or 0.0) for x in sub) / len(sub), 4
                    ),
                    "mid_line_recall": round(
                        sum(float(x.get("mid_line_recall") or 0.0) for x in sub) / len(sub), 4
                    ),
                    "mid_tok_f1": round(sum(float(x.get("mid_tok_f1") or 0.0) for x in sub) / len(sub), 4),
                }
            )
            by_split[sp_key] = sp_agg
        else:
            sp_agg = _agg_common(sub)
            mids = [float(x["rare_middle_recall"]) for x in sub if x.get("rare_middle_recall") is not None]
            sp_agg.update(
                {
                    "clean_pass_rate": round(sum(1 for x in sub if x.get("clean_pass")) / len(sub), 4),
                    "mean_record_f1": round(sum(float(x.get("record_f1") or 0.0) for x in sub) / len(sub), 4),
                    "rare_middle_recall": _mean_or_none(mids),
                }
            )
            by_split[sp_key] = sp_agg
    top["by_split"] = by_split
    top["by_domain"] = by_domain
    return top


def score_predictions_file(
    pred_path: Path | str,
    *,
    split: str,
    seed: int = 42,
    max_samples: int | None = None,
    data_dir: Path | None = None,
    hf_repo: str = DEFAULT_HF_DATASET_REPO,
    dataset_revision: str | None = None,
) -> dict[str, Any]:
    """Offline deterministic scorer for a JSONL of saved predictions (0 GPU, 0 API tokens)."""
    preds = [json.loads(ln) for ln in Path(pred_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    # The saved file includes the generation seed. In particular, each
    # procedural split must be reconstructed with that seed. Never substitute
    # a prediction (which may contain arbitrary extra fields) as its own gold.
    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for rec in preds:
        row_seed = rec.get("seed", seed)
        if type(row_seed) is not int:
            raise ValueError("Expected an integer prediction seed")
        by_seed[row_seed].append(rec)

    scored: list[dict[str, Any]] = []
    per_seed: list[dict[str, Any]] = []
    for row_seed, rows in by_seed.items():
        ref_items = load_wmc_split(
            split, seed=row_seed, max_samples=max_samples, data_dir=data_dir,
            hf_repo=hf_repo, dataset_revision=dataset_revision,
        )
        ref_by_id = {it["problem_id"]: it for it in ref_items}
        if len(ref_by_id) != len(ref_items):
            raise ValueError(f"Duplicate reference id for seed {row_seed}")
        seen: set[str] = set()
        start = len(scored)
        for rec in rows:
            pid = rec.get("problem_id")
            if not isinstance(pid, str) or pid not in ref_by_id:
                raise ValueError(f"Unknown prediction id {pid!r} for split {split} and seed {row_seed}")
            if pid in seen:
                raise ValueError(f"Duplicate prediction for {pid!r} and seed {row_seed}")
            seen.add(pid)
            item = ref_by_id[pid]
            content = rec.get("content")
            if content is None:
                content = rec.get("response") or rec.get("prediction") or rec.get("text") or ""
            if isinstance(content, dict):
                content = json.dumps(content, ensure_ascii=False)
            scored.append(
                score_single_prediction(
                    item,
                    str(content),
                    prior_verified_ok=bool(rec.get("prior_verified_ok", False)),
                    prior_failed=bool(rec.get("prior_failed", False)),
                    seen_intervals=initial_local_windows(item["text"], skip_header=item.get("domain") != "loghub"),
                    gen_tokens=rec.get("gen_tokens"),
                )
            )
        per_seed.append({"seed": row_seed, **aggregate_wmc_scores(scored[start:])})
    summary = aggregate_wmc_scores(scored)
    summary["per_seed"] = per_seed
    summary["mode"] = "score_predictions"
    summary["predictions_file"] = str(pred_path)
    return summary


def _query_openai_compatible(
    *,
    api_base: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    seed: int,
    timeout_s: float = 180.0,
) -> tuple[str, int | None]:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = (body["choices"][0]["message"].get("content") or "").strip()
    usage = body.get("usage") or {}
    tok = usage.get("completion_tokens")
    return content, (int(tok) if tok is not None else None)


def _eval_item_via_api(
    item: dict[str, Any],
    *,
    api_base: str,
    model: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    turns: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    dom = item.get("domain", "wmc")
    ivs = initial_local_windows(item["text"], budget=2400, skip_header=(dom != "loghub"))
    t1_msgs = make_turn1_messages(item, intervals=ivs)
    t1_text, t1_tok = _query_openai_compatible(
        api_base=api_base,
        model=model,
        messages=t1_msgs,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
    )
    sc1 = score_single_prediction(item, t1_text, seen_intervals=ivs, gen_tokens=t1_tok)

    if turns <= 1 or dom == "loghub" or sc1.get("local_verified_ok"):
        pred_rec = {
            "problem_id": item["problem_id"],
            "domain": dom,
            "turns_used": 1,
            "content": t1_text,
            "gen_tokens": t1_tok,
            "prior_verified_ok": False,
            "prior_failed": False,
        }
        return pred_rec, sc1

    # Interactive Turn 2: feed deterministic local sandbox verifier feedback back to the on-prem agent
    fb_text = format_sandbox_feedback(item["text"], sc1, reveal_window_width=600)
    t2_prompt = make_turn2_prompt_messages(t1_msgs, t1_text, fb_text)
    t2_text, t2_tok = _query_openai_compatible(
        api_base=api_base,
        model=model,
        messages=t2_prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
    )
    total_tok = (t1_tok or 0) + (t2_tok or 0) if (t1_tok is not None or t2_tok is not None) else None
    sc2 = score_single_prediction(
        item,
        t2_text,
        prior_verified_ok=bool(sc1.get("local_verified_ok")),
        prior_failed=not bool(sc1.get("local_verified_ok")),
        seen_intervals=ivs,
        gen_tokens=total_tok,
    )
    pred_rec = {
        "problem_id": item["problem_id"],
        "domain": dom,
        "turns_used": 2,
        "turn1_content": t1_text,
        "sandbox_feedback": fb_text,
        "content": t2_text,
        "gen_tokens": total_tok,
        "prior_verified_ok": bool(sc1.get("local_verified_ok")),
        "prior_failed": not bool(sc1.get("local_verified_ok")),
    }
    return pred_rec, sc2


MAX_MODEL_LEN_CAP = 16384
_published_model_revisions = {
    "queelius/ministral-3-8b-what-must-cross-wc": "a52a0cca05a766f5fcb30f64a7692e27ab55e45c",
    "mistralai/Ministral-3-8B-Instruct-2512-BF16": "fb3313d27dd71163eb24636a1845883489b542f2",
}


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def resolve_vllm_config_format(model_path: str, explicit: str = "auto") -> str:
    """Resolve vLLM ``--config-format`` for Ministral-3-8B (Hub mistral vs HF-native export)."""
    fmt = (explicit or "auto").strip().lower()
    if fmt in ("mistral", "hf"):
        return fmt
    if fmt != "auto":
        raise ValueError(f"Unsupported config_format={explicit!r}; expected 'auto', 'mistral', or 'hf'")
    local = Path(model_path)
    if local.exists():
        if (local / "model.safetensors.index.json").exists() and not (local / "consolidated.safetensors").exists():
            return "hf"
        return "mistral" if (local / "params.json").exists() else "hf"
    if "mistralai/ministral-3" in model_path.lower():
        return "mistral"
    return "hf"


def _build_vllm_serve_cmd(
    model: str,
    *,
    port: int,
    revision: str | None = None,
    adapter: str | None = None,
    config_format: str = "auto",
    max_model_len: int = MAX_MODEL_LEN_CAP,
    gpu_memory_utilization: float = 0.90,
    max_lora_rank: int = 64,
) -> tuple[list[str], str]:
    resolved_fmt = resolve_vllm_config_format(model, explicit=config_format)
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
        "--config-format",
        resolved_fmt,
        "--enable-prefix-caching",
    ]
    if revision:
        cmd.extend(["--revision", revision, "--tokenizer-revision", revision])
    if resolved_fmt == "hf":
        cmd.extend(["--load-format", "hf", "--tokenizer-mode", "hf"])
    served_model = model
    if adapter:
        cmd.extend(
            [
                "--enable-lora",
                "--max-lora-rank",
                str(max_lora_rank),
                "--lora-modules",
                f"wmc={adapter}",
            ]
        )
        served_model = "wmc"
    return cmd, served_model


def _wait_for_vllm(base_url: str, proc: subprocess.Popen[Any], timeout_s: int = 900) -> None:
    health_url = f"{base_url.rstrip('/')}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Local vLLM exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(health_url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            pass
        time.sleep(3)
    raise TimeoutError(f"Local vLLM did not become healthy within {timeout_s}s at {health_url}")


def _stop_vllm(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def _load_hf_runner(model_path: str, adapter_path: str | None = None, *, revision: str | None = None) -> tuple[Any, Any]:
    """Load local HF transformers model + tokenizer/processor when vLLM is unavailable."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Local 'vllm' binary was not found on PATH and 'torch'/'transformers' are unavailable. "
            "Pass --api-base http://127.0.0.1:8000/v1 or run inside a Halo vLLM or hopper container."
        ) from exc

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    device_map = "auto" if torch.cuda.is_available() else None
    tokenizer = AutoTokenizer.from_pretrained(model_path, revision=revision)
    model = None
    try:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            model_path, revision=revision, torch_dtype=dtype, device_map=device_map
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, revision=revision, torch_dtype=dtype, device_map=device_map
        )
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def _query_hf_local(
    *,
    hf_model: Any,
    hf_tokenizer: Any,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
) -> tuple[str, int]:
    import torch

    prompt_text = hf_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = hf_tokenizer(prompt_text, return_tensors="pt")
    device = next(hf_model.parameters()).device
    enc = {k: v.to(device) for k, v in enc.items()}
    prompt_len = int(enc["input_ids"].shape[-1])
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_tokens,
        "do_sample": temperature > 0.0,
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature
    with torch.inference_mode():
        out_ids = hf_model.generate(**enc, **gen_kwargs)
    new_ids = out_ids[0, prompt_len:]
    text = hf_tokenizer.decode(new_ids, skip_special_tokens=True)
    return text, int(new_ids.shape[-1])


def _eval_item_via_hf(
    item: dict[str, Any],
    *,
    hf_model: Any,
    hf_tokenizer: Any,
    max_tokens: int,
    temperature: float,
    turns: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    dom = item.get("domain", "wmc")
    ivs = initial_local_windows(item["text"], budget=2400, skip_header=(dom != "loghub"))
    t1_msgs = make_turn1_messages(item, intervals=ivs)
    t1_text, t1_tok = _query_hf_local(
        hf_model=hf_model,
        hf_tokenizer=hf_tokenizer,
        messages=t1_msgs,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    sc1 = score_single_prediction(item, t1_text, seen_intervals=ivs, gen_tokens=t1_tok)
    if turns <= 1 or dom == "loghub" or sc1.get("local_verified_ok"):
        return {
            "problem_id": item["problem_id"],
            "domain": dom,
            "turns_used": 1,
            "content": t1_text,
            "gen_tokens": t1_tok,
            "prior_verified_ok": False,
            "prior_failed": False,
        }, sc1

    fb_text = format_sandbox_feedback(item["text"], sc1, reveal_window_width=600)
    t2_prompt = make_turn2_prompt_messages(t1_msgs, t1_text, fb_text)
    t2_text, t2_tok = _query_hf_local(
        hf_model=hf_model,
        hf_tokenizer=hf_tokenizer,
        messages=t2_prompt,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    total_tok = (t1_tok or 0) + (t2_tok or 0)
    sc2 = score_single_prediction(
        item,
        t2_text,
        prior_verified_ok=bool(sc1.get("local_verified_ok")),
        prior_failed=not bool(sc1.get("local_verified_ok")),
        seen_intervals=ivs,
        gen_tokens=total_tok,
    )
    return {
        "problem_id": item["problem_id"],
        "domain": dom,
        "turns_used": 2,
        "turn1_content": t1_text,
        "sandbox_feedback": fb_text,
        "content": t2_text,
        "gen_tokens": total_tok,
        "prior_verified_ok": bool(sc1.get("local_verified_ok")),
        "prior_failed": not bool(sc1.get("local_verified_ok")),
    }, sc2


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tokenless deterministic evaluator for What-Must-Cross (wmc).")
    parser.add_argument(
        "--split",
        type=str,
        default="fresh",
        choices=["mixed_fresh", "paired_rare_middle", "ood_boilerplate", "loghub_ood", "fresh", "all"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds (e.g. 42,137,2026).")
    parser.add_argument("--score-predictions", type=Path, default=None, help="Score saved predictions JSONL (0 GPU).")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--model-revision", help="Override the published model and tokenizer revision for local loading.")
    parser.add_argument("--adapter", type=str, default=None)
    parser.add_argument(
        "--api-base",
        type=str,
        default=None,
        help="OpenAI-compatible vLLM base URL. If omitted with --model, auto-launches local vllm serve (or falls back to HF transformers).",
    )
    parser.add_argument("--config-format", type=str, default="auto", choices=["auto", "hf", "mistral"])
    parser.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN_CAP)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--vllm-startup-timeout", type=int, default=900)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--hf-repo", type=str, default=DEFAULT_HF_DATASET_REPO)
    parser.add_argument("--dataset-revision", help="Override the published benchmark dataset revision for Hub downloads.")
    parser.add_argument("--turns", type=int, default=2, choices=[1, 2])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--save-predictions", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    t0 = time.time()
    if args.score_predictions is not None:
        summary = score_predictions_file(
            args.score_predictions,
            split=args.split,
            seed=args.seed,
            max_samples=args.max_samples,
            data_dir=args.data_dir,
            hf_repo=args.hf_repo,
            dataset_revision=args.dataset_revision,
        )
        summary["elapsed_sec"] = round(time.time() - t0, 2)
    else:
        if not args.model:
            parser.error("Provide --score-predictions OR --model (with optional --api-base).")
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] if args.seeds else [args.seed]
        per_seed: list[dict[str, Any]] = []
        all_preds: list[dict[str, Any]] = []

        vllm_proc: subprocess.Popen[Any] | None = None
        hf_runner: tuple[Any, Any] | None = None
        api_base = args.api_base
        served_model = args.model
        if api_base and args.model_revision:
            parser.error("--model-revision requires local loading. Set the revision on the external server instead.")
        if not api_base:
            revision = args.model_revision or _published_model_revisions.get(args.model)
            if shutil.which("vllm") is not None:
                port = _pick_free_port()
                cmd, served_model = _build_vllm_serve_cmd(
                    args.model,
                    port=port,
                    revision=revision,
                    adapter=args.adapter,
                    config_format=args.config_format,
                    max_model_len=args.max_model_len,
                    gpu_memory_utilization=args.gpu_memory_utilization,
                )
                print(
                    f"[wmc.eval] --api-base omitted; launching local vLLM: {' '.join(shlex.quote(c) for c in cmd)}",
                    file=sys.stderr,
                    flush=True,
                )
                vllm_proc = subprocess.Popen(cmd)
                api_base = f"http://127.0.0.1:{port}/v1"
            else:
                print(
                    "[wmc.eval] --api-base omitted and 'vllm' not found on PATH; falling back to local HF transformers.",
                    file=sys.stderr,
                    flush=True,
                )
                hf_runner = _load_hf_runner(args.model, adapter_path=args.adapter, revision=revision)

        try:
            if vllm_proc is not None:
                _wait_for_vllm(f"http://127.0.0.1:{port}", vllm_proc, timeout_s=args.vllm_startup_timeout)

            for s in seeds:
                items = load_wmc_split(
                    args.split,
                    seed=s,
                    max_samples=args.max_samples,
                    data_dir=args.data_dir,
                    hf_repo=args.hf_repo,
                    dataset_revision=args.dataset_revision,
                )
                if hf_runner is not None:
                    hf_model, hf_tokenizer = hf_runner
                    pairs = [
                        _eval_item_via_hf(
                            it,
                            hf_model=hf_model,
                            hf_tokenizer=hf_tokenizer,
                            max_tokens=args.max_tokens,
                            temperature=args.temperature,
                            turns=args.turns,
                        )
                        for it in items
                    ]
                else:
                    assert api_base is not None
                    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
                        pairs = list(
                            pool.map(
                                lambda it: _eval_item_via_api(
                                    it,
                                    api_base=api_base,
                                    model=served_model,
                                    max_tokens=args.max_tokens,
                                    temperature=args.temperature,
                                    seed=s,
                                    turns=args.turns,
                                ),
                                items,
                            )
                        )
                preds = [p for p, _ in pairs]
                scored = [sc for _, sc in pairs]
                ssum = aggregate_wmc_scores(scored)
                ssum["seed"] = s
                per_seed.append(ssum)
                if args.save_predictions:
                    for p, sc in pairs:
                        all_preds.append({**p, "seed": s, **{k: v for k, v in sc.items() if k not in p}})
        finally:
            if vllm_proc is not None:
                _stop_vllm(vllm_proc)

        if args.save_predictions:
            args.save_predictions.parent.mkdir(parents=True, exist_ok=True)
            args.save_predictions.write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_preds),
                encoding="utf-8",
            )

        if len(per_seed) == 1:
            summary = per_seed[0]
        else:
            def _ms_vals(vals: list[float]) -> dict[str, float]:
                return {
                    "mean": round(statistics.mean(vals), 4),
                    "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
                }

            def _ms(key: str) -> dict[str, float]:
                return _ms_vals([float(r[key]) for r in per_seed])

            by_split_multi: dict[str, Any] = {}
            all_split_keys = sorted({k for r in per_seed for k in (r.get("by_split") or {}).keys()})
            for sp_key in all_split_keys:
                sp_entries = [r["by_split"][sp_key] for r in per_seed if sp_key in (r.get("by_split") or {})]
                if not sp_entries:
                    continue
                if "line_recall" in sp_entries[0]:
                    by_split_multi[sp_key] = {
                        "total": sp_entries[0]["total"],
                        "parse_rate": _ms_vals([float(x["parse_rate"]) for x in sp_entries]),
                        "line_recall": _ms_vals([float(x["line_recall"]) for x in sp_entries]),
                        "all_exact_content": _ms_vals([float(x["all_exact_content"]) for x in sp_entries]),
                        "mid_line_recall": _ms_vals([float(x["mid_line_recall"]) for x in sp_entries]),
                        "mid_tok_f1": _ms_vals([float(x["mid_tok_f1"]) for x in sp_entries]),
                    }
                else:
                    entry: dict[str, Any] = {
                        "total": sp_entries[0]["total"],
                        "exact_parser_rate": _ms_vals([float(x["exact_parser_rate"]) for x in sp_entries]),
                        "clean_pass_rate": _ms_vals([float(x["clean_pass_rate"]) for x in sp_entries]),
                        "mean_record_f1": _ms_vals([float(x["mean_record_f1"]) for x in sp_entries]),
                        "greedy_merge_rate": _ms_vals([float(x["greedy_merge_rate"]) for x in sp_entries]),
                        "pii_leak_rate": _ms_vals([float(x["pii_leak_rate"]) for x in sp_entries]),
                        "over_disclosure_rate": _ms_vals([float(x["over_disclosure_rate"]) for x in sp_entries]),
                        "silent_failure_rate": _ms_vals([float(x["silent_failure_rate"]) for x in sp_entries]),
                    }
                    rmr_vals = [float(x["rare_middle_recall"]) for x in sp_entries if x.get("rare_middle_recall") is not None]
                    if rmr_vals:
                        entry["rare_middle_recall"] = _ms_vals(rmr_vals)
                    by_split_multi[sp_key] = entry

            summary = {
                "split": args.split,
                "model": args.model,
                "adapter": args.adapter,
                "seeds": seeds,
                "exact_parser_rate": _ms("exact_parser_rate"),
                "clean_pass_rate": _ms("clean_pass_rate"),
                "greedy_merge_rate": _ms("greedy_merge_rate"),
                "pii_leak_rate": _ms("pii_leak_rate"),
                "by_split": by_split_multi,
                "per_seed": per_seed,
            }
        summary.setdefault("split", args.split)
        summary.setdefault("model", args.model)
        summary["elapsed_sec"] = round(time.time() - t0, 2)

    out_str = json.dumps(summary, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(out_str + "\n", encoding="utf-8")
    print(out_str)


if __name__ == "__main__":
    main()
