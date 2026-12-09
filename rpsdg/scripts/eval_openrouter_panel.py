"""Reproducible OpenRouter frontier benchmark panel evaluator for Self-RPSDG.

Evaluates reference frontier models via OpenRouter on the EXACT SAME deterministic
splits, system/user prompts, and exact symbolic/Boolean verifiers used for
Muse-Glimmer-30B (`142` OOD integrals + `150` coupled circuit diagnosis triplets,
`seed=42`, `max_tokens=1600`).

Secrets hygiene:
  - Reads `OPENROUTER_API_KEY` from the environment (or an explicit `--env-file`).
  - Never prints, logs, or writes API keys or secret values to disk.

Budget hygiene:
  - Queries `GET https://openrouter.ai/api/v1/key` before and after execution to
    record OpenRouter's authoritative USD spend delta.
  - Enforces a thread-safe `--budget-cap-usd` ceiling on cumulative panel spend.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Support running either as `python rpsdg/scripts/eval_openrouter_panel.py` or `-m`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from rpsdg.eval import aggregate_scores, load_eval_split, score_single_item
from rpsdg.prompts import DEFAULT_REASONING_EFFORT, infer_domain, make_inference_messages

OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
DEFAULT_MODELS = [
    "anthropic/claude-sonnet-4.6@none",
    "openai/gpt-5.4-mini@low",
    "deepseek/deepseek-v3.2@none",
]


def _parse_model_spec(spec: str, default_effort: str | None) -> tuple[str, str | None]:
    """Parse 'model_id' or 'model_id@effort' (where effort='none' disables reasoning param)."""
    if "@" in spec:
        mid, eff = spec.rsplit("@", 1)
        eff_clean = eff.strip().lower()
        return mid.strip(), (None if eff_clean in ("", "none", "off") else eff_clean)
    return spec.strip(), default_effort


def _load_api_key(env_file: Path | None = None) -> str:
    """Silently load OPENROUTER_API_KEY from env or a .env file without ever echoing it."""
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    if env_file is not None and env_file.is_file():
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "OPENROUTER_API_KEY":
                val = v.strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                    val = val[1:-1]
                if val:
                    return val
    raise RuntimeError(
        "OPENROUTER_API_KEY not found in environment or --env-file. "
        "Export OPENROUTER_API_KEY or pass --env-file /path/to/.env."
    )


def _slugify(model_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "__", model_id).strip("_")


def fetch_key_status(api_key: str, timeout_s: float = 20.0) -> dict[str, Any]:
    """Query GET /api/v1/key (zero spend) for authoritative usage and remaining balance."""
    req = urllib.request.Request(
        f"{OPENROUTER_API_BASE}/key",
        headers={
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "halo-rpsdg-openrouter-panel/1.0",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    data = body.get("data", body)
    # Only retain safe numeric/boolean metadata (never label/key fragments)
    return {
        "usage": float(data.get("usage") or 0.0),
        "usage_daily": float(data.get("usage_daily") or 0.0),
        "limit": float(data["limit"]) if data.get("limit") is not None else None,
        "limit_remaining": float(data["limit_remaining"]) if data.get("limit_remaining") is not None else None,
        "is_free_tier": bool(data.get("is_free_tier", False)),
    }


def fetch_model_catalog(timeout_s: float = 30.0) -> dict[str, dict[str, Any]]:
    """Fetch public OpenRouter model metadata & pricing ($0, unauthenticated)."""
    req = urllib.request.Request(
        f"{OPENROUTER_API_BASE}/models",
        headers={"User-Agent": "halo-rpsdg-openrouter-panel/1.0"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    catalog: dict[str, dict[str, Any]] = {}
    for m in body.get("data", []):
        mid = m.get("id")
        if not mid:
            continue
        p = m.get("pricing") or {}
        try:
            prompt_per_tok = max(0.0, float(p.get("prompt") or 0.0))
            completion_per_tok = max(0.0, float(p.get("completion") or 0.0))
        except (TypeError, ValueError):
            prompt_per_tok, completion_per_tok = 0.0, 0.0
        catalog[mid] = {
            "id": mid,
            "name": m.get("name", mid),
            "context_length": m.get("context_length"),
            "prompt_per_tok": prompt_per_tok,
            "completion_per_tok": completion_per_tok,
            "supported_parameters": list(m.get("supported_parameters") or []),
        }
    return catalog


def select_eval_items(
    *,
    seed: int = 42,
    pilot: bool = False,
    max_calc: int | None = None,
    max_circuits: int | None = None,
) -> list[dict[str, Any]]:
    """Load exact locked eval items (`142` OOD integrals + `150` circuits_test) or a 10-item pilot."""
    calc_items = load_eval_split("ood_integrals", seed=seed)
    circ_items = load_eval_split("circuits_test", seed=seed)

    if pilot:
        # Stratified 5 calculus (1 medium, 2 hard, 2 competition) + 5 circuits (1 full triplet + 2 items)
        by_diff: dict[str, list[dict[str, Any]]] = {"medium": [], "hard": [], "competition": []}
        for it in calc_items:
            d = str(it.get("difficulty") or "hard")
            by_diff.setdefault(d, []).append(it)
        chosen_calc = (
            by_diff.get("medium", [])[:1]
            + by_diff.get("hard", [])[:2]
            + by_diff.get("competition", [])[:2]
        )
        if len(chosen_calc) < 5:
            seen = {x["problem_id"] for x in chosen_calc}
            for it in calc_items:
                if it["problem_id"] not in seen:
                    chosen_calc.append(it)
                    if len(chosen_calc) == 5:
                        break
        chosen_circ = circ_items[:5]
        return chosen_calc + chosen_circ

    if max_calc is not None:
        calc_items = calc_items[:max_calc]
    if max_circuits is not None:
        circ_items = circ_items[:max_circuits]
    return calc_items + circ_items


def _extract_reasoning_text(msg: dict[str, Any]) -> str:
    """Extract OpenRouter reasoning text from `reasoning`, `reasoning_content`, or `reasoning_details`."""
    direct = msg.get("reasoning_content") or msg.get("reasoning")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    details = msg.get("reasoning_details")
    if isinstance(details, list):
        parts: list[str] = []
        for entry in details:
            if not isinstance(entry, dict):
                continue
            txt = entry.get("text") or entry.get("summary")
            if isinstance(txt, str) and txt.strip():
                parts.append(txt.strip())
        if parts:
            return "\n".join(parts)
    return ""


class _RatePacer:
    """Thread-safe monotonic request pacer enforcing at most `rpm` requests/minute."""

    def __init__(self, rpm: float | None) -> None:
        self._interval = (60.0 / rpm) if (rpm is not None and rpm > 0) else 0.0
        self._lock = threading.Lock()
        self._next_time = 0.0

    def acquire(self) -> None:
        if self._interval <= 0.0:
            return
        with self._lock:
            now = time.monotonic()
            wait = self._next_time - now
            if wait > 0.0:
                self._next_time += self._interval
            else:
                self._next_time = now + self._interval
                wait = 0.0
        if wait > 0.0:
            time.sleep(wait)


def call_openrouter_chat(
    *,
    api_key: str,
    model_id: str,
    model_meta: dict[str, Any],
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    seed: int,
    reasoning_effort: str | None,
    pacer: _RatePacer | None = None,
    timeout_s: float = 180.0,
    max_retries: int = 6,
) -> dict[str, Any]:
    """Execute one OpenRouter chat completion with retry/backoff and exact cost tracking."""
    supported = set(model_meta.get("supported_parameters") or [])
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "usage": {"include": True},
    }
    if reasoning_effort and ("reasoning" in supported or "reasoning_effort" in supported):
        if "reasoning" in supported:
            payload["reasoning"] = {"effort": reasoning_effort}
        else:
            payload["reasoning_effort"] = reasoning_effort
    # Anthropic extended thinking forbids explicit temperature != 1.0
    if "temperature" in supported and not (
        model_id.startswith("anthropic/") and ("reasoning" in payload or "reasoning_effort" in payload)
    ):
        payload["temperature"] = temperature
    if "seed" in supported:
        payload["seed"] = seed

    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/queelius/halo",
        "X-Title": "Self-RPSDG Halo Frontier Panel",
        "User-Agent": "halo-rpsdg-openrouter-panel/1.0",
    }

    last_err: Exception | None = None
    for attempt in range(max_retries):
        if pacer is not None:
            pacer.acquire()
        t0 = time.time()
        try:
            req = urllib.request.Request(
                f"{OPENROUTER_API_BASE}/chat/completions",
                data=data,
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            latency_s = round(time.time() - t0, 3)

            if "error" in body and body["error"]:
                err_obj = body["error"]
                code = err_obj.get("code") if isinstance(err_obj, dict) else None
                msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
                if code == 429 and attempt + 1 < max_retries:
                    time.sleep(min(65.0, 15.0 * (attempt + 1)))
                    continue
                if code in (500, 502, 503, 504) and attempt + 1 < max_retries:
                    time.sleep(min(25.0, 2.0 ** (attempt + 1)))
                    continue
                raise RuntimeError(f"OpenRouter API error ({code}): {msg}")

            choices = body.get("choices") or []
            if not choices:
                raise RuntimeError("OpenRouter returned empty choices list")
            choice = choices[0]
            msg = choice.get("message") or {}
            content = msg.get("content") or ""
            if isinstance(content, list):
                content = "\n".join(
                    str(part.get("text", "")) for part in content if isinstance(part, dict)
                )
            reasoning = _extract_reasoning_text(msg)
            finish_reason = choice.get("finish_reason")

            usage = body.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            comp_details = usage.get("completion_tokens_details") or {}
            reasoning_tokens = (
                int(comp_details["reasoning_tokens"])
                if comp_details.get("reasoning_tokens") is not None
                else None
            )

            raw_cost = usage.get("cost")
            if raw_cost is not None:
                cost_usd = float(raw_cost)
            else:
                cost_usd = (
                    prompt_tokens * float(model_meta.get("prompt_per_tok", 0.0))
                    + completion_tokens * float(model_meta.get("completion_per_tok", 0.0))
                )

            return {
                "content": str(content),
                "reasoning_content": reasoning,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "reasoning_tokens": reasoning_tokens,
                "cost_usd": round(cost_usd, 6),
                "latency_s": latency_s,
                "finish_reason": finish_reason,
                "provider": body.get("provider"),
                "generation_id": body.get("id"),
                "error": None,
            }
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {e.code}: {err_body}")
            if e.code == 429 and attempt + 1 < max_retries:
                time.sleep(min(65.0, 15.0 * (attempt + 1)))
                continue
            if e.code in (408, 500, 502, 503, 504) and attempt + 1 < max_retries:
                time.sleep(min(25.0, 2.0 ** (attempt + 1)))
                continue
            break
        except Exception as e:
            last_err = e
            if attempt + 1 < max_retries:
                time.sleep(min(15.0, 1.5 ** (attempt + 1)))
                continue
            break

    return {
        "content": "",
        "reasoning_content": "",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": None,
        "cost_usd": 0.0,
        "latency_s": 0.0,
        "finish_reason": "error",
        "provider": None,
        "generation_id": None,
        "error": str(last_err),
    }


def evaluate_model(
    *,
    api_key: str,
    model_id: str,
    model_meta: dict[str, Any],
    items: list[dict[str, Any]],
    out_dir: Path,
    max_tokens: int,
    temperature: float,
    seed: int,
    reasoning_effort: str | None,
    concurrency: int,
    rpm_limit: float | None,
    budget_cap_usd: float,
    spent_box: dict[str, float],
    budget_lock: threading.Lock,
    resume: bool = True,
) -> dict[str, Any]:
    """Run one model across all items with incremental JSONL persistence and budget guard."""
    slug = _slugify(model_id)
    pred_path = out_dir / f"{slug}_predictions.jsonl"
    summary_path = out_dir / f"{slug}_summary.json"
    pacer = _RatePacer(rpm_limit)

    existing: dict[str, dict[str, Any]] = {}
    if resume and pred_path.is_file():
        for ln in pred_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            # Re-run failed/error entries cleanly on resume
            if rec.get("problem_id") and not rec.get("error"):
                existing[rec["problem_id"]] = rec

    todo = [it for it in items if it["problem_id"] not in existing]
    results_by_id: dict[str, dict[str, Any]] = dict(existing)
    aborted_budget = False
    write_lock = threading.Lock()
    t0 = time.time()

    def _run_one(item: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal aborted_budget
        with budget_lock:
            if spent_box["usd"] >= budget_cap_usd:
                aborted_budget = True
                return None

        msgs = make_inference_messages(item)
        resp = call_openrouter_chat(
            api_key=api_key,
            model_id=model_id,
            model_meta=model_meta,
            messages=msgs,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            reasoning_effort=reasoning_effort,
            pacer=pacer,
        )
        sc = score_single_item(
            item,
            content=resp["content"],
            reasoning_content=resp["reasoning_content"],
            gen_tokens=resp["completion_tokens"],
        )
        rec = {
            "problem_id": item["problem_id"],
            "model": model_id,
            "domain": infer_domain(item),
            "difficulty": item.get("difficulty"),
            "triplet_id": item.get("triplet_id"),
            "variant": item.get("variant"),
            "content": resp["content"],
            "reasoning_content": resp["reasoning_content"],
            "prompt_tokens": resp["prompt_tokens"],
            "completion_tokens": resp["completion_tokens"],
            "reasoning_tokens": resp["reasoning_tokens"],
            "gen_tokens": resp["completion_tokens"],
            "cost_usd": resp["cost_usd"],
            "latency_s": resp["latency_s"],
            "finish_reason": resp["finish_reason"],
            "provider": resp["provider"],
            "generation_id": resp["generation_id"],
            "error": resp["error"],
            "verified_ok": sc["ok"],
            "strict_ok": sc["strict_ok"],
            "parse_ok": sc["parse_ok"],
            "reason": sc["reason"],
            "hindsight_leak": sc["hindsight_leak"],
        }
        with budget_lock:
            spent_box["usd"] += float(resp["cost_usd"])
        with write_lock:
            results_by_id[item["problem_id"]] = rec
            with pred_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    if todo:
        out_dir.mkdir(parents=True, exist_ok=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            futs = [pool.submit(_run_one, it) for it in todo]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

    # Rewrite predictions cleanly in canonical item order (deduplicated)
    ordered_preds: list[dict[str, Any]] = []
    scored_rows: list[dict[str, Any]] = []
    for item in items:
        rec = results_by_id.get(item["problem_id"])
        if rec is None:
            continue
        ordered_preds.append(rec)
        scored_rows.append(
            score_single_item(
                item,
                content=rec["content"],
                reasoning_content=rec.get("reasoning_content", ""),
                gen_tokens=rec.get("completion_tokens"),
            )
        )

    pred_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered_preds),
        encoding="utf-8",
    )

    agg = aggregate_scores(scored_rows)
    total_cost = round(sum(float(r.get("cost_usd") or 0.0) for r in ordered_preds), 6)
    total_prompt_tok = sum(int(r.get("prompt_tokens") or 0) for r in ordered_preds)
    total_comp_tok = sum(int(r.get("completion_tokens") or 0) for r in ordered_preds)
    latencies = [float(r["latency_s"]) for r in ordered_preds if r.get("latency_s")]
    n_errors = sum(1 for r in ordered_preds if r.get("error"))
    n_empty = sum(1 for r in ordered_preds if not (r.get("content") or "").strip())

    # Separate clean per-split metrics (ood_integrals vs circuits_test)
    calc_scored = [r for r in scored_rows if r["domain"] == "calculus"]
    circ_scored = [r for r in scored_rows if r["domain"] == "circuits"]

    model_summary: dict[str, Any] = {
        "model": model_id,
        "slug": slug,
        "seed": seed,
        "max_tokens": max_tokens,
        "temperature": temperature if "temperature" in set(model_meta.get("supported_parameters") or []) else None,
        "reasoning_effort": reasoning_effort,
        "pricing_per_m": {
            "prompt": round(model_meta.get("prompt_per_tok", 0.0) * 1e6, 4),
            "completion": round(model_meta.get("completion_per_tok", 0.0) * 1e6, 4),
        },
        "n_requested": len(items),
        "n_completed": len(ordered_preds),
        "n_errors": n_errors,
        "n_empty_content": n_empty,
        "aborted_budget": aborted_budget,
        "total_prompt_tokens": total_prompt_tok,
        "total_completion_tokens": total_comp_tok,
        "reported_cost_usd": total_cost,
        "avg_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "elapsed_sec": round(time.time() - t0, 2),
        "overall": agg,
        "ood_integrals": aggregate_scores(calc_scored) if calc_scored else None,
        "circuits_test": aggregate_scores(circ_scored) if circ_scored else None,
        "predictions_file": str(pred_path),
    }
    summary_path.write_text(json.dumps(model_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return model_summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate frontier reference models via OpenRouter on Self-RPSDG.")
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(DEFAULT_MODELS),
        help="Comma-separated OpenRouter model IDs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write per-model predictions, summaries, and panel_summary.json.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional .env file containing OPENROUTER_API_KEY (used if env var not exported).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=1600)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default=DEFAULT_REASONING_EFFORT,
        help="OpenRouter reasoning effort (low, medium, high, or 'none' to omit).",
    )
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument(
        "--rpm-limit",
        type=float,
        default=18.0,
        help="Per-model requests/minute rate pacer (0 disables; default 18 fits new-account 20 RPM cap).",
    )
    parser.add_argument("--budget-cap-usd", type=float, default=9.50)
    parser.add_argument("--pilot", action="store_true", help="Run 10-item pilot (5 calc + 5 circuits per model).")
    parser.add_argument("--max-calc", type=int, default=None)
    parser.add_argument("--max-circuits", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true", help="Do not reuse existing prediction JSONLs.")
    args = parser.parse_args(argv)

    api_key = _load_api_key(args.env_file)
    default_effort = None if (args.reasoning_effort or "").lower() in ("", "none", "off") else args.reasoning_effort
    model_specs = [_parse_model_spec(m, default_effort) for m in args.models.split(",") if m.strip()]

    catalog = fetch_model_catalog()
    missing = [mid for mid, _ in model_specs if mid not in catalog]
    if missing:
        raise ValueError(f"Requested models not found in live OpenRouter catalog: {missing}")

    items = select_eval_items(
        seed=args.seed,
        pilot=args.pilot,
        max_calc=args.max_calc,
        max_circuits=args.max_circuits,
    )

    key_before = fetch_key_status(api_key)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    spent_box = {"usd": 0.0}
    budget_lock = threading.Lock()

    t_panel = time.time()
    model_summaries: list[dict[str, Any]] = []
    for mid, eff in model_specs:
        ms = evaluate_model(
            api_key=api_key,
            model_id=mid,
            model_meta=catalog[mid],
            items=items,
            out_dir=args.output_dir,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed=args.seed,
            reasoning_effort=eff,
            concurrency=args.concurrency,
            rpm_limit=args.rpm_limit if args.rpm_limit and args.rpm_limit > 0 else None,
            budget_cap_usd=args.budget_cap_usd,
            spent_box=spent_box,
            budget_lock=budget_lock,
            resume=not args.no_resume,
        )
        model_summaries.append(ms)
        # Re-sync running spend against authoritative OpenRouter key usage between models
        time.sleep(3.0)
        key_mid = fetch_key_status(api_key)
        delta_mid = max(0.0, key_mid["usage"] - key_before["usage"])
        with budget_lock:
            spent_box["usd"] = max(spent_box["usd"], delta_mid)

    # Allow OpenRouter's usage ledger a few seconds to settle before authoritative final check
    time.sleep(10.0)
    key_after = fetch_key_status(api_key)
    api_usage_delta = round(key_after["usage"] - key_before["usage"], 6)
    reported_sum = round(sum(float(m["reported_cost_usd"]) for m in model_summaries), 6)

    panel_summary = {
        "mode": "pilot_10" if args.pilot else "full_panel",
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "reasoning_effort": default_effort,
        "model_specs": [{"model": mid, "reasoning_effort": eff} for mid, eff in model_specs],
        "n_items_per_model": len(items),
        "budget_cap_usd": args.budget_cap_usd,
        "key_status_before": key_before,
        "key_status_after": key_after,
        "authoritative_api_spend_usd": api_usage_delta,
        "sum_reported_model_cost_usd": reported_sum,
        "elapsed_sec": round(time.time() - t_panel, 2),
        "models": model_summaries,
    }
    panel_path = args.output_dir / "panel_summary.json"
    panel_path.write_text(json.dumps(panel_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Compact console report (never prints secrets)
    compact = {
        "mode": panel_summary["mode"],
        "n_items_per_model": panel_summary["n_items_per_model"],
        "authoritative_api_spend_usd": api_usage_delta,
        "sum_reported_model_cost_usd": reported_sum,
        "key_usage_before": key_before["usage"],
        "key_usage_after": key_after["usage"],
        "key_limit_remaining": key_after["limit_remaining"],
        "models": [
            {
                "model": m["model"],
                "completed": f"{m['n_completed']}/{m['n_requested']}",
                "errors": m["n_errors"],
                "empty": m["n_empty_content"],
                "cost_usd": m["reported_cost_usd"],
                "ood_acc": (m["ood_integrals"] or {}).get("accuracy"),
                "ood_parse": (m["ood_integrals"] or {}).get("parse_rate"),
                "ood_tok": (m["ood_integrals"] or {}).get("avg_tokens"),
                "circ_verd": (m["circuits_test"] or {}).get("accuracy"),
                "circ_strict": (m["circuits_test"] or {}).get("strict_accuracy"),
                "circ_parse": (m["circuits_test"] or {}).get("parse_rate"),
                "circ_tok": (m["circuits_test"] or {}).get("avg_tokens"),
            }
            for m in model_summaries
        ],
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
