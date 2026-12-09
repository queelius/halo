#!/usr/bin/env python3
"""Generate verified 2-turn What-Must-Cross SFT traces via the Mistral API + 20% MIT UltraChat replay.

Design invariants:
- Loads ``MISTRAL_API_KEY`` from the environment (or silently from ``--env-file``); NEVER prints keys.
- Generates strictly disjoint procedural ``train`` archives via ``wmc.generator.generate_wmc_split``
  (zero overlap with ``grpo``, ``val``, ``fresh``, ``mixed_fresh``, ``paired_rare_middle``,
  ``ood_boilerplate``, or ``loghub_ood``).
- Runs a deterministic local sandbox verification loop:
    Turn 1 (local excerpts) -> sandbox verifier -> if Clean Pass keep 1-turn (or optional 2-turn
    KEEP_LOCAL confirmation); else feed gold-free local failure diagnostic -> Turn 2 repair ->
    keep ONLY verified Clean Pass trajectories (``exact_parser=True``, ``greedy_merge=False``,
    ``pii_leak=False``, ``over_disclosure=False``, ``silent_failure=False``).
- Blends ~20% MIT UltraChat general replay with explicit fixed ``system`` prompts (critical for
  ``Ministral-3-8B``'s ``chat_template.jinja`` which otherwise injects a date-stamped prompt) and
  zero empty assistant turns.
- Supports resumable raw-trace caching and an explicit ``--max-eur`` spend cap.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wmc import auditor as A
from wmc import generator as G
from wmc import prompts as P

MISTRAL_API_URL = "https://api.mistral.ai/v1/chat/completions"
DEFAULT_TEACHER_MODEL = "mistral-large-latest"
DEFAULT_REPLAY_SYSTEM_PROMPT = (
    "You are a helpful, accurate, and concise AI assistant. Follow user instructions carefully."
)

# Conservative EUR / 1M-token pricing estimates for budget guarding (actual billing tracked via Mistral dashboard).
MODEL_PRICE_EUR_PER_1M: dict[str, tuple[float, float]] = {
    "mistral-large-latest": (2.00, 6.00),
    "mistral-medium-latest": (0.40, 2.00),
    "codestral-latest": (0.30, 0.90),
    "devstral-medium-latest": (0.40, 2.00),
    "ministral-8b-latest": (0.10, 0.10),
}


def load_env_key_silently(env_var: str, env_file: str | None) -> str:
    """Read an API key from process env or an env file without ever printing or logging its value."""
    val = os.environ.get(env_var, "").strip()
    if val:
        return val
    if env_file:
        path = Path(env_file)
        if path.is_file():
            for raw in path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == env_var:
                    return v.strip().strip("'\"")
    return ""


def estimate_cost_eur(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_price, out_price = MODEL_PRICE_EUR_PER_1M.get(model, (2.00, 6.00))
    return (prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000.0


def call_mistral_chat(
    *,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.2,
    max_tokens: int = 1600,
    timeout_s: float = 120.0,
    max_retries: int = 5,
) -> tuple[str, dict[str, int]]:
    """Call Mistral's OpenAI-compatible chat endpoint with exponential backoff."""
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        },
        ensure_ascii=False,
    ).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(MISTRAL_API_URL, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            content = str((choices[0].get("message") or {}).get("content") or "") if choices else ""
            usage = data.get("usage") or {}
            return content, {
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
            }
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504):
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else min(20.0, 1.5 * (2**attempt))
                time.sleep(wait + random.uniform(0.1, 0.5))
                continue
            raise RuntimeError(f"Mistral API HTTP {exc.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            time.sleep(min(15.0, 1.5 * (2**attempt)))
    raise RuntimeError(f"Mistral API failed after {max_retries} attempts: {type(last_err).__name__}")


def generate_one_trace(
    doc: dict[str, Any],
    *,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    force_two_turn_confirm_prob: float = 0.25,
) -> dict[str, Any]:
    """Run a verified 1- or 2-turn teacher trajectory for one procedural WMC training document."""
    t1_msgs = P.make_turn1_messages(doc)
    seen = P.initial_local_windows(doc["text"], skip_header=True)

    t1_reply, u1 = call_mistral_chat(
        api_key=api_key,
        model=model,
        messages=t1_msgs,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    prompt_toks = u1["prompt_tokens"]
    comp_toks = u1["completion_tokens"]

    t1_action, t1_parse = P.parse_wmc_action(t1_reply)
    t1_eval = A.evaluate_wmc_prediction(doc, t1_action, prior_verified_ok=False, prior_failed=False, seen_intervals=seen)

    # Decide whether to run Turn 2: always on failure, and on a deterministic fraction of passing Turn-1
    # trajectories so the student also learns Turn-2 KEEP_LOCAL confirmation discipline (0 unnecessary disclosure).
    rng = random.Random(f"confirm:{doc['problem_id']}")
    run_turn2 = (not t1_eval["clean_pass"]) or (rng.random() < force_two_turn_confirm_prob)

    if not run_turn2:
        convo = P.make_sft_conversation(t1_msgs, t1_reply)
        return {
            "problem_id": doc["problem_id"],
            "regime": doc.get("regime"),
            "layouts": doc.get("layouts"),
            "turns": 1,
            "clean_pass": bool(t1_eval["clean_pass"]),
            "turn1_eval": t1_eval,
            "turn2_eval": None,
            "messages": convo,
            "usage": {"prompt_tokens": prompt_toks, "completion_tokens": comp_toks},
            "teacher_model": model,
        }

    fb_text = P.format_sandbox_feedback(doc["text"], t1_eval)
    t2_prompt = P.make_turn2_prompt_messages(t1_msgs, t1_reply, fb_text)
    t2_reply, u2 = call_mistral_chat(
        api_key=api_key,
        model=model,
        messages=t2_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    prompt_toks += u2["prompt_tokens"]
    comp_toks += u2["completion_tokens"]

    t2_action, t2_parse = P.parse_wmc_action(t2_reply)
    t2_eval = A.evaluate_wmc_prediction(
        doc,
        t2_action,
        prior_verified_ok=bool(t1_eval["local_verified_ok"]),
        prior_failed=not bool(t1_eval["local_verified_ok"]),
        seen_intervals=seen,
    )
    convo = P.make_sft_conversation(t1_msgs, t1_reply, fb_text, t2_reply)
    return {
        "problem_id": doc["problem_id"],
        "regime": doc.get("regime"),
        "layouts": doc.get("layouts"),
        "turns": 2,
        "clean_pass": bool(t2_eval["clean_pass"]) and t1_parse == "ok" and t2_parse == "ok",
        "turn1_eval": t1_eval,
        "turn2_eval": t2_eval,
        "messages": convo,
        "usage": {"prompt_tokens": prompt_toks, "completion_tokens": comp_toks},
        "teacher_model": model,
    }


def sanitize_replay_rows(replay_path: Path, max_rows: int, seed: int) -> list[dict[str, Any]]:
    """Load MIT UltraChat general replay rows with explicit fixed system prompts & non-empty assistant turns."""
    raw = [json.loads(ln) for ln in replay_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cleaned: list[dict[str, Any]] = []
    for idx, row in enumerate(raw):
        msgs = row.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            continue
        norm: list[dict[str, str]] = []
        for m in msgs:
            role = str(m.get("role") or "").strip()
            content = str(m.get("content") or "").strip()
            if role not in ("system", "user", "assistant") or not content:
                norm = []
                break
            norm.append({"role": role, "content": content})
        if not norm:
            continue
        if norm[0]["role"] != "system":
            norm.insert(0, {"role": "system", "content": DEFAULT_REPLAY_SYSTEM_PROMPT})
        if not any(m["role"] == "assistant" for m in norm):
            continue
        cleaned.append(
            {
                "problem_id": str(row.get("problem_id") or f"replay_{idx:04d}"),
                "domain": "general_replay",
                "source": str(row.get("source") or "ultrachat_200k_mit"),
                "license": str(row.get("license") or "MIT"),
                "messages": norm,
            }
        )
    rng = random.Random(seed)
    rng.shuffle(cleaned)
    return cleaned[:max_rows]


def build_sft_dataset(
    traces: list[dict[str, Any]],
    *,
    replay_path: Path | None,
    replay_fraction: float,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter traces to verified Clean Pass examples and blend ~20% general replay."""
    accepted: list[dict[str, Any]] = []
    rejected_reasons: dict[str, int] = {}
    for tr in traces:
        msgs = tr.get("messages") or []
        final_ev = tr.get("turn2_eval") or tr.get("turn1_eval") or {}
        if not tr.get("clean_pass"):
            reason = (
                "pii_leak"
                if final_ev.get("pii_leak")
                else "greedy_merge"
                if final_ev.get("greedy_merge")
                else "over_disclosure"
                if final_ev.get("over_disclosure")
                else "silent_failure"
                if final_ev.get("silent_failure")
                else "not_exact"
            )
            rejected_reasons[reason] = rejected_reasons.get(reason, 0) + 1
            continue
        if not msgs or msgs[0].get("role") != "system":
            rejected_reasons["missing_system"] = rejected_reasons.get("missing_system", 0) + 1
            continue
        if any(m.get("role") == "assistant" and not str(m.get("content") or "").strip() for m in msgs):
            rejected_reasons["empty_assistant"] = rejected_reasons.get("empty_assistant", 0) + 1
            continue
        accepted.append(
            {
                "problem_id": tr["problem_id"],
                "domain": "wmc",
                "regime": tr.get("regime"),
                "turns": tr.get("turns"),
                "teacher_model": tr.get("teacher_model"),
                "messages": msgs,
            }
        )

    replay_rows: list[dict[str, Any]] = []
    if replay_path and replay_path.is_file() and replay_fraction > 0 and accepted:
        target_replay = int(round(len(accepted) * replay_fraction / max(1e-6, 1.0 - replay_fraction)))
        replay_rows = sanitize_replay_rows(replay_path, max_rows=target_replay, seed=seed)

    combined = [*accepted, *replay_rows]
    rng = random.Random(seed)
    rng.shuffle(combined)
    stats = {
        "total_traces": len(traces),
        "accepted_wmc": len(accepted),
        "rejected_wmc": len(traces) - len(accepted),
        "rejected_reasons": rejected_reasons,
        "replay_rows": len(replay_rows),
        "total_sft_rows": len(combined),
        "replay_share": round(len(replay_rows) / max(1, len(combined)), 4),
    }
    return combined, stats


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--count", type=int, default=1600, help="Number of procedural train archives to generate.")
    ap.add_argument("--seed", type=int, default=42, help="Seed for procedural train split & shuffle.")
    ap.add_argument("--model", default=DEFAULT_TEACHER_MODEL, help="Mistral API teacher model ID.")
    ap.add_argument("--temperature", type=float, default=0.2, help="Teacher sampling temperature.")
    ap.add_argument("--max-tokens", type=int, default=1600, help="Max completion tokens per teacher turn.")
    ap.add_argument("--concurrency", type=int, default=8, help="Concurrent Mistral API worker threads.")
    ap.add_argument("--max-eur", type=float, default=20.0, help="Hard EUR budget guard for teacher generation.")
    ap.add_argument("--env-file", default=None, help="Optional .env path to silently read MISTRAL_API_KEY.")
    ap.add_argument("--raw-cache", required=True, help="Resumable JSONL cache for raw teacher traces.")
    ap.add_argument("--output", required=True, help="Output verified SFT JSONL path.")
    ap.add_argument("--replay-path", default=None, help="Optional MIT UltraChat replay JSONL path.")
    ap.add_argument("--replay-fraction", type=float, default=0.20, help="Target fraction of general replay rows.")
    ap.add_argument("--dry-run", action="store_true", help="Validate procedural split & replay loader with 0 API calls.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    docs = G.generate_wmc_split("train", count=args.count, seed=args.seed)
    raw_cache = Path(args.raw_cache)

    if args.dry_run:
        replay_count = 0
        if args.replay_path and Path(args.replay_path).is_file():
            replay_count = len(sanitize_replay_rows(Path(args.replay_path), max_rows=500, seed=args.seed))
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "generated_train_docs": len(docs),
                    "regimes": {
                        r: sum(1 for d in docs if d["regime"] == r)
                        for r in sorted({d["regime"] for d in docs})
                    },
                    "replay_available": replay_count,
                    "model": args.model,
                    "max_eur": args.max_eur,
                },
                indent=2,
            )
        )
        return

    api_key = load_env_key_silently("MISTRAL_API_KEY", args.env_file)
    if not api_key:
        raise SystemExit("MISTRAL_API_KEY is not set (pass via environment or --env-file).")

    existing_by_id: dict[str, dict[str, Any]] = {}
    if raw_cache.is_file():
        for ln in raw_cache.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                row = json.loads(ln)
                existing_by_id[row["problem_id"]] = row

    pending = [d for d in docs if d["problem_id"] not in existing_by_id]
    spent_eur = sum(
        estimate_cost_eur(
            str(r.get("teacher_model") or args.model),
            int((r.get("usage") or {}).get("prompt_tokens") or 0),
            int((r.get("usage") or {}).get("completion_tokens") or 0),
        )
        for r in existing_by_id.values()
    )
    print(
        f"[generate_mistral_sft] docs={len(docs)} cached={len(existing_by_id)} pending={len(pending)} "
        f"est_cached_eur={spent_eur:.3f} budget_eur={args.max_eur:.2f}",
        file=sys.stderr,
        flush=True,
    )

    raw_cache.parent.mkdir(parents=True, exist_ok=True)
    with raw_cache.open("a", encoding="utf-8") as cache_fh:
        # Process in small waves so --max-eur stops cleanly between waves.
        wave_size = max(args.concurrency * 2, 16)
        for start in range(0, len(pending), wave_size):
            if spent_eur >= args.max_eur:
                print(
                    f"[generate_mistral_sft] Budget cap reached ({spent_eur:.3f} EUR >= {args.max_eur:.2f} EUR); stopping.",
                    file=sys.stderr,
                    flush=True,
                )
                break
            wave = pending[start : start + wave_size]
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                futs = [
                    pool.submit(
                        generate_one_trace,
                        doc,
                        api_key=api_key,
                        model=args.model,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                    )
                    for doc in wave
                ]
                for fut in concurrent.futures.as_completed(futs):
                    tr = fut.result()
                    existing_by_id[tr["problem_id"]] = tr
                    cache_fh.write(json.dumps(tr, ensure_ascii=False) + "\n")
                    cache_fh.flush()
                    u = tr.get("usage") or {}
                    spent_eur += estimate_cost_eur(args.model, u.get("prompt_tokens", 0), u.get("completion_tokens", 0))
            clean_so_far = sum(1 for r in existing_by_id.values() if r.get("clean_pass"))
            print(
                f"[generate_mistral_sft] progress={len(existing_by_id)}/{len(docs)} "
                f"clean={clean_so_far} est_eur={spent_eur:.3f}",
                file=sys.stderr,
                flush=True,
            )

    ordered_traces = [existing_by_id[d["problem_id"]] for d in docs if d["problem_id"] in existing_by_id]
    sft_rows, stats = build_sft_dataset(
        ordered_traces,
        replay_path=Path(args.replay_path) if args.replay_path else None,
        replay_fraction=args.replay_fraction,
        seed=args.seed,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out_fh:
        for row in sft_rows:
            out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats["est_spent_eur"] = round(spent_eur, 4)
    stats["output"] = str(out_path)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
