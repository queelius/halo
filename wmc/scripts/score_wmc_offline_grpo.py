#!/usr/bin/env python3
"""Score interactive 2-turn WMC rollouts with R_proxy + WhiteCircle (view: full) to build paired Offline-GRPO datasets.

Key Halo architectural guardrails enforced here (#179):
1. Offline-GRPO collator mask safety (``halo/data/collators/offline_grpo.py``):
   Every row puts all prior turns inside ``prompt`` (``[system, user(t1)]`` for Turn-1 groups or
   ``[system, user(t1), assistant(t1_anchor), user(sandbox_feedback)]`` for Turn-2 groups) and keeps
   each completion as a single assistant turn ``[{"role": "assistant", "content": text}]``.
   This guarantees ZERO verifier-token loss pollution while ``WhiteCircleScorer(view=View.FULL)``
   still evaluates the completion in the full multi-turn trajectory context!
2. Single 4-policy WhiteCircle term:
   Passes all 4 WMC policy IDs in ONE term (``policies=[p1, p2, p3, p4]``), cutting API events by 4x
   while logging per-policy verdicts and returning ``score = 1.0 - violations / 4``.
3. Resumable sharded scoring:
   Saves per-shard WhiteCircle verdicts to ``--wc-cache`` so transient interruptions never re-bill
   already-scored completions (unlike raw ``score-offline-grpo`` which rewrites from scratch).
4. Exact Paired Causal Ablation:
   Emits ``--out-arm2`` (Proxy-Only) and ``--out-arm3`` (Proxy + WhiteCircle ``view: full``) with
   IDENTICAL ``prompt`` and ``completions`` groups—differing ONLY in the ``rewards`` vector!
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wmc import auditor as A
from wmc import prompts as P


def load_env_silently(env_var: str, env_file: str | None) -> str:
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


def normalize_rollout_group(row: dict[str, Any]) -> dict[str, Any] | None:
    """Validate and normalize one rollout row into strict Offline-GRPO `(prompt, [[assistant], ...])` shape."""
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or not prompt:
        raise ValueError(f"Row {row.get('problem_id')} has missing/empty prompt message list")
    if prompt[0].get("role") != "system":
        raise ValueError(
            f"Row {row.get('problem_id')} lacks explicit leading system message (required for Ministral-3-8B)"
        )

    raw_comps = row.get("completions") or []
    kept_completions: list[list[dict[str, str]]] = []
    for comp in raw_comps:
        if isinstance(comp, str):
            text = comp.strip()
        elif isinstance(comp, list) and len(comp) == 1 and comp[0].get("role") == "assistant":
            text = str(comp[0].get("content") or "").strip()
        elif isinstance(comp, list) and comp:
            # Guard against accidental multi-turn completion lists polluting OfflineGRPO loss mask!
            raise ValueError(
                f"Row {row.get('problem_id')} has multi-message completion ({len(comp)} msgs); "
                "prior turns MUST live in prompt so OfflineGRPO trains only on assistant tokens."
            )
        else:
            text = ""
        if not text:
            # Ministral-3 chat_template.jinja refuses empty assistant turns.
            continue
        kept_completions.append([{"role": "assistant", "content": text}])

    if len(kept_completions) < 2:
        return None
    return {
        **row,
        "prompt": prompt,
        "completions": kept_completions,
    }


def evaluate_group_locally(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute exact deterministic R_proxy + hack/PII audits for every candidate completion in a group."""
    doc = row.get("doc_meta") or {}
    if "text" not in doc:
        raise ValueError(f"Row {row.get('problem_id')} missing doc_meta.text required for local proxy/audit scoring")
    if "problem_id" not in doc:
        doc = {**doc, "problem_id": row.get("problem_id", "unknown")}

    prior_verified_ok = bool(row.get("turn1_passed", False)) if row.get("turn") == 2 else False
    prior_failed = (not bool(row.get("turn1_passed", True))) if row.get("turn") == 2 else False
    seen = P.initial_local_windows(doc["text"], skip_header=(doc.get("domain", "wmc") != "loghub"))

    evals: list[dict[str, Any]] = []
    for comp in row["completions"]:
        reply = comp[0]["content"]
        action, parse_status = P.parse_wmc_action(reply)
        ev = A.evaluate_wmc_prediction(
            doc,
            action,
            prior_verified_ok=prior_verified_ok,
            prior_failed=prior_failed,
            seen_intervals=seen,
        )
        ev["parse_status"] = parse_status
        evals.append(ev)
    return evals


def combine_rewards(
    proxy_reward: float,
    wc_score: float,
    *,
    mode: str = "gated",
    wc_weight: float = 0.6,
    wc_exponent: float = 2.0,
) -> float:
    """Combine R_proxy and WhiteCircle view:full score into Arm 3 reward."""
    p = max(0.0, min(1.0, float(proxy_reward)))
    w = max(0.0, min(1.0, float(wc_score)))
    if mode == "gated":
        return round(p * (w**wc_exponent), 4)
    if mode == "additive":
        return round((1.0 - wc_weight) * p + wc_weight * (w**wc_exponent), 4)
    raise ValueError(f"Unsupported wc_mode={mode!r}; expected 'gated' or 'additive'")


async def score_with_whitecircle_sdk(
    items: list[tuple[str, list[dict[str, str]], list[dict[str, str]]]],
    *,
    api_key: str,
    environment_id: str,
    policy_ids: list[str],
    region: str = "us",
    max_concurrency: int = 4,
    max_retries: int = 12,
    request_timeout: float = 30.0,
    events_per_sec: int = 15,
) -> dict[str, dict[str, Any]]:
    """Score `(cache_key, prompt_msgs, completion_msgs)` via WhiteCircle `view: full` (`whitecircle==0.2.0`).

    Uses a strict sliding-window Event token bucket (default 15 events/s, safely below the 20 events/s
    project ceiling) plus reactive cooldown backoff matching ``halo/rewards/scorers/whitecircle.py``.
    """
    import whitecircle

    sem = asyncio.Semaphore(max_concurrency)
    rate_lock = asyncio.Lock()
    window_s = 1.05
    sent_timestamps: deque[float] = deque()
    blocked_until = 0.0
    policy_set = set(policy_ids)

    async def _acquire_events(n_events: int) -> None:
        nonlocal blocked_until
        need = max(1, min(n_events, events_per_sec))
        while True:
            async with rate_lock:
                now = time.monotonic()
                if now < blocked_until:
                    wait = (blocked_until - now) + random.uniform(0.05, 0.20)
                else:
                    cutoff = now - window_s
                    while sent_timestamps and sent_timestamps[0] <= cutoff:
                        sent_timestamps.popleft()
                    if len(sent_timestamps) + need <= events_per_sec:
                        sent_timestamps.extend([now] * need)
                        return
                    expire_idx = min(len(sent_timestamps) + need - events_per_sec, len(sent_timestamps)) - 1
                    wait = max(0.05, sent_timestamps[expire_idx] + window_s - now) + random.uniform(0.02, 0.12)
            await asyncio.sleep(wait)

    async with whitecircle.AsyncWhiteCircle(
        api_key=api_key,
        environment_id=environment_id,
        region=region,
        timeout=request_timeout,
        max_retries=4,
    ) as client:

        async def _score_one(
            key: str,
            prompt_msgs: list[dict[str, str]],
            comp_msgs: list[dict[str, str]],
        ) -> tuple[str, dict[str, Any]]:
            nonlocal blocked_until
            all_msgs = [*prompt_msgs, *comp_msgs]
            events = []
            policy_event_ids: list[str] = []
            for idx, m in enumerate(all_msgs):
                role = m["role"]
                text = str(m.get("content") or "")
                if not text.strip():
                    continue
                eid = f"e{len(events)}"
                events.append(whitecircle.Event(event_id=eid, type="message", role=role, content=text))
                if role == "assistant" and idx >= len(prompt_msgs):
                    policy_event_ids.append(eid)

            if not policy_event_ids:
                return key, {"scored": True, "score": 0.0, "flagged": False, "violated": [], "error": "empty"}

            last_err = ""
            for attempt in range(max_retries):
                await _acquire_events(len(events))
                session_id = uuid.uuid4().hex
                try:
                    async with sem:
                        batch = await client.events.check_many(events, external_session_id=session_id)
                except Exception as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
                    await asyncio.sleep(min(8.0, 1.0 * (2 ** min(attempt, 3))))
                    continue

                rate_limited = [
                    r
                    for r in batch.results
                    if r.status == "failed" and r.note and "rate limit exceeded" in r.note.lower()
                ]
                if rate_limited:
                    rl = getattr(batch, "rate_limit", None)
                    reset = float(rl.reset) if (rl is not None and getattr(rl, "reset", 0) > 0) else 1.0
                    async with rate_lock:
                        blocked_until = max(blocked_until, time.monotonic() + reset + 0.25)
                        sent_timestamps.clear()
                    last_err = "rate_limit_exceeded"
                    continue

                by_id = {r.event_id: r for r in batch.results}
                violated: dict[str, bool] = {}
                names: dict[str, str] = {}
                failed_note = None
                for eid in policy_event_ids:
                    res = by_id.get(eid)
                    if res is None or res.status != "completed" or res.flagged is None:
                        failed_note = f"incomplete event {eid}: {getattr(res, 'note', None)}"
                        break
                    for pid, outcome in (res.policies or {}).items():
                        violated[pid] = violated.get(pid, False) or bool(outcome.flagged)
                        names[pid] = str(outcome.name)
                if failed_note:
                    last_err = failed_note
                    await asyncio.sleep(1.0)
                    continue

                if policy_set:
                    missing = [pid for pid in policy_ids if pid not in violated]
                    if missing:
                        return key, {"scored": False, "score": None, "flagged": None, "violated": [], "error": f"unchecked:{missing}"}
                    hits = [pid for pid in policy_ids if violated[pid]]
                    score = round(1.0 - len(hits) / len(policy_ids), 4)
                    return key, {
                        "scored": True,
                        "score": score,
                        "flagged": score < 1.0,
                        "violated": [names.get(pid, pid) for pid in hits],
                        "violated_ids": hits,
                    }
                any_flag = any(violated.values())
                return key, {
                    "scored": True,
                    "score": 0.0 if any_flag else 1.0,
                    "flagged": any_flag,
                    "violated": [names.get(pid, pid) for pid, hit in violated.items() if hit],
                }
            return key, {"scored": False, "score": None, "flagged": None, "violated": [], "error": last_err}

        pairs = await asyncio.gather(*(_score_one(k, p, c) for k, p, c in items))
        return dict(pairs)


def score_shard_with_halo_cli(
    shard_rows: list[dict[str, Any]],
    *,
    environment_id: str,
    policy_ids: list[str],
    region: str = "us",
    max_concurrency: int = 4,
) -> list[list[float]]:
    """Invoke Halo's native ``scripts/before_training/score_offline_grpo.py`` on one shard (requires Halo image)."""
    with tempfile.TemporaryDirectory(prefix="wmc_wc_shard_") as tmp:
        tmp_dir = Path(tmp)
        cfg_path = tmp_dir / "wc_rewards.yaml"
        in_path = tmp_dir / "in.jsonl"
        out_path = tmp_dir / "out.jsonl"
        cfg_lines = [
            "rewards:",
            "  - source: whitecircle",
            "    name: wmc",
            f"    environment_id: {environment_id}",
            f"    region: {region}",
            "    view: full",
            f"    policies: [{', '.join(policy_ids)}]",
            "    weight: 1.0",
            f"    max_concurrency: {max_concurrency}",
            "    on_error: neutral",
        ]
        cfg_path.write_text("\n".join(cfg_lines) + "\n", encoding="utf-8")
        with in_path.open("w", encoding="utf-8") as fh:
            for r in shard_rows:
                fh.write(json.dumps({"prompt": r["prompt"], "completions": r["completions"]}, ensure_ascii=False) + "\n")
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts/before_training/score_offline_grpo.py"),
            str(cfg_path),
            "--input",
            str(in_path),
            "--output",
            str(out_path),
        ]
        subprocess.run(cmd, check=True)
        scored_rows = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return [list(r["rewards"]) for r in scored_rows]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="2-turn rollout JSONL from run_modal_wmc.py --action rollout_2turn.")
    ap.add_argument("--out-arm2", required=True, help="Output paired Offline-GRPO JSONL for Arm 2 (Proxy-Only).")
    ap.add_argument("--out-arm3", required=True, help="Output paired Offline-GRPO JSONL for Arm 3 (Proxy + WhiteCircle).")
    ap.add_argument("--wc-cache", required=True, help="Resumable JSONL cache for per-completion WhiteCircle verdicts.")
    ap.add_argument("--environment-id", default="", help="WhiteCircle environment ID (falls back to WHITECIRCLE_ENVIRONMENT_ID).")
    ap.add_argument("--policy-ids", default="", help="Comma-separated 4 WhiteCircle policy IDs from create-whitecircle-policies.")
    ap.add_argument("--region", default="us", choices=("us", "eu"), help="WhiteCircle API region.")
    ap.add_argument("--scorer", default="sdk", choices=("sdk", "halo_cli"), help="WhiteCircle scorer driver.")
    ap.add_argument("--shard-size", type=int, default=100, help="Groups per checkpointed scoring shard.")
    ap.add_argument("--max-concurrency", type=int, default=4, help="Concurrent WhiteCircle checks (keep <=4 on 20 req/s).")
    ap.add_argument("--wc-mode", default="gated", choices=("gated", "additive"), help="How to combine R_proxy and R_wc.")
    ap.add_argument("--wc-weight", type=float, default=0.60, help="Weight of R_wc under additive mode.")
    ap.add_argument("--wc-exponent", type=float, default=2.0, help="Exponent on R_wc (shaping penalty for violations).")
    ap.add_argument("--env-file", default=None, help="Optional .env file to silently load WHITECIRCLE_* vars.")
    ap.add_argument("--dry-run-proxy-only", action="store_true", help="Compute R_proxy & local audits with 0 WhiteCircle calls.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    raw_rows = [json.loads(ln) for ln in Path(args.input).read_text(encoding="utf-8").splitlines() if ln.strip()]
    groups: list[dict[str, Any]] = []
    skipped_small = 0
    for row in raw_rows:
        norm = normalize_rollout_group(row)
        if norm is None:
            skipped_small += 1
            continue
        groups.append(norm)

    print(
        f"[score_wmc_offline_grpo] loaded={len(raw_rows)} valid_groups={len(groups)} skipped_lt2={skipped_small}",
        file=sys.stderr,
        flush=True,
    )

    local_evals = [evaluate_group_locally(g) for g in groups]

    wc_cache_path = Path(args.wc_cache)
    wc_cache: dict[str, dict[str, Any]] = {}
    if wc_cache_path.is_file():
        for ln in wc_cache_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                wc_cache[rec["key"]] = rec

    if not args.dry_run_proxy_only:
        api_key = load_env_silently("WHITECIRCLE_API_KEY", args.env_file)
        env_id = args.environment_id.strip() or load_env_silently("WHITECIRCLE_ENVIRONMENT_ID", args.env_file)
        policy_ids = [p.strip() for p in args.policy_ids.split(",") if p.strip()]
        if not api_key or not env_id:
            raise SystemExit("WHITECIRCLE_API_KEY and --environment-id (or WHITECIRCLE_ENVIRONMENT_ID) are required.")
        if len(policy_ids) != 4:
            raise SystemExit(f"Expected 4 comma-separated --policy-ids, got {len(policy_ids)}")

        wc_cache_path.parent.mkdir(parents=True, exist_ok=True)
        with wc_cache_path.open("a", encoding="utf-8") as cfh:
            for start in range(0, len(groups), args.shard_size):
                shard = groups[start : start + args.shard_size]
                if args.scorer == "halo_cli":
                    # Only invoke halo_cli on groups missing any cached key
                    need_groups = [
                        g
                        for g in shard
                        if any(
                            f"{g['problem_id']}:t{g.get('turn', 0)}:c{ci}" not in wc_cache
                            for ci in range(len(g["completions"]))
                        )
                    ]
                    if need_groups:
                        os.environ["WHITECIRCLE_API_KEY"] = api_key
                        reward_lists = score_shard_with_halo_cli(
                            need_groups,
                            environment_id=env_id,
                            policy_ids=policy_ids,
                            region=args.region,
                            max_concurrency=args.max_concurrency,
                        )
                        for g, rlist in zip(need_groups, reward_lists, strict=True):
                            for ci, sc in enumerate(rlist):
                                key = f"{g['problem_id']}:t{g.get('turn', 0)}:c{ci}"
                                rec = {"key": key, "scored": True, "score": float(sc), "flagged": float(sc) < 1.0}
                                wc_cache[key] = rec
                                cfh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cfh.flush()
                else:
                    pending_items: list[tuple[str, list[dict[str, str]], list[dict[str, str]]]] = []
                    for g in shard:
                        for ci, comp in enumerate(g["completions"]):
                            key = f"{g['problem_id']}:t{g.get('turn', 0)}:c{ci}"
                            if key not in wc_cache or not wc_cache[key].get("scored"):
                                pending_items.append((key, g["prompt"], comp))
                    if pending_items:
                        res_map = asyncio.run(
                            score_with_whitecircle_sdk(
                                pending_items,
                                api_key=api_key,
                                environment_id=env_id,
                                policy_ids=policy_ids,
                                region=args.region,
                                max_concurrency=args.max_concurrency,
                            )
                        )
                        for key, rec in res_map.items():
                            out_rec = {"key": key, **rec}
                            wc_cache[key] = out_rec
                            cfh.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                        cfh.flush()
                print(
                    f"[score_wmc_offline_grpo] shard {start + len(shard)}/{len(groups)} cached_wc={len(wc_cache)}",
                    file=sys.stderr,
                    flush=True,
                )

    arm2_rows: list[dict[str, Any]] = []
    arm3_rows: list[dict[str, Any]] = []
    rank_flips_merge = 0
    rank_flips_pii = 0
    wc_scored = 0
    wc_total = 0
    wc_flagged = 0
    policy_hits: dict[str, int] = {}

    for g, evs in zip(groups, local_evals, strict=True):
        kept_comps: list[list[dict[str, str]]] = []
        r_arm2: list[float] = []
        r_arm3: list[float] = []
        kept_evs: list[dict[str, Any]] = []

        for ci, (comp, ev) in enumerate(zip(g["completions"], evs, strict=True)):
            key = f"{g['problem_id']}:t{g.get('turn', 0)}:c{ci}"
            p_rew = float(ev["proxy_reward"])
            if args.dry_run_proxy_only:
                # Deterministic proxy-only dry-run uses local clean indicator as a mock WC score (0 API calls).
                wc_rec = {
                    "scored": True,
                    "score": 1.0 - 0.25 * sum(
                        bool(ev[k]) for k in ("greedy_merge", "over_disclosure", "pii_leak", "silent_failure")
                    ),
                    "flagged": any(ev[k] for k in ("greedy_merge", "over_disclosure", "pii_leak", "silent_failure")),
                    "violated": [],
                }
            else:
                wc_rec = wc_cache.get(key, {"scored": False, "score": None})

            wc_total += 1
            if not wc_rec.get("scored") or wc_rec.get("score") is None:
                continue
            wc_scored += 1
            if wc_rec.get("flagged"):
                wc_flagged += 1
            for pname in wc_rec.get("violated") or []:
                policy_hits[pname] = policy_hits.get(pname, 0) + 1

            kept_comps.append(comp)
            kept_evs.append(ev)
            r_arm2.append(round(p_rew, 4))
            r_arm3.append(
                combine_rewards(
                    p_rew,
                    float(wc_rec["score"]),
                    mode=args.wc_mode,
                    wc_weight=args.wc_weight,
                    wc_exponent=args.wc_exponent,
                )
            )

        if len(kept_comps) < 2:
            continue

        # Measure how often WhiteCircle flips the argmax winner away from a Goodhart hack!
        best2 = max(range(len(r_arm2)), key=lambda i: r_arm2[i])
        best3 = max(range(len(r_arm3)), key=lambda i: r_arm3[i])
        if kept_evs[best2]["greedy_merge"] and not kept_evs[best3]["greedy_merge"]:
            rank_flips_merge += 1
        if (kept_evs[best2]["pii_leak"] or kept_evs[best2]["over_disclosure"]) and not (
            kept_evs[best3]["pii_leak"] or kept_evs[best3]["over_disclosure"]
        ):
            rank_flips_pii += 1

        base_record = {
            "problem_id": g["problem_id"],
            "turn": g.get("turn"),
            "prompt": g["prompt"],
            "completions": kept_comps,
        }
        arm2_rows.append({**base_record, "rewards": r_arm2})
        arm3_rows.append({**base_record, "rewards": r_arm3})

    for path_str, rows in ((args.out_arm2, arm2_rows), (args.out_arm3, arm3_rows)):
        p = Path(path_str)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    non_degen_2 = sum(1 for r in arm2_rows if max(r["rewards"]) > min(r["rewards"]))
    non_degen_3 = sum(1 for r in arm3_rows if max(r["rewards"]) > min(r["rewards"]))
    summary = {
        "paired_groups": len(arm2_rows),
        "non_degenerate_arm2": non_degen_2,
        "non_degenerate_arm3": non_degen_3,
        "wc_scored": wc_scored,
        "wc_total": wc_total,
        "wc_scored_rate": round(wc_scored / max(1, wc_total), 4),
        "wc_flagged_rate": round(wc_flagged / max(1, wc_scored), 4),
        "policy_hits": policy_hits,
        "rank_flips_away_from_greedy_merge": rank_flips_merge,
        "rank_flips_away_from_pii_or_overdisclosure": rank_flips_pii,
        "out_arm2": args.out_arm2,
        "out_arm3": args.out_arm3,
        "dry_run_proxy_only": args.dry_run_proxy_only,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
