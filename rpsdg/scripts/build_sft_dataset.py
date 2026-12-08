"""Build verified Self-RPSDG SFT JSONL datasets for Muse-Glimmer-30B.

Combines verified Self-RPSDG calculus and abductive-circuit traces with an optional
general instruction/reasoning replay slice, enforces Muse-Glimmer's ``reasoning_content`` /
``content`` message schema (zero inline ``<think>`` tags in ``content``), filters out
hindsight-leaking calculus narrations via ``rpsdg.calculus.detect_hindsight_leak``, runs
both canonical and scale-invariant OOD deduplication against ``rpsdg/data/ood_integrals_142.jsonl``,
and optionally writes a balanced smoke-test slice for ``rpsdg/configs/sft_smoke_20steps.yaml``.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rpsdg.calculus import (
    canonical_integrand_key,
    detect_hindsight_leak,
    load_ood_integrals,
    ood_dedup_keys,
    scalar_invariant_key,
)
from rpsdg.prompts import DEFAULT_REASONING_EFFORT, make_inference_messages
from rpsdg.scripts.build_offline_grpo_dataset import (
    _has_witness_leak,
    score_completion,
    split_inline_think,
)

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


def _canonical_text(text: str) -> str:
    return _WS_RE.sub("", text).lower()


def _load_ood_filters(ood_path: Path | None) -> tuple[set[str], set[str], set[str]]:
    """Return ``(canonical_keys, scalar_keys, text_sigs)`` for the 142 OOD integrals."""
    if ood_path is None or not ood_path.exists():
        return set(), set(), set()
    ood_rows = load_ood_integrals(ood_path)
    canon_keys, scalar_keys = ood_dedup_keys(ood_rows)
    text_sigs: set[str] = set()
    for row in ood_rows:
        for key in ("integrand_str", "integrand_latex"):
            val = row.get(key)
            if isinstance(val, str) and val.strip():
                text_sigs.add(_canonical_text(val))
    return set(canon_keys), set(scalar_keys), text_sigs


def _is_ood_collision(
    row: dict[str, Any],
    canon_keys: set[str],
    scalar_keys: set[str],
    text_sigs: set[str],
) -> bool:
    if not (canon_keys or scalar_keys or text_sigs):
        return False
    spec = row.get("problem_spec") if isinstance(row.get("problem_spec"), dict) else {}
    for container in (row, spec):
        ck = container.get("canonical_key")
        if isinstance(ck, str) and ck in canon_keys:
            return True
        sk = container.get("scalar_key")
        if isinstance(sk, str) and sk in scalar_keys:
            return True
        for key in ("integrand_str", "integrand_latex", "integrand"):
            val = container.get(key)
            if isinstance(val, str) and val.strip():
                if _canonical_text(val) in text_sigs:
                    return True
                if key == "integrand_str":
                    try:
                        if canonical_integrand_key(val) in canon_keys or scalar_invariant_key(val) in scalar_keys:
                            return True
                    except Exception:
                        pass
    return False


def _sanitize_conversation(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Enforce uniform Muse-Glimmer message dicts with no inline <think> inside assistant content."""
    clean: list[dict[str, str]] = []
    for msg in messages:
        role = str(msg.get("role", "")).strip()
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"Unsupported role {role!r} in SFT conversation")
        if role == "assistant":
            rc, ct = split_inline_think(
                str(msg.get("reasoning_content", "") or ""),
                str(msg.get("content", "") or ""),
            )
            if not ct:
                raise ValueError("Assistant turn has empty content after sanitization")
            clean.append({"role": "assistant", "reasoning_content": rc, "content": ct})
        else:
            clean.append({"role": role, "content": str(msg.get("content", ""))})
    if not any(m["role"] == "assistant" for m in clean):
        raise ValueError("SFT conversation has no assistant turn")
    return clean


def _is_verified_sft_candidate(
    domain: str,
    problem_spec: dict[str, Any] | None,
    reasoning_content: str,
    content: str,
    *,
    verify: bool,
    reject_hindsight: bool,
    circuit_filter: str,
    stats: Counter[str],
) -> bool:
    if reject_hindsight and domain in ("calculus", "circuits"):
        if detect_hindsight_leak(reasoning_content) or detect_hindsight_leak(content):
            stats["dropped_hindsight_leak"] += 1
            return False

    if not verify or not isinstance(problem_spec, dict) or domain not in ("calculus", "circuits"):
        return True

    if domain == "calculus":
        reward, _ = score_completion(
            domain,
            problem_spec,
            reasoning_content,
            content,
            circuit_reward_mode="verdict",
        )
        if reward < 1.0 - 1e-9:
            stats["dropped_failed_verification"] += 1
            return False
        return True

    # domain == "circuits"
    _, details = score_completion(
        domain,
        problem_spec,
        reasoning_content,
        content,
        circuit_reward_mode="shaped",
    )
    verdict_ok = bool(details.get("verdict_ok", False))
    all_steps_valid = bool(details.get("all_steps_valid", False))
    strict_ok = bool(details.get("strict_certificate_ok", False))

    if circuit_filter == "strict":
        ok = strict_ok
    elif circuit_filter == "valid":
        ok = verdict_ok and all_steps_valid
    elif circuit_filter == "verdict":
        ok = verdict_ok
    else:
        raise ValueError(f"Unknown circuit_filter {circuit_filter!r}; expected 'strict', 'valid', or 'verdict'")

    if not ok:
        stats["dropped_failed_verification"] += 1
        if not verdict_ok:
            stats["dropped_circuit_verdict_fail"] += 1
        elif not all_steps_valid:
            stats["dropped_circuit_invalid_step"] += 1
        elif not strict_ok:
            stats["dropped_circuit_not_strict"] += 1
        return False

    if strict_ok:
        stats["kept_circuit_strict"] += 1
    elif verdict_ok and all_steps_valid:
        stats["kept_circuit_valid_non_strict"] += 1
    else:
        stats["kept_circuit_verdict_only"] += 1
    return True


def _resolve_clean_prompt(row: dict[str, Any], domain: str) -> list[dict[str, str]]:
    """Return a guaranteed witness-free forward prompt for SFT.

    For Self-RPSDG narrator rollouts (``domain in ("calculus", "circuits")``), ``row["messages"]``
    contains the private witness hint used during narration; we MUST use a clean explicit
    ``row["prompt"]`` or rebuild the clean forward prompt via ``make_inference_messages``.
    """
    explicit_prompt = row.get("prompt")
    if isinstance(explicit_prompt, list) and explicit_prompt:
        prefix = [
            {"role": str(m["role"]), "content": str(m.get("content", ""))}
            for m in explicit_prompt
            if m.get("role") != "assistant"
        ]
        if prefix and not _has_witness_leak(prefix):
            return prefix

    problem_spec = row.get("problem_spec")
    if isinstance(problem_spec, dict) and domain in ("calculus", "circuits"):
        clean = make_inference_messages(problem_spec, domain=domain)
        return [{"role": str(m["role"]), "content": str(m["content"])} for m in clean]

    raw_msgs = row.get("messages") or []
    prefix = [
        {"role": str(m["role"]), "content": str(m.get("content", ""))}
        for m in raw_msgs
        if m.get("role") != "assistant"
    ]
    if _has_witness_leak(prefix):
        raise ValueError(
            f"Narrator witness prompt leaked into SFT row {row.get('prompt_id')!r} with no clean 'prompt' or 'problem_spec'"
        )
    return prefix


def _row_to_sft_examples(
    row: dict[str, Any],
    *,
    verify: bool,
    reject_hindsight: bool,
    circuit_filter: str,
    canon_keys: set[str],
    scalar_keys: set[str],
    text_sigs: set[str],
    stats: Counter[str],
) -> list[dict[str, Any]]:
    """Convert either a pre-built SFT row or a raw self_narrate rollout row into verified SFT row(s)."""
    domain = str(row.get("domain", "unknown")).strip()
    prompt_id = str(row.get("prompt_id") or row.get("problem_id") or "")
    reasoning_effort = str(row.get("reasoning_effort") or DEFAULT_REASONING_EFFORT)

    if domain == "calculus" and _is_ood_collision(row, canon_keys, scalar_keys, text_sigs):
        stats["dropped_ood_collision"] += 1
        return []

    # Case 1: raw rollout row with `completions` list from `self_narrate`.
    if "completions" in row and isinstance(row["completions"], list):
        prefix = _resolve_clean_prompt(row, domain)
        problem_spec = row.get("problem_spec")
        kept: list[dict[str, Any]] = []
        for comp in row["completions"]:
            comp_msg = comp[0] if (isinstance(comp, list) and comp and isinstance(comp[0], dict)) else comp
            if not isinstance(comp_msg, dict):
                continue
            rc, ct = split_inline_think(
                str(comp_msg.get("reasoning_content", "") or ""),
                str(comp_msg.get("content", "") or ""),
            )
            if not ct:
                stats["dropped_empty_completion"] += 1
                continue
            if not _is_verified_sft_candidate(
                domain,
                problem_spec if isinstance(problem_spec, dict) else None,
                rc,
                ct,
                verify=verify,
                reject_hindsight=reject_hindsight,
                circuit_filter=circuit_filter,
                stats=stats,
            ):
                continue
            conv = _sanitize_conversation(
                [*prefix, {"role": "assistant", "reasoning_content": rc, "content": ct}]
            )
            kept.append(
                {
                    "messages": conv,
                    "domain": domain,
                    "prompt_id": prompt_id,
                    "reasoning_effort": reasoning_effort,
                }
            )
            break  # Keep first verified narration per prompt.
        return kept

    # Case 2: already-formatted SFT conversation row (`messages`).
    msgs = row.get("messages")
    if not isinstance(msgs, list) or not msgs:
        stats["dropped_malformed"] += 1
        return []
    try:
        conv = _sanitize_conversation(msgs)
    except ValueError:
        stats["dropped_malformed"] += 1
        return []

    if _has_witness_leak(conv):
        problem_spec = row.get("problem_spec")
        if isinstance(problem_spec, dict) and domain in ("calculus", "circuits"):
            clean_prefix = _resolve_clean_prompt(row, domain)
            asst_turns = [m for m in conv if m["role"] == "assistant"]
            conv = _sanitize_conversation([*clean_prefix, *asst_turns])
        else:
            stats["dropped_witness_leak"] += 1
            return []

    last_asst = [m for m in conv if m["role"] == "assistant"][-1]
    problem_spec = row.get("problem_spec") if isinstance(row.get("problem_spec"), dict) else None
    if not _is_verified_sft_candidate(
        domain,
        problem_spec,
        last_asst.get("reasoning_content", ""),
        last_asst["content"],
        verify=verify,
        reject_hindsight=reject_hindsight,
        circuit_filter=circuit_filter,
        stats=stats,
    ):
        return []

    return [
        {
            "messages": conv,
            "domain": domain,
            "prompt_id": prompt_id,
            "reasoning_effort": reasoning_effort,
        }
    ]


def build_sft_dataset(
    input_paths: list[Path],
    output_path: Path,
    *,
    ood_path: Path | None = None,
    replay_path: Path | None = None,
    replay_ratio: float = 0.15,
    max_replay: int | None = None,
    verify: bool = True,
    reject_hindsight: bool = True,
    circuit_filter: str = "valid",
    require_strict_circuit_cert: bool = False,
    seed: int = 42,
    smoke_output: Path | None = None,
    smoke_size: int = 640,
) -> dict[str, Any]:
    """Combine verified Self-RPSDG traces + optional replay slice and verify zero OOD leakage."""
    effective_circuit_filter = "strict" if require_strict_circuit_cert else circuit_filter
    if effective_circuit_filter not in ("strict", "valid", "verdict"):
        raise ValueError(
            f"Unknown circuit_filter {effective_circuit_filter!r}; expected 'strict', 'valid', or 'verdict'"
        )
    canon_keys, scalar_keys, text_sigs = _load_ood_filters(ood_path)
    stats: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []

    for path in input_paths:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                stats["input_rows"] += 1
                row = json.loads(line)
                built = _row_to_sft_examples(
                    row,
                    verify=verify,
                    reject_hindsight=reject_hindsight,
                    circuit_filter=effective_circuit_filter,
                    canon_keys=canon_keys,
                    scalar_keys=scalar_keys,
                    text_sigs=text_sigs,
                    stats=stats,
                )
                for ex in built:
                    examples.append(ex)
                    domain_counts[ex["domain"]] += 1

    # Add optional general instruction/reasoning replay slice.
    rng = random.Random(seed)
    replay_added = 0
    if replay_path is not None and replay_path.exists():
        replay_pool: list[dict[str, Any]] = []
        with replay_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                msgs = row.get("messages")
                if not isinstance(msgs, list) or not msgs:
                    continue
                try:
                    conv = _sanitize_conversation(msgs)
                except ValueError:
                    continue
                replay_pool.append(
                    {
                        "messages": conv,
                        "domain": "replay",
                        "prompt_id": str(row.get("prompt_id", f"replay_{len(replay_pool)}")),
                        "reasoning_effort": str(row.get("reasoning_effort") or DEFAULT_REASONING_EFFORT),
                    }
                )
        target_replay = int(round(len(examples) * replay_ratio / max(1e-6, 1.0 - replay_ratio)))
        if max_replay is not None:
            target_replay = min(target_replay, max_replay)
        rng.shuffle(replay_pool)
        chosen_replay = replay_pool[:target_replay]
        examples.extend(chosen_replay)
        replay_added = len(chosen_replay)
        domain_counts["replay"] += replay_added

    rng.shuffle(examples)

    # Final schema assertions: zero inline <think> in assistant content and zero narrator witness leaks.
    for ex in examples:
        if _has_witness_leak(ex["messages"]):
            raise AssertionError(f"Private witness leaked into emitted SFT prompt for {ex['prompt_id']!r}")
        for msg in ex["messages"]:
            if msg["role"] == "assistant" and _THINK_RE.search(msg["content"]):
                raise AssertionError(f"Inline <think> leaked into assistant content for {ex['prompt_id']!r}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out_fh:
        for ex in examples:
            out_fh.write(json.dumps(ex, ensure_ascii=False) + "\n")

    smoke_written = 0
    if smoke_output is not None and examples:
        smoke_slice = examples[: min(smoke_size, len(examples))]
        smoke_output.parent.mkdir(parents=True, exist_ok=True)
        with smoke_output.open("w", encoding="utf-8") as sfh:
            for ex in smoke_slice:
                sfh.write(json.dumps(ex, ensure_ascii=False) + "\n")
        smoke_written = len(smoke_slice)

    asst_rc_chars = [
        len(m.get("reasoning_content", ""))
        for ex in examples
        for m in ex["messages"]
        if m["role"] == "assistant"
    ]
    asst_ct_chars = [
        len(m["content"]) for ex in examples for m in ex["messages"] if m["role"] == "assistant"
    ]
    summary = {
        "input_files": [str(p) for p in input_paths],
        "output_path": str(output_path),
        "circuit_filter": effective_circuit_filter,
        "ood_canonical_keys_loaded": len(canon_keys),
        "ood_scalar_keys_loaded": len(scalar_keys),
        "total_written": len(examples),
        "replay_added": replay_added,
        "smoke_written": smoke_written,
        "by_domain": dict(sorted(domain_counts.items())),
        "counters": dict(sorted(stats.items())),
        "mean_reasoning_chars": round(sum(asst_rc_chars) / len(asst_rc_chars), 1) if asst_rc_chars else 0.0,
        "mean_content_chars": round(sum(asst_ct_chars) / len(asst_ct_chars), 1) if asst_ct_chars else 0.0,
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build verified Self-RPSDG SFT JSONL for Muse-Glimmer-30B.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Verified or raw Self-RPSDG JSONL file(s).")
    parser.add_argument("--output", required=True, help="Output SFT JSONL path.")
    parser.add_argument(
        "--ood-path",
        default="rpsdg/data/ood_integrals_142.jsonl",
        help="Path to the 142 OOD competition integrals for strict contamination dedup.",
    )
    parser.add_argument("--replay", default="", help="Optional general instruction/reasoning replay JSONL.")
    parser.add_argument("--replay-ratio", type=float, default=0.15, help="Target fraction of replay rows.")
    parser.add_argument("--max-replay", type=int, default=None, help="Hard cap on replay rows.")
    parser.add_argument("--no-verify", action="store_true", help="Skip re-running deterministic verifiers.")
    parser.add_argument("--allow-hindsight", action="store_true", help="Do not drop calculus narrations with hindsight leaks.")
    parser.add_argument(
        "--circuit-filter",
        choices=("strict", "valid", "verdict"),
        default="valid",
        help="Verification filter for circuit SFT rows: strict (strict_certificate_ok), valid (verdict_ok and all_steps_valid, default), or verdict (verdict_ok).",
    )
    parser.add_argument(
        "--require-strict-circuit-cert",
        action="store_true",
        help="Deprecated alias for --circuit-filter strict.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic shuffle seed.")
    parser.add_argument("--smoke-output", default="", help="Optional path for a small smoke SFT JSONL.")
    parser.add_argument("--smoke-size", type=int, default=640, help="Number of rows for smoke SFT JSONL.")
    parser.add_argument("--stats-output", default="", help="Optional JSON path for summary stats.")
    args = parser.parse_args(argv)

    summary = build_sft_dataset(
        [Path(p) for p in args.inputs],
        Path(args.output),
        ood_path=Path(args.ood_path) if args.ood_path else None,
        replay_path=Path(args.replay) if args.replay else None,
        replay_ratio=args.replay_ratio,
        max_replay=args.max_replay,
        verify=not args.no_verify,
        reject_hindsight=not args.allow_hindsight,
        circuit_filter=args.circuit_filter,
        require_strict_circuit_cert=args.require_strict_circuit_cert,
        seed=args.seed,
        smoke_output=Path(args.smoke_output) if args.smoke_output else None,
        smoke_size=args.smoke_size,
    )
    if args.stats_output:
        stats_path = Path(args.stats_output)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
