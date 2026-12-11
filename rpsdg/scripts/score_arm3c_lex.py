"""Strict lexicographic Offline GRPO scorer for Sub #1 Arm 3c (3,072-tok rollouts from arm2-v3-merged).

Reward specification:
- Circuits:
  * wrong verdict OR unparseable OR hindsight_leak (in to=self OR to=user) = 0.00
  * correct verdict with an invalid elimination = 0.40
  * correct verdict + no invalid eliminations (possibly zero steps) + incomplete coverage = 0.65
  * correct verdict + strict_certificate_ok (all_steps_valid + full elim coverage) = 1.00
- Calculus:
  * exact SymPy verified AND zero hindsight_leak (in to=self OR to=user) = 1.00
  * otherwise = 0.00
- Balancing: keeps non-degenerate groups (reward_std > 0), balances 1:1 calculus:circuits and 1:1 unique:ambig
  (via mild upsampling of the smaller bucket only if needed, never dropping valid signal), and verifies 0 leaks.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rpsdg.calculus import detect_hindsight_leak, verify_calculus_response
from rpsdg.circuits import score_circuit_prediction
from rpsdg.prompts import DEFAULT_REASONING_EFFORT
from rpsdg.scripts.build_offline_grpo_dataset import _normalize_prompt_messages, split_inline_think

logger = logging.getLogger(__name__)


def score_rollouts(raw_input: Path, output: Path, stats_output: Path) -> None:
    rows = [json.loads(ln) for ln in raw_input.read_text(encoding="utf-8").splitlines() if ln.strip()]
    logger.info(f"Loaded {len(rows)} raw rollout groups from {raw_input}")

    kept_by_bucket: dict[str, list[dict]] = defaultdict(list)
    stats = Counter()
    reward_hist_circ = Counter()
    reward_hist_calc = Counter()
    leak_counts = Counter()

    for idx, row in enumerate(rows):
        domain = str(row.get("domain", "")).strip().lower()
        spec = row["problem_spec"]
        prompt_msgs = _normalize_prompt_messages(row)
        raw_comps = row.get("completions") or []

        scored_comps = []
        rewards = []
        for comp in raw_comps:
            comp_msg = comp[0] if isinstance(comp, list) and comp else comp
            if not isinstance(comp_msg, dict):
                continue
            rc, ct = split_inline_think(
                str(comp_msg.get("reasoning_content", "") or ""),
                str(comp_msg.get("content", "") or ""),
            )
            if not ct:
                stats["empty_content_dropped"] += 1
                continue

            leak_self = bool(detect_hindsight_leak(rc)) if rc else False
            leak_user = bool(detect_hindsight_leak(ct)) if ct else False
            has_leak = leak_self or leak_user
            if has_leak:
                leak_counts[f"{domain}_leak"] += 1

            if domain == "calculus":
                integrand = spec.get("integrand_str") or spec.get("integrand") or spec.get("expr")
                res = verify_calculus_response(integrand, ct, reasoning_text=rc, timeout_s=4.0)
                r = 1.0 if (res.ok and not has_leak) else 0.0
                reward_hist_calc[r] += 1
            elif domain == "circuits":
                res = score_circuit_prediction(spec, ct, reasoning_content=rc)
                if has_leak or not res.verdict_ok:
                    r = 0.0
                elif res.strict_certificate_ok:
                    r = 1.0
                elif res.all_steps_valid:
                    r = 0.65
                else:
                    r = 0.40
                reward_hist_circ[r] += 1
            else:
                raise ValueError(f"Unexpected domain {domain}")

            scored_comps.append([{"role": "assistant", "reasoning_content": rc, "content": ct}])
            rewards.append(r)

        if len(scored_comps) < 2:
            stats["dropped_small"] += 1
            continue
        if statistics.pstdev(rewards) <= 1e-9:
            stats[f"dropped_degen_{domain}"] += 1
            continue

        # Also filter out any leaked completions completely so zero leaked tokens appear in training data!
        clean_comps = []
        clean_rewards = []
        for c, r in zip(scored_comps, rewards, strict=True):
            msg = c[0]
            if detect_hindsight_leak(msg["reasoning_content"]) or detect_hindsight_leak(msg["content"]):
                stats["filtered_leaked_comp"] += 1
                continue
            clean_comps.append(c)
            clean_rewards.append(r)
        if len(clean_comps) < 2 or statistics.pstdev(clean_rewards) <= 1e-9:
            stats["dropped_after_leak_filter"] += 1
            continue

        rec = {
            "prompt": prompt_msgs,
            "completions": clean_comps,
            "rewards": clean_rewards,
            "reasoning_effort": str(row.get("reasoning_effort") or DEFAULT_REASONING_EFFORT),
        }
        if domain == "calculus":
            kept_by_bucket["calculus"].append(rec)
        else:
            var = "unique" if spec.get("is_unique", True) else "ambiguous"
            kept_by_bucket[f"circuits_{var}"].append(rec)

        if (idx + 1) % 100 == 0:
            logger.info(
                f"  scored {idx + 1}/{len(rows)} | calc={len(kept_by_bucket['calculus'])} "
                f"c_uniq={len(kept_by_bucket['circuits_unique'])} c_amb={len(kept_by_bucket['circuits_ambiguous'])}",
            )

    calc_g = kept_by_bucket["calculus"]
    cu_g = kept_by_bucket["circuits_unique"]
    ca_g = kept_by_bucket["circuits_ambiguous"]
    logger.info(
        f"Raw mixed groups: calc={len(calc_g)}, circuits_unique={len(cu_g)}, circuits_ambiguous={len(ca_g)}",
    )

    # Balance 1:1 unique:ambig circuits, then 1:1 calculus:circuits (light upsample of smaller bucket if needed)
    rng = random.Random(303)
    target_per_var = max(len(cu_g), len(ca_g))

    def _upsample(lst, target):
        if not lst or len(lst) >= target:
            return list(lst)
        out = list(lst)
        while len(out) < target:
            out.append(rng.choice(lst))
        return out

    circ_bal = _upsample(cu_g, target_per_var) + _upsample(ca_g, target_per_var)
    target_dom = max(len(calc_g), len(circ_bal))
    final_rows = _upsample(calc_g, target_dom) + _upsample(circ_bal, target_dom)
    rng.shuffle(final_rows)

    # Final leak check across EVERY kept completion (both to=self and to=user)
    final_leaks = 0
    for rec in final_rows:
        for comp in rec["completions"]:
            m = comp[0]
            if detect_hindsight_leak(m["reasoning_content"]) or detect_hindsight_leak(m["content"]):
                final_leaks += 1
    assert final_leaks == 0, f"Found {final_leaks} hindsight leaks in final dataset!"

    output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final_rows), encoding="utf-8")
    summary = {
        "raw_groups": len(rows),
        "raw_mixed_calc": len(calc_g),
        "raw_mixed_circuits_unique": len(cu_g),
        "raw_mixed_circuits_ambiguous": len(ca_g),
        "final_balanced_groups": len(final_rows),
        "final_total_completions": sum(len(r["completions"]) for r in final_rows),
        "final_hindsight_leaks_both_channels": final_leaks,
        "raw_leak_counts": dict(leak_counts),
        "reward_hist_circuits": {str(k): v for k, v in sorted(reward_hist_circ.items())},
        "reward_hist_calculus": {str(k): v for k, v in sorted(reward_hist_calc.items())},
        "stats": dict(stats),
    }
    stats_output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info(json.dumps(summary, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_input", type=Path, help="Harvested rollout groups (JSONL)")
    parser.add_argument("output", type=Path, help="Resampled Halo training rows (JSONL)")
    parser.add_argument("stats_output", type=Path, help="Scoring and resampling counts (JSON)")
    args = parser.parse_args()
    score_rollouts(args.raw_input, args.output, args.stats_output)
