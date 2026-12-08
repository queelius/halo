"""Build Halo Offline GRPO datasets from multi-sample rollout completions.

Reads candidate-completion JSONL rows produced by ``rpsdg/modal/run_modal.py --action self_narrate``
(each carrying ``prompt_id``, ``domain``, ``problem_spec``, ``messages``/``prompt``, and
``completions``), scores every completion deterministically with ``rpsdg.calculus`` or
``rpsdg.circuits``, computes mixed-group diagnostics (``reward_std > 0``), and writes
exact Halo Offline GRPO JSONL (``prompt``, ``completions``, ``rewards``) compatible with
``scripts/training/grpo/offline.py`` and Muse-Glimmer's ``reasoning_content`` template.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked as `python rpsdg/scripts/build_offline_grpo_dataset.py`.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rpsdg.prompts import DEFAULT_REASONING_EFFORT, make_inference_messages

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_WITNESS_LEAK_RE = re.compile(
    r"(?:Private\s+(?:compact\s+)?(?:strategy|elimination|causal|oracle)|DO NOT mention or quote this hint)",
    re.IGNORECASE,
)


def _has_witness_leak(messages: list[dict[str, Any]]) -> bool:
    return any(
        msg.get("role") in ("system", "user") and bool(_WITNESS_LEAK_RE.search(str(msg.get("content", ""))))
        for msg in messages
    )


def split_inline_think(reasoning_content: str, content: str) -> tuple[str, str]:
    """Ensure reasoning lives strictly in ``reasoning_content`` (never inline ``<think>`` in ``content``)."""
    rc = (reasoning_content or "").strip()
    ct = (content or "").strip()
    matches = _THINK_RE.findall(ct)
    if matches:
        extracted = "\n\n".join(m.strip() for m in matches if m.strip())
        if extracted:
            rc = f"{rc}\n\n{extracted}".strip() if rc else extracted
        ct = _THINK_RE.sub("", ct).strip()
    return rc, ct


def _normalize_prompt_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    domain = str(row.get("domain", "")).strip().lower()
    problem_spec = row.get("problem_spec")
    explicit_prompt = row.get("prompt")
    if isinstance(explicit_prompt, list) and explicit_prompt:
        out = [
            {"role": str(m.get("role", "")).strip(), "content": str(m.get("content", ""))}
            for m in explicit_prompt
            if str(m.get("role", "")).strip() != "assistant"
        ]
        if out and not _has_witness_leak(out):
            return out

    raw_msgs = row.get("messages")
    if isinstance(raw_msgs, list) and raw_msgs:
        out = []
        for msg in raw_msgs:
            role = str(msg.get("role", "")).strip()
            if role == "assistant":
                break
            out.append({"role": role, "content": str(msg.get("content", ""))})
        if out and not _has_witness_leak(out):
            return out

    if isinstance(problem_spec, dict) and domain in ("calculus", "circuits"):
        clean = make_inference_messages(problem_spec, domain=domain)
        return [{"role": str(m["role"]), "content": str(m["content"])} for m in clean]

    raise ValueError(
        f"Row {row.get('prompt_id')!r} has no clean witness-free 'prompt'/'messages' or rebuildable 'problem_spec'"
    )


def score_completion(
    domain: str,
    problem_spec: dict[str, Any],
    reasoning_content: str,
    content: str,
    *,
    format_bonus: float = 0.0,
    circuit_reward_mode: str = "shaped",
    calculus_timeout_s: float = 4.0,
) -> tuple[float, dict[str, Any]]:
    """Deterministically verify one completion and return ``(reward, details)``.

    - For ``calculus``: calls ``rpsdg.calculus.verify_calculus_response`` (exact ``d/dx F_hat - f == 0``).
      Returns ``1.0`` on verified antiderivative, ``format_bonus`` if parsed cleanly but wrong, else ``0.0``.
    - For ``circuits``: calls ``rpsdg.circuits.score_circuit_prediction``.
      * ``verdict``: ``1.0`` iff ``verdict_ok``, else ``0.0``.
      * ``certificate``: ``1.0`` iff ``strict_certificate_ok``, else ``0.0``.
      * ``shaped`` (default): ``1.0`` if ``strict_certificate_ok``, ``0.65`` if ``verdict_ok`` with
        incomplete/imperfect certificate, plus up to ``0.25 * elimination_coverage`` when all cited
        elimination steps are valid (never exceeding ``0.90`` without a strict certificate).
    """
    dom = domain.lower().strip()
    if dom in ("calculus", "integral", "integration"):
        from rpsdg.calculus import verify_calculus_response

        integrand = problem_spec.get("integrand_str") or problem_spec.get("integrand") or problem_spec.get("expr")
        if not integrand:
            raise ValueError("calculus problem_spec missing 'integrand_str'")
        res = verify_calculus_response(
            integrand,
            content,
            reasoning_text=reasoning_content,
            timeout_s=calculus_timeout_s,
        )
        details = res.to_dict()
        parsed = res.method != "parse_error"
        if res.ok:
            reward = 1.0
        elif format_bonus > 0.0 and parsed:
            reward = float(format_bonus)
        else:
            reward = 0.0
    elif dom in ("circuits", "circuit", "abductive_circuits"):
        from rpsdg.circuits import score_circuit_prediction

        res = score_circuit_prediction(problem_spec, content, reasoning_content=reasoning_content)
        details = res.to_dict()
        if circuit_reward_mode == "verdict":
            reward = 1.0 if res.verdict_ok else (float(format_bonus) if res.parsed_verdict is not None else 0.0)
        elif circuit_reward_mode == "certificate":
            reward = 1.0 if res.strict_certificate_ok else 0.0
        elif circuit_reward_mode == "shaped":
            if res.strict_certificate_ok:
                reward = 1.0
            elif res.verdict_ok:
                bonus = 0.25 * float(res.elimination_coverage) if res.all_steps_valid else 0.0
                reward = min(0.90, 0.65 + bonus)
            else:
                step_credit = 0.20 * float(res.elimination_coverage) if (res.all_steps_valid and res.n_valid_steps > 0) else 0.0
                parse_credit = float(format_bonus) if res.parsed_verdict is not None else 0.0
                reward = max(step_credit, parse_credit)
        else:
            raise ValueError(f"Unknown circuit_reward_mode {circuit_reward_mode!r}")
    else:
        raise ValueError(f"Unknown domain {domain!r}; expected 'calculus' or 'circuits'")

    if not math.isfinite(reward):
        raise ValueError(f"Non-finite reward {reward!r} for domain={domain!r}")
    return float(reward), details


def build_offline_grpo_dataset(
    input_paths: list[Path],
    output_path: Path,
    *,
    keep_degenerate: bool = False,
    min_group_size: int = 2,
    format_bonus: float = 0.0,
    circuit_reward_mode: str = "shaped",
    strip_inline_think: bool = True,
) -> dict[str, Any]:
    """Score rollout groups and write Halo Offline GRPO JSONL."""
    total_rows = 0
    written_rows = 0
    dropped_small = 0
    dropped_degenerate = 0
    all_correct_groups = 0
    all_wrong_groups = 0
    mixed_groups = 0
    total_completions = 0
    total_correct = 0
    by_domain: dict[str, dict[str, int]] = defaultdict(
        lambda: {"groups": 0, "mixed": 0, "all_correct": 0, "all_wrong": 0, "completions": 0, "correct": 0}
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out_fh:
        for path in input_paths:
            with path.open("r", encoding="utf-8") as in_fh:
                for line_no, line in enumerate(in_fh, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    total_rows += 1
                    row = json.loads(line)
                    domain = str(row.get("domain", "")).strip()
                    problem_spec = row.get("problem_spec")
                    if not isinstance(problem_spec, dict):
                        raise ValueError(f"{path}:{line_no}: missing dict 'problem_spec'")
                    prompt_msgs = _normalize_prompt_messages(row)
                    raw_completions = row.get("completions")
                    if not isinstance(raw_completions, list):
                        raise ValueError(f"{path}:{line_no}: missing list 'completions'")

                    scored_completions: list[list[dict[str, str]]] = []
                    rewards: list[float] = []
                    n_exact_correct = 0
                    for comp in raw_completions:
                        if isinstance(comp, list) and comp and isinstance(comp[0], dict):
                            comp_msg = comp[0]
                        elif isinstance(comp, dict):
                            comp_msg = comp
                        else:
                            continue
                        rc = str(comp_msg.get("reasoning_content", "") or "")
                        ct = str(comp_msg.get("content", "") or "")
                        if strip_inline_think:
                            rc, ct = split_inline_think(rc, ct)
                        if not ct:
                            continue
                        reward, details = score_completion(
                            domain,
                            problem_spec,
                            rc,
                            ct,
                            format_bonus=format_bonus,
                            circuit_reward_mode=circuit_reward_mode,
                        )
                        is_exact = bool(details.get("ok", details.get("verdict_ok", False)))
                        if is_exact:
                            n_exact_correct += 1
                        scored_completions.append(
                            [
                                {
                                    "role": "assistant",
                                    "reasoning_content": rc,
                                    "content": ct,
                                }
                            ]
                        )
                        rewards.append(reward)

                    if len(scored_completions) < min_group_size:
                        dropped_small += 1
                        continue

                    r_std = statistics.pstdev(rewards) if len(rewards) > 1 else 0.0
                    is_mixed = r_std > 1e-9
                    d_stats = by_domain[domain]
                    d_stats["groups"] += 1
                    d_stats["completions"] += len(rewards)
                    d_stats["correct"] += n_exact_correct
                    total_completions += len(rewards)
                    total_correct += n_exact_correct

                    if is_mixed:
                        mixed_groups += 1
                        d_stats["mixed"] += 1
                    elif n_exact_correct == len(rewards):
                        all_correct_groups += 1
                        d_stats["all_correct"] += 1
                    else:
                        all_wrong_groups += 1
                        d_stats["all_wrong"] += 1

                    if not is_mixed and not keep_degenerate:
                        dropped_degenerate += 1
                        continue

                    out_record = {
                        "prompt": prompt_msgs,
                        "completions": scored_completions,
                        "rewards": rewards,
                        "reasoning_effort": str(row.get("reasoning_effort") or DEFAULT_REASONING_EFFORT),
                    }
                    out_fh.write(json.dumps(out_record, ensure_ascii=False) + "\n")
                    written_rows += 1

    evaluated_groups = mixed_groups + all_correct_groups + all_wrong_groups
    summary: dict[str, Any] = {
        "input_files": [str(p) for p in input_paths],
        "output_path": str(output_path),
        "total_input_groups": total_rows,
        "evaluated_groups": evaluated_groups,
        "written_groups": written_rows,
        "dropped_small_groups": dropped_small,
        "dropped_degenerate_groups": dropped_degenerate,
        "mixed_groups": mixed_groups,
        "mixed_group_rate": round(mixed_groups / evaluated_groups, 4) if evaluated_groups else 0.0,
        "all_correct_groups": all_correct_groups,
        "all_wrong_groups": all_wrong_groups,
        "total_completions": total_completions,
        "overall_pass_rate": round(total_correct / total_completions, 4) if total_completions else 0.0,
        "by_domain": {k: dict(v) for k, v in sorted(by_domain.items())},
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Halo Offline GRPO JSONL from Self-RPSDG rollouts.")
    parser.add_argument("--input", dest="inputs", nargs="+", required=True, help="Candidate completion JSONL file(s).")
    parser.add_argument("--output", required=True, help="Output Halo Offline GRPO JSONL path.")
    parser.add_argument("--stats-output", default="", help="Optional JSON path for dataset summary stats.")
    parser.add_argument("--keep-degenerate", action="store_true", help="Keep groups with reward_std == 0.")
    parser.add_argument("--min-group-size", type=int, default=2, help="Minimum valid completions per group.")
    parser.add_argument("--format-bonus", type=float, default=0.0, help="Optional partial reward for parsed wrong answers.")
    parser.add_argument(
        "--circuit-reward-mode",
        choices=("shaped", "verdict", "certificate"),
        default="shaped",
        help="Reward function for abductive circuits (default: shaped).",
    )
    parser.add_argument("--no-strip-inline-think", action="store_true", help="Disable moving <think> into reasoning_content.")
    args = parser.parse_args(argv)

    summary = build_offline_grpo_dataset(
        [Path(p) for p in args.inputs],
        Path(args.output),
        keep_degenerate=args.keep_degenerate,
        min_group_size=args.min_group_size,
        format_bonus=args.format_bonus,
        circuit_reward_mode=args.circuit_reward_mode,
        strip_inline_think=not args.no_strip_inline_think,
    )
    if args.stats_output:
        stats_path = Path(args.stats_output)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
