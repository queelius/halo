"""Exact Muse-Glimmer-30B chat formatters and Self-RPSDG narration prompts.

Follows Halo's ``jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja`` contract:
- Always provides an explicit fixed ``system`` message (no date drift).
- Assistant turns store chain-of-thought in ``reasoning_content`` (rendered as ``to=self``)
  and concise final answers in ``content`` (rendered as ``to=user``) — NEVER inline ``<think>``
  tags inside ``content``.
"""

from __future__ import annotations

import re
from typing import Any

from .calculus import DiffTrace, extract_boxed, render_compact_witness, render_diff_tree_for_narrator
from .circuits import Circuit, Observation, format_verdict_box, render_circuit_elimination_witness

DEFAULT_REASONING_EFFORT = "medium"

CALCULUS_SYSTEM_PROMPT = (
    "You are an expert mathematician specializing in symbolic integration. "
    "Compute the indefinite integral cleanly and accurately. "
    "Work through your step-by-step derivation carefully, and present your concise final "
    "antiderivative inside \\boxed{... + C} using standard LaTeX (use \\ln for natural logarithm)."
)

CIRCUIT_SYSTEM_PROMPT = (
    "You are an expert hardware verification engineer performing single stuck-at fault diagnosis "
    "on combinational Boolean circuits.\n"
    "Fault model: Either the circuit is fault-free (`NO_FAULT`), or exactly ONE gate G is stuck at 0 (`G@0`) "
    "or stuck at 1 (`G@1`). Output bits marked `?` are unobserved/masked sensors.\n\n"
    "Output protocol (keep reasoning concise — under 600 tokens):\n"
    "1. Group eliminations by observation and emit one compact line per eliminated rival fault:\n"
    "   ELIMINATE <fault> VIA obs <id>: predicts <pred_bits> != observed <obs_bits>\n"
    "2. Briefly verify the surviving fault(s) against all observations (1-2 lines).\n"
    "3. End with the exact surviving hypothesis set inside \\boxed{...}:\n"
    "   - Unique fault h: \\boxed{h}\n"
    "   - Multiple indistinguishable faults: \\boxed{AMBIGUOUS: h1, h2, ...}"
)

CALCULUS_NARRATOR_SYSTEM = (
    "You are an expert calculus author converting a verified symbolic reverse witness (F -> f) "
    "into a crystal-clear, natural forward-solving integration solution (f -> F).\n\n"
    "CRITICAL RULES:\n"
    "1. Write strictly in the FORWARD problem-solving register: motivate every substitution, "
    "integration-by-parts choice, partial-fraction decomposition, or algebraic rewrite purely from "
    "the visible structure of the integrand f(x).\n"
    "2. NEVER reveal hindsight or mention that you already know F(x), reversed a derivative, "
    "or received any hint, witness, target antiderivative, or differentiation tree.\n"
    "3. Keep every algebraic step mathematically valid, self-contained, and concise (4-12 clear steps).\n"
    "4. End with the exact final antiderivative inside \\boxed{... + C} in clean LaTeX "
    "(use \\ln for natural logarithm), mathematically equivalent to F(x) + C."
)

CIRCUIT_NARRATOR_SYSTEM = (
    "You are an expert hardware verification engineer writing a concise, forward-discovered "
    "fault diagnosis proof for a combinational Boolean circuit.\n\n"
    "CRITICAL RULES:\n"
    "1. KEEP YOUR RESPONSE CONCISE (under 600 tokens total). Do NOT write lengthy gate-by-gate prose for every rival.\n"
    "2. Write strictly in the FORWARD diagnostic register: motivate each group of eliminations from the observations. "
    "NEVER mention any private hint, witness, or known verdict.\n"
    "3. For every inconsistent rival fault, emit one exact line:\n"
    "   ELIMINATE <fault> VIA obs <id>: predicts <pred_bits> != observed <obs_bits>\n"
    "4. State why the surviving fault(s) match all observations in 1-2 brief sentences.\n"
    "5. End with the exact surviving fault set inside \\boxed{...}:\n"
    "   - Unique fault: \\boxed{h}\n"
    "   - Multiple indistinguishable faults: \\boxed{AMBIGUOUS: h1, h2, ...}\n\n"
    "Format example:\n"
    "Observation 1 (inputs=1010, observed=11) rules out inconsistent faults:\n"
    "ELIMINATE NO_FAULT VIA obs 1: predicts 10 != observed 11\n"
    "ELIMINATE G_a1@0 VIA obs 1: predicts 00 != observed 11\n"
    "Observation 2 (inputs=0110, observed=01) rules out the remaining rivals:\n"
    "ELIMINATE G_b2@1 VIA obs 2: predicts 11 != observed 01\n"
    "Only `G_a1@1` matches both observations.\n"
    "\\boxed{G_a1@1}"
)

_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


def infer_domain(row: dict[str, Any]) -> str:
    """Infer 'calculus' or 'circuits' from row metadata/keys."""
    dom = row.get("domain")
    if dom in ("calculus", "circuits"):
        return str(dom)
    if "integrand_latex" in row or "integrand_str" in row:
        return "calculus"
    if "circuit" in row and "observations" in row:
        return "circuits"
    raise ValueError(f"Cannot infer RPSDG domain from row keys: {sorted(row.keys())}")


def make_calculus_user_prompt(integrand_latex: str) -> str:
    return f"Evaluate the indefinite integral:\n$$\n\\int \\left({integrand_latex}\\right) dx\n$$"


def make_circuit_user_prompt(
    circuit_or_row: Circuit | dict[str, Any],
    observations: list[Observation] | list[dict[str, Any]] | None = None,
) -> str:
    if isinstance(circuit_or_row, dict) and "circuit" in circuit_or_row and observations is None:
        c = Circuit.from_dict(circuit_or_row["circuit"])
        obs_list = [Observation.from_dict(o) for o in circuit_or_row["observations"]]
    else:
        c = circuit_or_row if isinstance(circuit_or_row, Circuit) else Circuit.from_dict(circuit_or_row)
        assert observations is not None
        obs_list = [o if isinstance(o, Observation) else Observation.from_dict(o) for o in observations]

    obs_lines = [f"  obs {o.obs_id}: inputs={o.inputs} -> observed outputs={o.outputs}" for o in obs_list]
    faults = c.all_faults()
    return (
        "Diagnose the following combinational Boolean circuit under the single stuck-at fault model:\n\n"
        f"{c.render_text()}\n\n"
        "Observations (bit order matches primary outputs; `?` = masked sensor):\n"
        + "\n".join(obs_lines)
        + "\n\n"
        f"Candidate fault space ({len(faults)} hypotheses): {', '.join(faults)}\n\n"
        "Determine the exact surviving fault set consistent with all observations."
    )


def make_inference_messages(
    row: dict[str, Any],
    *,
    domain: str | None = None,
) -> list[dict[str, str]]:
    """Build [system, user] messages for Muse-Glimmer-30B inference/eval."""
    dom = domain or infer_domain(row)
    if dom == "calculus":
        return [
            {"role": "system", "content": CALCULUS_SYSTEM_PROMPT},
            {"role": "user", "content": make_calculus_user_prompt(row["integrand_latex"])},
        ]
    if dom == "circuits":
        return [
            {"role": "system", "content": CIRCUIT_SYSTEM_PROMPT},
            {"role": "user", "content": make_circuit_user_prompt(row)},
        ]
    raise ValueError(f"Unsupported domain: {dom}")


def split_reasoning_and_content(raw_text: str, domain: str) -> tuple[str, str]:
    """Split a full narrated trace into clean (reasoning_content, final_content) with ZERO <think> tags.

    Used when converting narrated text (or single-channel teacher outputs) into Muse-Glimmer's
    native ``reasoning_content`` (to=self) + concise ``content`` (to=user) schema.
    """
    text = raw_text.strip()
    if not text:
        return "", ""

    # If the narrator already emitted <think>...</think>, separate cleanly and strip tags
    m_think = _THINK_TAG_RE.search(text)
    if m_think:
        reasoning = m_think.group(1).strip()
        after = _THINK_TAG_RE.sub("", text).strip()
        if after:
            return reasoning, after

    boxed = extract_boxed(text)
    if boxed is None:
        return "", text

    # Build a crisp final user-facing content while placing the full derivation in reasoning_content
    if domain == "calculus":
        # Strip any accidental trailing "+ C" duplication inside \boxed
        final_box = f"\\boxed{{{boxed}}}" if ("+ C" in boxed or "+ c" in boxed) else f"\\boxed{{{boxed} + C}}"
        final_content = f"The indefinite integral is:\n$$\n{final_box}\n$$"
        return text, final_content

    if domain == "circuits":
        # Keep the concise final verdict line + boxed verdict in content; keep full elimination proof in reasoning_content
        final_box = f"\\boxed{{{boxed}}}"
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        summary_line = ""
        for ln in reversed(lines):
            if r"\boxed{" not in ln and not ln.upper().startswith("ELIMINATE "):
                summary_line = ln
                break
        final_content = f"{summary_line}\n{final_box}".strip() if summary_line else final_box
        return text, final_content

    return text, f"\\boxed{{{boxed}}}"


def make_sft_messages(
    row: dict[str, Any],
    *,
    reasoning_content: str,
    content: str,
    domain: str | None = None,
) -> list[dict[str, str]]:
    """Build Muse-Glimmer-30B [system, user, assistant(reasoning_content, content)] messages.

    Strictly forbids inline ``<think>`` tags inside ``content``.
    """
    clean_reasoning = _THINK_TAG_RE.sub(r"\1", reasoning_content).strip()
    clean_content = _THINK_TAG_RE.sub("", content).strip()
    if "<think>" in clean_content.lower() or "</think>" in clean_content.lower():
        raise ValueError("Inline <think> tags are forbidden in Muse-Glimmer assistant content")

    msgs = make_inference_messages(row, domain=domain)
    assistant_msg: dict[str, str] = {"role": "assistant", "content": clean_content}
    if clean_reasoning:
        assistant_msg["reasoning_content"] = clean_reasoning
    msgs.append(assistant_msg)
    return msgs


def format_muse_glimmer_sft_record(
    row: dict[str, Any],
    *,
    reasoning_content: str,
    content: str,
    arm: str = "self_rpsdg",
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    domain: str | None = None,
) -> dict[str, Any]:
    """Build one Halo-ready Muse-Glimmer-30B SFT JSONL record."""
    dom = domain or infer_domain(row)
    return {
        "problem_id": row["problem_id"],
        "domain": dom,
        "arm": arm,
        "reasoning_effort": reasoning_effort,
        "messages": make_sft_messages(
            row,
            reasoning_content=reasoning_content,
            content=content,
            domain=dom,
        ),
    }


def make_self_rpsdg_narration_messages(
    row: dict[str, Any],
    *,
    domain: str | None = None,
    style: str = "compact",
) -> list[dict[str, str]]:
    """Build [system, user] messages instructing the model to invert a verified symbolic witness.

    Supported styles:
      - Calculus: ``"compact"`` (default, ~100-tok structural witness), ``"full_tree"``, ``"star_answer_only"``
      - Circuits: ``"elim_witness"`` / ``"compact"`` (default, discriminative elimination witness),
        ``"causal_trace"``, ``"star_label_only"``
    """
    dom = domain or infer_domain(row)

    if dom == "calculus":
        integrand_latex = row["integrand_latex"]
        if style == "compact":
            witness = row.get("compact_witness")
            if not witness:
                witness = render_compact_witness(DiffTrace.from_row(row))
            user_msg = (
                "Problem to solve in the forward direction:\n"
                f"$$\n\\int \\left({integrand_latex}\\right) dx\n$$\n\n"
                "Private compact strategy witness (DO NOT mention or quote this hint in your response):\n"
                f"```text\n{witness}\n```\n\n"
                "Write a concise, clean forward step-by-step integration solution ending with \\boxed{... + C}."
            )
        elif style == "full_tree":
            tree_text = render_diff_tree_for_narrator(DiffTrace.from_row(row))
            user_msg = (
                "Problem to solve in the forward direction:\n"
                f"$$\n\\int \\left({integrand_latex}\\right) dx\n$$\n\n"
                "Private symbolic derivation reference (DO NOT mention or quote this reference in your response):\n"
                f"```text\n{tree_text}\n```\n\n"
                "Write the clean forward step-by-step integration solution ending with \\boxed{... + C}."
            )
        elif style == "star_answer_only":
            user_msg = (
                "Problem to solve in the forward direction:\n"
                f"$$\n\\int \\left({integrand_latex}\\right) dx\n$$\n\n"
                "Private known final answer (DO NOT mention or quote this hint in your response):\n"
                f"$$\nF(x) = {row['antiderivative_latex']}\n$$\n\n"
                "Write the clean forward step-by-step integration solution ending with \\boxed{... + C}."
            )
        else:
            raise ValueError(f"Unknown calculus narration style: {style}")
        return [
            {"role": "system", "content": CALCULUS_NARRATOR_SYSTEM},
            {"role": "user", "content": user_msg},
        ]

    if dom == "circuits":
        base_prompt = make_circuit_user_prompt(row)
        if style in ("compact", "elim_witness"):
            witness = row.get("compact_witness") or render_circuit_elimination_witness(row)
            user_msg = (
                f"{base_prompt}\n\n"
                "Private diagnostic elimination witness (DO NOT mention or quote this hint):\n"
                f"{witness}\n\n"
                "Write a clean forward diagnostic proof with exact ELIMINATE lines and final \\boxed{...}."
            )
        elif style == "causal_trace":
            verdict = format_verdict_box(row["survivors"])
            trace_lines: list[str] = []
            for fault, obs_traces in row.get("causal_traces", {}).items():
                trace_lines.append(f"Forward propagation for {fault}:")
                for tr in obs_traces:
                    gv = ", ".join(f"{k}={v}" for k, v in tr["gate_values"].items())
                    trace_lines.append(f"  obs {tr['obs_id']} (in={tr['inputs']}): {gv} -> out={tr['predicted']}")
            user_msg = (
                f"{base_prompt}\n\n"
                "Private ground-truth verdict and forward propagation trace (DO NOT mention this hint):\n"
                f"Verdict: {verdict}\n"
                + "\n".join(trace_lines)
                + "\n\nWrite the complete forward diagnostic proof with ELIMINATE lines and final \\boxed{...}."
            )
        elif style == "star_label_only":
            verdict = format_verdict_box(row["survivors"])
            user_msg = (
                f"{base_prompt}\n\n"
                f"Private ground-truth verdict (DO NOT mention this hint): {verdict}\n"
                "Write the complete forward diagnostic proof with ELIMINATE lines and final \\boxed{...}."
            )
        else:
            raise ValueError(f"Unknown circuit narration style: {style}")
        return [
            {"role": "system", "content": CIRCUIT_NARRATOR_SYSTEM},
            {"role": "user", "content": user_msg},
        ]

    raise ValueError(f"Unsupported domain: {dom}")
