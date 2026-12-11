"""Comprehensive CPU verification suite for the Self-RPSDG (Muse-Glimmer-30B) Stage 0 package.

Covers:
1. Calculus generator determinism/disjointness, 142/142 OOD zero-ANTLR verification,
   false-positive rejections, hindsight-leak detection, and OOD contamination dedup.
2. Abductive circuit generator topology disjointness, counterfactual/ambiguity triplets,
   deterministic certificates, and corrupted/incomplete verdict rejections.
3. Actual Jinja rendering through ``jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja``,
   LoRA regex text-tower isolation, YAML config guardrail/schema checks, and train/eval parity.
4. End-to-end CLI tests for ``build_sft_dataset.py``, ``build_offline_grpo_dataset.py``,
   ``rpsdg/eval.py --score-predictions``, and static/AST audit of ``rpsdg/modal/run_modal.py``.
5. Competition hygiene checks (zero symlinks, <10MB files, zero hardcoded user paths,
   zero core Halo/lockfile edits, zero secret patterns).
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import jinja2
import pytest
import sympy as sp
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]

from rpsdg.calculus import (
    DEFAULT_OOD_PATH,
    canonical_integrand_key,
    check_train_ood_leakage,
    detect_hindsight_leak,
    extract_boxed,
    generate_calculus_split,
    latex_to_sympy_str,
    load_ood_integrals,
    ood_dedup_keys,
    parse_candidate_expr,
    scalar_invariant_key,
    verify_antiderivative,
    verify_calculus_response,
)
from rpsdg.circuits import (
    build_deterministic_certificate,
    format_verdict_box,
    generate_circuit_split,
    score_circuit_prediction,
)
from rpsdg.eval import load_eval_split, score_predictions_file
from rpsdg.prompts import (
    DEFAULT_REASONING_EFFORT,
    format_muse_glimmer_sft_record,
    make_inference_messages,
    make_self_rpsdg_narration_messages,
    make_sft_messages,
    split_reasoning_and_content,
)
from rpsdg.scripts.build_offline_grpo_dataset import build_offline_grpo_dataset
from rpsdg.scripts.build_sft_dataset import build_sft_dataset

MUSE_TEMPLATE_PATH = REPO_ROOT / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
CONFIG_DIR = REPO_ROOT / "rpsdg/configs"
MODAL_LAUNCHER_PATH = REPO_ROOT / "rpsdg/modal/run_modal.py"


# ---------------------------------------------------------------------------
# 1. Calculus & 142 OOD Integrals
# ---------------------------------------------------------------------------


def test_ood_142_integrals_all_verify_without_antlr(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every single one of the 142 OOD integrals must verify using pure-Python LaTeX->SymPy (no antlr4)."""
    # Ensure sympy.parsing.latex.parse_latex cannot be relied upon.
    monkeypatch.setitem(sys.modules, "sympy.parsing.latex", None)

    ood = load_ood_integrals(DEFAULT_OOD_PATH)
    assert len(ood) == 142

    failures: list[str] = []
    for row in ood:
        # Test verifying the LaTeX antiderivative string directly via zero-ANTLR parser.
        cand_latex = row["antiderivative_latex"]
        converted = latex_to_sympy_str(cand_latex)
        assert converted, f"Empty conversion for {row['problem_id']}"
        res = verify_antiderivative(row["integrand_str"], cand_latex, timeout_s=4.0)
        if not res.ok:
            failures.append(f"{row['problem_id']}: {res.method} ({res.reason}) | {cand_latex}")
    assert not failures, f"Failed {len(failures)}/142 OOD integrals:\n" + "\n".join(failures[:10])


def test_calculus_false_positive_rejections() -> None:
    """Verifier must reject wrong signs, missing factors, |x| sign flips, forbidden atoms, and bad LaTeX."""
    # Wrong sign
    assert not verify_antiderivative("cos(x)", r"-\sin(x) + C").ok
    # Missing constant factor
    assert not verify_antiderivative("2*x", r"\frac{x^2}{2} + C").ok
    assert not verify_antiderivative("cos(2*x)", r"\sin(2x) + C").ok
    # |x| sign flip: d/dx |x| = sign(x) != 1 on negative reals
    assert not verify_antiderivative("1", r"|x| + C").ok
    assert not verify_antiderivative("x", r"\frac{x|x|}{2} + C").ok
    # Forbidden constructs (unevaluated Integral / extra free symbol / infinity)
    res_int = verify_antiderivative("exp(-x**2)", sp.Integral(sp.exp(-sp.Symbol("x", real=True) ** 2), sp.Symbol("x", real=True)))
    assert not res_int.ok and res_int.method == "forbidden"
    res_sym = verify_antiderivative("2*x", "a*x**2")
    assert not res_sym.ok and res_sym.method == "forbidden"
    # Invalid LaTeX & missing boxed
    assert parse_candidate_expr(r"\frac{1}{") is None
    res_nobox = verify_calculus_response("2*x", "The answer is x^2 + C")
    assert not res_nobox.ok and res_nobox.method == "parse_error"
    # Valid tricky LaTeX still passes
    assert verify_antiderivative("1/x", r"\ln|x| + C").ok
    assert verify_antiderivative("2/(3*x**(1/3))", r"\sqrt[3]{x^2} + C").ok


def test_calculus_split_determinism_disjointness_and_zero_ood_leakage() -> None:
    t1 = generate_calculus_split("train", {2: 4, 3: 4, 4: 4}, seed=42, exclude_ood=True)
    t2 = generate_calculus_split("train", {2: 4, 3: 4, 4: 4}, seed=42, exclude_ood=True)
    assert [(r["problem_id"], r["canonical_key"]) for r in t1] == [(r["problem_id"], r["canonical_key"]) for r in t2]

    val = generate_calculus_split("val", {2: 3, 3: 3, 4: 3}, seed=42, exclude_ood=True)
    fresh = generate_calculus_split("fresh", {3: 3, 4: 3, 5: 3}, seed=42, exclude_ood=True)

    # Disjoint problem IDs & zero OOD leakage (both canonical and scalar-invariant)
    assert set(r["problem_id"] for r in t1).isdisjoint(r["problem_id"] for r in val)
    assert set(r["problem_id"] for r in t1).isdisjoint(r["problem_id"] for r in fresh)
    assert check_train_ood_leakage(t1)["clean"] is True
    assert check_train_ood_leakage(fresh)["clean"] is True

    # Intentional canonical + scalar-multiple leak must be caught!
    ood_row = load_ood_integrals()[0]
    leaky_exact = [{"problem_id": "leak_exact", "domain": "calculus", "integrand_str": ood_row["integrand_str"]}]
    res_exact = check_train_ood_leakage(leaky_exact)
    assert not res_exact["clean"] and res_exact["canonical_overlap"] == 1

    leaky_scaled = [{"problem_id": "leak_scaled", "domain": "calculus", "integrand_str": f"7*({ood_row['integrand_str']})"}]
    res_scaled = check_train_ood_leakage(leaky_scaled)
    assert not res_scaled["clean"] and res_scaled["scalar_overlap"] == 1


def test_hindsight_leak_detector() -> None:
    assert detect_hindsight_leak("Using the target antiderivative we differentiate...") is not None
    assert detect_hindsight_leak("Working backwards from the given answer, notice...") is not None
    assert detect_hindsight_leak("From the provided witness, let u = x^2 + 1.") is not None
    assert detect_hindsight_leak("Let u = x^2 + 1, so du = 2x dx. Integrating gives \\boxed{\\ln(x^2+1) + C}.") is None


def test_hindsight_leak_to_self_reasoning_channel_patterns(tmp_path: Path) -> None:
    """Regression test for Arm 2 v1 failure: catch all witness/hint patterns inside `to=self` reasoning_content."""
    leaky_phrases = [
        "We have private witness. Need produce ELIMINATE lines.",
        "Check the witness carefully before writing the proof.",
        "Emit ELIMINATE lines matching witness exactly.",
        "The witness says verdict G_j5@1.",
        "The witness gives us the substitution.",
        "Copy the witness table directly.",
        "Using the private hint to skip simulation.",
        "Following the hint directly.",
        "Since the hint says u = x^2 + 1.",
        "Consult the oracle output first.",
        "Working backward from the answer gives x^2.",
        "Working backwards from the answer is faster.",
        "We know the answer is sin(x) + C.",
    ]
    for phrase in leaky_phrases:
        assert detect_hindsight_leak(phrase) is not None, f"Failed to detect leak in: {phrase!r}"

    # Verify build_sft_dataset drops a row whose leak appears ONLY in `reasoning_content` (`to=self`)
    # even when visible `content` (`to=user`) is 100% clean and mathematically verified!
    calc_row = generate_calculus_split("train", {2: 1}, seed=77, exclude_ood=True)[0]
    raw_in = tmp_path / "to_self_leak.jsonl"
    raw_in.write_text(
        json.dumps(
            {
                "prompt_id": calc_row["problem_id"],
                "domain": "calculus",
                "reasoning_effort": "medium",
                "prompt": make_inference_messages(calc_row),
                "problem_spec": calc_row,
                "completions": [
                    {
                        "reasoning_content": "We have private witness. The witness says integrate directly.",
                        "content": f"Therefore, the antiderivative is $\\boxed{{{calc_row['antiderivative_latex']} + C}}$.",
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_sft = tmp_path / "filtered_sft.jsonl"
    summary = build_sft_dataset([raw_in], out_sft, ood_path=DEFAULT_OOD_PATH, verify=True, reject_hindsight=True)
    assert summary["counters"]["dropped_hindsight_leak"] == 1
    assert summary["total_written"] == 0


def test_forward_causal_circuit_certificate_structure_and_cleanliness() -> None:
    """Regression test: build_deterministic_certificate emits genuine forward simulation in `to=self`
    and clean ELIMINATE + boxed verdict in `to=user`, with 0% witness language."""
    rows = generate_circuit_split("test", count=6, seed=137)
    for row in rows:
        rc, ct = build_deterministic_certificate(
            row["circuit"], row["observations"], row["eliminations"], row["survivors"]
        )
        # Forward gate-by-gate simulation markers in reasoning_content (to=self)
        assert "NO_FAULT:" in rc
        assert "Remaining after obs" in rc
        assert "flip(" in rc or "Same-as-NO_FAULT" in rc
        # Clean certificate lines and boxed verdict in content (to=user)
        assert "ELIMINATE " in ct
        assert extract_boxed(ct) is not None
        # Zero witness/hindsight language in BOTH channels
        assert detect_hindsight_leak(rc) is None, f"Witness leak in circuit rc: {rc[:200]}"
        assert detect_hindsight_leak(ct) is None, f"Witness leak in circuit ct: {ct[:200]}"
        assert "<think>" not in ct.lower() and "</think>" not in ct.lower()
        # Strict verifier passes 100%
        res = score_circuit_prediction(row, ct, reasoning_content=rc)
        assert res.verdict_ok is True
        assert res.strict_certificate_ok is True
        assert res.all_steps_valid is True
        assert res.elimination_coverage == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 2. Abductive Circuits
# ---------------------------------------------------------------------------


def test_circuit_splits_disjointness_triplets_and_certificates() -> None:
    train = generate_circuit_split("train", count=6, seed=42)
    train_topos = {r["topology_hash"] for r in train}

    test_rows = generate_circuit_split("test", count=9, seed=42, forbidden_topos=train_topos)
    test_topos = {r["topology_hash"] for r in test_rows}
    assert train_topos.isdisjoint(test_topos)

    extrap = generate_circuit_split("extrap", count=4, seed=42, forbidden_topos=train_topos | test_topos)
    extrap_topos = {r["topology_hash"] for r in extrap}
    assert (train_topos | test_topos).isdisjoint(extrap_topos)

    fresh = generate_circuit_split("fresh", count=8, seed=99, forbidden_topos=train_topos | test_topos | extrap_topos)
    assert (train_topos | test_topos | extrap_topos).isdisjoint({r["topology_hash"] for r in fresh})

    # Verify counterfactual + ambiguity triplet invariants on test split
    by_trip: dict[str, dict[str, dict[str, Any]]] = {}
    for row in test_rows:
        by_trip.setdefault(row["triplet_id"], {})[row["variant"]] = row
    assert len(by_trip) == 3
    for tid, trip in by_trip.items():
        assert set(trip.keys()) == {"cf_a", "cf_b", "ambig"}
        sa = trip["cf_a"]["survivors"]
        sb = trip["cf_b"]["survivors"]
        sc = trip["ambig"]["survivors"]
        assert len(sa) == 1 and len(sb) == 1 and sa != sb, f"Broken CF pair in {tid}"
        assert len(sc) >= 2 and sa[0] in sc and sb[0] in sc, f"Broken ambiguity in {tid}"

    # Verify deterministic certificates pass strictly & corrupted/incomplete responses fail
    for row in test_rows[:3]:
        rc, ct = build_deterministic_certificate(
            row["circuit"], row["observations"], row["eliminations"], row["survivors"]
        )
        ok_res = score_circuit_prediction(row, ct, reasoning_content=rc)
        assert ok_res.verdict_ok is True
        assert ok_res.strict_certificate_ok is True
        assert ok_res.all_steps_valid is True
        assert ok_res.elimination_coverage == pytest.approx(1.0)

        # Verdict-only (no ELIMINATE lines): verdict_ok=True, strict_certificate_ok=False
        verdict_only = score_circuit_prediction(row, format_verdict_box(row["survivors"]), reasoning_content="")
        assert verdict_only.verdict_ok is True
        assert verdict_only.strict_certificate_ok is False
        assert verdict_only.elimination_coverage == 0.0

        # Corrupted verdict: pick a rival fault instead of true survivor
        rivals = [f for f in set(el["fault"] for el in row["eliminations"])]
        wrong_box = format_verdict_box([rivals[0]])
        bad_res = score_circuit_prediction(row, wrong_box, reasoning_content=rc)
        assert bad_res.verdict_ok is False
        assert bad_res.strict_certificate_ok is False

        # Fabricated ELIMINATE step trying to eliminate the true survivor must fail all_steps_valid
        obs0 = row["observations"][0]
        fake_step = f"ELIMINATE {row['survivors'][0]} VIA obs {obs0['obs_id']}: predicts 000 != observed {obs0['outputs']}"
        fab_res = score_circuit_prediction(row, ct, reasoning_content=rc + "\n" + fake_step)
        assert fab_res.all_steps_valid is False
        assert fab_res.strict_certificate_ok is False


# ---------------------------------------------------------------------------
# 3. Muse-Glimmer-30B Jinja Template Rendering & YAML Config Guardrails
# ---------------------------------------------------------------------------


def _render_muse_glimmer(messages: list[dict[str, Any]], *, reasoning_effort: str | None = None, add_generation_prompt: bool = False) -> str:
    env = jinja2.Environment(autoescape=False)
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(RuntimeError(msg))
    tmpl = env.from_string(MUSE_TEMPLATE_PATH.read_text(encoding="utf-8"))
    kwargs: dict[str, Any] = {
        "bos_token": "<|begin_of_text|>",
        "messages": messages,
        "add_generation_prompt": add_generation_prompt,
    }
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    return tmpl.render(**kwargs)


def test_muse_glimmer_jinja_template_rendering_and_no_date_leak() -> None:
    calc_row = generate_calculus_split("train", {2: 1}, seed=42)[0]
    rec = format_muse_glimmer_sft_record(
        calc_row,
        reasoning_content="Observe u-substitution u = x. Differentiate to double check.",
        content=f"The indefinite integral is:\n$$\n\\boxed{{{calc_row['antiderivative_latex']} + C}}\n$$",
        reasoning_effort="medium",
    )
    rendered = _render_muse_glimmer(rec["messages"], reasoning_effort=rec["reasoning_effort"])

    # Reasoning span rendered as `to=self ... <|eom|>`
    assert "<|start|>assistant to=self<|message|>Observe u-substitution" in rendered
    assert "<|eom|><|start|>assistant to=user<|message|>The indefinite integral is:" in rendered
    assert rendered.endswith("<|eot|>")
    # Zero <think> tags anywhere in rendered text or assistant content
    assert "<think>" not in rendered.lower()
    assert "</think>" not in rendered.lower()
    # Explicit reasoning strength injected, and ZERO date leak!
    assert "Reasoning strength: medium." in rendered
    assert "Current date:" not in rendered
    assert "2026-" not in rendered

    # Circuits rendering also uses to=self / to=user cleanly
    circ_row = generate_circuit_split("train", count=1, seed=42)[0]
    rc, ct = build_deterministic_certificate(
        circ_row["circuit"], circ_row["observations"], circ_row["eliminations"], circ_row["survivors"]
    )
    circ_rec = format_muse_glimmer_sft_record(circ_row, reasoning_content=rc, content=ct, reasoning_effort="medium")
    circ_rendered = _render_muse_glimmer(circ_rec["messages"], reasoning_effort="medium")
    assert "<|start|>assistant to=self<|message|>" in circ_rendered
    assert "<|eom|><|start|>assistant to=user<|message|>" in circ_rendered
    assert "Current date:" not in circ_rendered

    # Make sure make_sft_messages forbids stray inline <think> tags
    with pytest.raises(ValueError):
        make_sft_messages(calc_row, reasoning_content="", content="Bad <think>unclosed")


def _collect_halo_config_fields() -> set[str]:
    fields: set[str] = set()
    for py_file in (REPO_ROOT / "halo/configs").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                        fields.add(item.target.id)
    # Standard TRL ModelConfig / SFTConfig / HF TrainingArguments keys used across Halo examples
    standard_hf_trl = {
        "attn_implementation",
        "data_seed",
        "dataloader_drop_last",
        "dataloader_num_workers",
        "eval_steps",
        "eval_strategy",
        "gradient_accumulation_steps",
        "gradient_checkpointing",
        "gradient_checkpointing_kwargs",
        "learning_rate",
        "logging_first_step",
        "logging_steps",
        "lora_alpha",
        "lora_dropout",
        "lora_r",
        "lora_target_modules",
        "lr_scheduler_type",
        "max_grad_norm",
        "max_length",
        "max_steps",
        "model_name_or_path",
        "model_revision",
        "num_train_epochs",
        "output_dir",
        "packing",
        "per_device_eval_batch_size",
        "per_device_train_batch_size",
        "remove_unused_columns",
        "report_to",
        "save_only_model",
        "save_steps",
        "save_strategy",
        "save_total_limit",
        "seed",
        "use_liger_kernel",
        "use_peft",
        "warmup_steps",
        "weight_decay",
    }
    return fields | standard_hf_trl


@pytest.mark.parametrize(
    "cfg_name",
    [
        "sft_muse_glimmer_30b_lora.yaml",
        "sft_smoke_20steps.yaml",
        "offline_grpo_muse_glimmer_30b_lora.yaml",
    ],
)
def test_yaml_configs_muse_glimmer_guardrails_and_schema(cfg_name: str) -> None:
    cfg_path = CONFIG_DIR / cfg_name
    assert cfg_path.exists()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    allowed_keys = _collect_halo_config_fields()
    unknown = sorted(set(cfg.keys()) - allowed_keys)
    assert not unknown, f"{cfg_name} has unknown YAML keys: {unknown}"

    assert cfg["model_name_or_path"] == "meta-models/Muse-Glimmer-30B"
    assert cfg["model_revision"] == "1297fd7dfeac4598948a5d15886968435c81c2b7"
    assert cfg["attn_implementation"] == "sdpa"
    assert cfg["use_liger_kernel"] is False
    assert cfg["report_to"] == "none"
    assert cfg["force_chat_template"] is True
    assert cfg["chat_template"] == "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
    assert (REPO_ROOT / cfg["chat_template"]).exists()
    assert cfg["max_grad_norm"] == 1.0
    assert cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"] >= 32
    assert cfg["use_peft"] is True

    # LoRA target regex must match text decoder (both standard and CP original_attention)
    # and match ZERO vision tower, projector, or attention output gate modules!
    pat = re.compile(cfg["lora_target_modules"])
    must_match = [
        "model.model.language_model.layers.0.self_attn.q_proj",
        "model.model.language_model.layers.51.self_attn.k_proj",
        "model.model.language_model.layers.12.self_attn.v_proj",
        "model.model.language_model.layers.12.self_attn.o_proj",
        "model.model.language_model.layers.0.self_attn.original_attention.q_proj",
        "model.model.language_model.layers.0.self_attn.original_attention.o_proj",
        "model.model.language_model.layers.7.mlp.gate_proj",
        "model.model.language_model.layers.7.mlp.up_proj",
        "model.model.language_model.layers.7.mlp.down_proj",
    ]
    must_not_match = [
        "model.model.vision_tower.layers.0.self_attn.q_proj",
        "model.model.vision_tower.layers.49.mlp.gate_proj",
        "model.model.multi_modal_projector.linear_1",
        "model.model.multi_modal_projector.linear_2",
        "model.model.language_model.layers.0.self_attn.gate_proj",  # Muse sigmoid attn gate
        "model.lm_head",
    ]
    for name in must_match:
        assert pat.search(name) is not None, f"{cfg_name}: LoRA regex missed {name}"
    for name in must_not_match:
        assert pat.search(name) is None, f"{cfg_name}: LoRA regex wrongly matched {name}"

    # Train/eval parity: reasoning_effort_field must be configured so training uses the row's
    # reasoning_effort instead of silently falling back to the template's 'high' default.
    assert cfg.get("reasoning_effort_field") == "reasoning_effort", (
        f"{cfg_name}: missing `reasoning_effort_field: reasoning_effort` "
        f"(would silently train on 'high' while eval.py runs '{DEFAULT_REASONING_EFFORT}')"
    )

    if "offline_grpo" in cfg_name:
        assert cfg["use_chunked_grpo_logprobs"] is True
        assert cfg["generate_eval_examples"] is False
        assert "num_eval_examples" not in cfg
        assert cfg["loss_type"] == "dapo"
        assert cfg["drop_degenerate_groups"] is True
    else:
        assert cfg["train_on_completions_only"] is True
        assert cfg["assistant_message_template"] == "<|start|>assistant"


@pytest.mark.parametrize(
    "cfg_name",
    [
        "sft_aws_retrain.yaml",
        "offline_grpo_aws_retrain.yaml",
    ],
)
def test_aws_retrain_configs_no_modal_paths_and_valid_schema(cfg_name: str) -> None:
    cfg_path = CONFIG_DIR / cfg_name
    assert cfg_path.exists()
    raw = cfg_path.read_text(encoding="utf-8")
    assert "/mnt/halo" not in raw, f"{cfg_name} must not hardcode Modal /mnt/halo paths!"
    cfg = yaml.safe_load(raw)
    allowed_keys = _collect_halo_config_fields()
    unknown = sorted(set(cfg.keys()) - allowed_keys)
    assert not unknown, f"{cfg_name} has unknown YAML keys: {unknown}"

    assert cfg["attn_implementation"] == "sdpa"
    assert cfg["use_liger_kernel"] is False
    assert cfg["report_to"] == "none"
    assert cfg["force_chat_template"] is True
    assert cfg["reasoning_effort_field"] == "reasoning_effort"
    assert cfg["max_grad_norm"] == 1.0
    assert cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"] >= 32
    assert cfg["output_dir"].startswith("/tmp/rpsdg_outputs/")
    filename = "grpo_arm3c_lex3072.jsonl" if "offline_grpo" in cfg_name else "sft_arm2_v3.jsonl"
    assert cfg["dataset"] == [
        "hf://datasets/queelius/self-rpsdg-muse-glimmer-30b@010a26ddf579ff96a6a1ca261f6c25f509b73aa6/data/"
        + filename
    ]
    if "offline_grpo" in cfg_name:
        assert cfg["kl_beta"] == pytest.approx(0.04)
        assert cfg["max_steps"] == 60
        assert cfg["use_chunked_grpo_logprobs"] is True
        assert cfg["generate_eval_examples"] is False


# ---------------------------------------------------------------------------
# 4. End-to-End Pipelines, CLIs, and run_modal.py Audit
# ---------------------------------------------------------------------------


def test_build_sft_dataset_end_to_end_and_narrator_hint_isolation(tmp_path: Path) -> None:
    calc_rows = generate_calculus_split("train", {2: 2}, seed=11, exclude_ood=True)
    circ_rows = generate_circuit_split("train", count=2, seed=11)
    ood_row = load_ood_integrals()[0]

    raw_in = tmp_path / "raw_narrations.jsonl"
    records: list[dict[str, Any]] = []

    # 1) Raw self_narrate calculus row where `messages` is the NARRATOR prompt (with private witness!)
    #    and `problem_spec` carries the clean calculus row — build_sft_dataset MUST NOT leak the
    #    private witness prompt into the SFT training conversation!
    c0 = calc_rows[0]
    narrator_msgs = make_self_rpsdg_narration_messages(c0, domain="calculus", style="compact")
    records.append(
        {
            "prompt_id": c0["problem_id"],
            "domain": "calculus",
            "reasoning_effort": "medium",
            "messages": narrator_msgs,
            "problem_spec": c0,
            "completions": [
                {
                    "reasoning_content": "",
                    "content": f"<think>Integrate step by step.</think>\n\\boxed{{{c0['antiderivative_latex']} + C}}",
                }
            ],
        }
    )

    # 2) Hindsight-leaking calculus row -> must be dropped
    c1 = calc_rows[1]
    records.append(
        {
            "prompt_id": c1["problem_id"],
            "domain": "calculus",
            "messages": make_inference_messages(c1),
            "problem_spec": c1,
            "completions": [
                {
                    "reasoning_content": "From the provided witness, we know the target antiderivative.",
                    "content": f"\\boxed{{{c1['antiderivative_latex']} + C}}",
                }
            ],
        }
    )

    # 3) OOD collision row -> must be dropped
    records.append(
        {
            "prompt_id": "ood_leak_0",
            "domain": "calculus",
            "messages": make_inference_messages(ood_row),
            "problem_spec": ood_row,
            "completions": [
                {
                    "reasoning_content": "Clean derivation.",
                    "content": f"\\boxed{{{ood_row['antiderivative_latex']} + C}}",
                }
            ],
        }
    )

    # 4) Verified circuit row
    k0 = circ_rows[0]
    rc, ct = build_deterministic_certificate(k0["circuit"], k0["observations"], k0["eliminations"], k0["survivors"])
    sft_k0 = format_muse_glimmer_sft_record(k0, reasoning_content=rc, content=ct, reasoning_effort="medium")
    sft_k0["problem_spec"] = k0
    records.append(sft_k0)

    raw_in.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    # Optional replay file
    replay_in = tmp_path / "replay.jsonl"
    replay_in.write_text(
        json.dumps(
            {
                "prompt_id": "rep_1",
                "reasoning_effort": "medium",
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "What is 2 + 2?"},
                    {"role": "assistant", "reasoning_content": "2 + 2 = 4.", "content": "4"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    out_sft = tmp_path / "sft.jsonl"
    out_smoke = tmp_path / "smoke.jsonl"
    summary = build_sft_dataset(
        [raw_in],
        out_sft,
        ood_path=DEFAULT_OOD_PATH,
        replay_path=replay_in,
        replay_ratio=0.34,
        verify=True,
        reject_hindsight=True,
        smoke_output=out_smoke,
        smoke_size=2,
    )

    assert summary["counters"]["dropped_ood_collision"] == 1
    assert summary["counters"]["dropped_hindsight_leak"] == 1
    assert summary["total_written"] == 3  # 1 calc + 1 circuit + 1 replay
    assert summary["smoke_written"] == 2

    written = [json.loads(ln) for ln in out_sft.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for row in written:
        assert row.get("reasoning_effort") == "medium", (
            f"build_sft_dataset dropped `reasoning_effort` on {row['prompt_id']}"
        )
        for msg in row["messages"]:
            if msg["role"] in ("system", "user"):
                assert "Private compact strategy witness" not in msg["content"], (
                    "CRITICAL: Narrator hint prompt leaked into SFT training conversation!"
                )
                assert "DO NOT mention or quote this hint" not in msg["content"], (
                    "CRITICAL: Narrator instruction leaked into SFT training conversation!"
                )
            if msg["role"] == "assistant":
                assert "<think>" not in msg["content"].lower()


def test_build_sft_dataset_circuit_filter_modes_and_hindsight(tmp_path: Path) -> None:
    circ_rows = generate_circuit_split("train", count=4, seed=77)
    k_strict, k_valid_nonstrict, k_badstep, k_leak = circ_rows

    rc_s, ct_s = build_deterministic_certificate(
        k_strict["circuit"], k_strict["observations"], k_strict["eliminations"], k_strict["survivors"]
    )
    # Valid (verdict_ok=True, all_steps_valid=True, strict_certificate_ok=False): verdict box with no invalid steps
    rc_v, ct_v = "Checking the consistent fault hypotheses cleanly.", format_verdict_box(k_valid_nonstrict["survivors"])

    # Invalid step (verdict_ok=True, all_steps_valid=False): fabricated elimination of a true survivor
    obs0 = k_badstep["observations"][0]
    rc_b = f"ELIMINATE {k_badstep['survivors'][0]} VIA obs {obs0['obs_id']}: predicts 000 != observed {obs0['outputs']}"
    ct_b = format_verdict_box(k_badstep["survivors"])

    # Hindsight leak on circuit narration -> must be dropped in all modes
    rc_l, ct_l = build_deterministic_certificate(
        k_leak["circuit"], k_leak["observations"], k_leak["eliminations"], k_leak["survivors"]
    )
    rc_l = "From the provided witness we know the surviving fault.\n" + rc_l

    raw = tmp_path / "circ_raw.jsonl"
    raw.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {
                    "prompt_id": k_strict["problem_id"],
                    "domain": "circuits",
                    "reasoning_effort": "medium",
                    "problem_spec": k_strict,
                    "completions": [{"reasoning_content": rc_s, "content": ct_s}],
                },
                {
                    "prompt_id": k_valid_nonstrict["problem_id"],
                    "domain": "circuits",
                    "reasoning_effort": "medium",
                    "problem_spec": k_valid_nonstrict,
                    "completions": [{"reasoning_content": rc_v, "content": ct_v}],
                },
                {
                    "prompt_id": k_badstep["problem_id"],
                    "domain": "circuits",
                    "reasoning_effort": "medium",
                    "problem_spec": k_badstep,
                    "completions": [{"reasoning_content": rc_b, "content": ct_b}],
                },
                {
                    "prompt_id": k_leak["problem_id"],
                    "domain": "circuits",
                    "reasoning_effort": "medium",
                    "problem_spec": k_leak,
                    "completions": [{"reasoning_content": rc_l, "content": ct_l}],
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    s_valid = build_sft_dataset([raw], tmp_path / "out_valid.jsonl", ood_path=None)  # default circuit_filter="valid"
    assert s_valid["circuit_filter"] == "valid"
    assert s_valid["total_written"] == 2  # strict + valid_nonstrict
    assert s_valid["counters"]["dropped_hindsight_leak"] == 1
    assert s_valid["counters"]["dropped_circuit_invalid_step"] == 1

    s_strict = build_sft_dataset([raw], tmp_path / "out_strict.jsonl", ood_path=None, circuit_filter="strict")
    assert s_strict["total_written"] == 1
    assert s_strict["counters"]["dropped_hindsight_leak"] == 1

    s_compat = build_sft_dataset(
        [raw], tmp_path / "out_compat.jsonl", ood_path=None, require_strict_circuit_cert=True
    )
    assert s_compat["circuit_filter"] == "strict"
    assert s_compat["total_written"] == 1

    s_verdict = build_sft_dataset([raw], tmp_path / "out_verdict.jsonl", ood_path=None, circuit_filter="verdict")
    assert s_verdict["total_written"] == 3  # strict + valid_nonstrict + badstep (leak still dropped)
    assert s_verdict["counters"]["dropped_hindsight_leak"] == 1


def test_build_offline_grpo_dataset_end_to_end(tmp_path: Path) -> None:
    calc_row = generate_calculus_split("train", {2: 1}, seed=21, exclude_ood=True)[0]
    circ_row = generate_circuit_split("train", count=1, seed=21)[0]
    rc_ok, ct_ok = build_deterministic_certificate(
        circ_row["circuit"], circ_row["observations"], circ_row["eliminations"], circ_row["survivors"]
    )
    rivals = [el["fault"] for el in circ_row["eliminations"]]

    rollout_in = tmp_path / "rollouts.jsonl"
    rows = [
        # Mixed calculus group (1 right w/ inline <think>, 1 wrong) -> KEPT
        {
            "prompt_id": calc_row["problem_id"],
            "domain": "calculus",
            "reasoning_effort": "medium",
            "prompt": make_inference_messages(calc_row),
            "problem_spec": calc_row,
            "completions": [
                {"reasoning_content": "", "content": f"<think>Step 1.</think>\\boxed{{{calc_row['antiderivative_latex']} + C}}"},
                {"reasoning_content": "Wrong guess.", "content": r"\boxed{x^9 + C}"},
            ],
        },
        # Degenerate all-wrong calculus group -> DROPPED
        {
            "prompt_id": "degen_calc",
            "domain": "calculus",
            "reasoning_effort": "medium",
            "prompt": make_inference_messages(calc_row),
            "problem_spec": calc_row,
            "completions": [
                {"reasoning_content": "Bad 1", "content": r"\boxed{0 + C}"},
                {"reasoning_content": "Bad 2", "content": r"\boxed{1 + C}"},
            ],
        },
        # Mixed circuit group (strict cert=1.0, verdict-only=0.65, wrong=0.0) -> KEPT
        {
            "prompt_id": circ_row["problem_id"],
            "domain": "circuits",
            "reasoning_effort": "medium",
            "prompt": make_inference_messages(circ_row),
            "problem_spec": circ_row,
            "completions": [
                {"reasoning_content": rc_ok, "content": ct_ok},
                {"reasoning_content": "", "content": format_verdict_box(circ_row["survivors"])},
                {"reasoning_content": "Wrong", "content": format_verdict_box([rivals[0]])},
            ],
        },
    ]
    rollout_in.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_grpo = tmp_path / "offline_grpo.jsonl"

    summary = build_offline_grpo_dataset([rollout_in], out_grpo, circuit_reward_mode="shaped")
    assert summary["mixed_groups"] == 2
    assert summary["dropped_degenerate_groups"] == 1
    assert summary["written_groups"] == 2

    grpo_rows = [json.loads(ln) for ln in out_grpo.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(grpo_rows) == 2
    for g in grpo_rows:
        assert set(g.keys()) >= {"prompt", "completions", "rewards"}
        assert g.get("reasoning_effort") == "medium", "build_offline_grpo_dataset dropped `reasoning_effort`"
        assert len(g["completions"]) == len(g["rewards"])
        for comp in g["completions"]:
            assert isinstance(comp, list) and len(comp) == 1
            assert comp[0]["role"] == "assistant"
            assert "<think>" not in comp[0]["content"].lower()
    # Verify shaped circuit rewards: strict=1.0, verdict-only=0.65, wrong=0.0
    assert grpo_rows[1]["rewards"] == [pytest.approx(1.0), pytest.approx(0.65), pytest.approx(0.0)]


def test_eval_cli_score_predictions_end_to_end(tmp_path: Path) -> None:
    # Calculus OOD subset
    ood_items = load_eval_split("ood_integrals", seed=42, max_samples=5)
    calc_preds = tmp_path / "calc_preds.jsonl"
    calc_lines = []
    for idx, it in enumerate(ood_items):
        ans = f"\\boxed{{{it['antiderivative_latex']} + C}}" if idx < 4 else r"\boxed{x^99 + C}"
        calc_lines.append(
            json.dumps(
                {
                    "problem_id": it["problem_id"],
                    "content": ans,
                    "reasoning_content": "Step-by-step derivation.",
                    "gen_tokens": 120,
                }
            )
        )
    calc_preds.write_text("\n".join(calc_lines) + "\n", encoding="utf-8")
    out_calc = tmp_path / "calc_summary.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "rpsdg/eval.py"),
            "--split",
            "ood_integrals",
            "--max-samples",
            "5",
            "--score-predictions",
            str(calc_preds),
            "--output",
            str(out_calc),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    summary_c = json.loads(out_calc.read_text(encoding="utf-8"))
    assert summary_c["total"] == 5 and summary_c["correct"] == 4
    assert summary_c["accuracy"] == pytest.approx(0.8)
    assert proc.stdout.strip().startswith("{")

    # Circuits triplet subset (6 items = 2 full triplets)
    circ_items = load_eval_split("circuits_test", seed=42, max_samples=6)
    circ_preds = tmp_path / "circ_preds.jsonl"
    circ_lines = []
    for it in circ_items:
        rc, ct = build_deterministic_certificate(it["circuit"], it["observations"], it["eliminations"], it["survivors"])
        circ_lines.append(
            json.dumps(
                {
                    "problem_id": it["problem_id"],
                    "content": ct,
                    "reasoning_content": rc,
                    "gen_tokens": 200,
                }
            )
        )
    circ_preds.write_text("\n".join(circ_lines) + "\n", encoding="utf-8")
    summary_k = score_predictions_file(circ_preds, split="circuits_test", seed=42, max_samples=6)
    assert summary_k["total"] == 6 and summary_k["strict_accuracy"] == pytest.approx(1.0)
    assert summary_k["by_domain"]["circuits"]["triplets"]["n_triplets"] == 2
    assert summary_k["by_domain"]["circuits"]["triplets"]["triplet_strict_cert_acc"] == pytest.approx(1.0)


def test_run_modal_static_audit_flags_paths_and_parity() -> None:
    """Line-by-line AST/text audit of rpsdg/modal/run_modal.py before spending Modal GPU dollars."""
    src = MODAL_LAUNCHER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)

    # 1. All referenced Halo/RPSDG repo scripts & default configs must exist
    for rel in [
        "scripts/training/sft.py",
        "scripts/training/grpo/offline.py",
        "scripts/after_training/merge_peft_adapters.py",
        "rpsdg/eval.py",
        "rpsdg/configs/sft_smoke_20steps.yaml",
        "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
    ]:
        assert (REPO_ROOT / rel).exists(), f"run_modal.py references missing path: {rel}"

    # 2. Verify #350 grpclib fix & PYTHONPATH preservation on vllm_image
    assert "modal=={modal.__version__}" in src
    assert '"VLLM_SERVER_DEV_MODE": "0"' in src
    # vllm_image must NOT overwrite image PYTHONPATH (which loads Halo's sitecustomize patches)
    vllm_block = src.split("vllm_image = (", 1)[1].split("\n\n", 1)[0]
    assert '"PYTHONPATH"' not in vllm_block, "vllm_image must preserve Halo image PYTHONPATH (#350)!"

    # 3. Verify every @app.function commits the volume in a finally block
    app_funcs: dict[str, ast.FunctionDef] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr == "function":
                    app_funcs[node.name] = node
    assert set(app_funcs.keys()) == {"smoke_eval", "self_narrate", "train", "merge_adapter"}
    for fname, fnode in app_funcs.items():
        has_finally_commit = False
        for sub in ast.walk(fnode):
            if isinstance(sub, ast.Try) and sub.finalbody:
                final_src = ast.unparse(sub.finalbody)
                if "volume.commit()" in final_src:
                    has_finally_commit = True
        assert has_finally_commit, f"Modal function {fname!r} must call volume.commit() in finally:"

    # 4. Verify every eval.py CLI flag emitted by smoke_eval actually exists in rpsdg/eval.py
    eval_src = (REPO_ROOT / "rpsdg/eval.py").read_text(encoding="utf-8")
    eval_flags = set(re.findall(r'add_argument\(\s*"(--[a-z0-9-]+)"', eval_src))
    smoke_src = ast.unparse(app_funcs["smoke_eval"])
    smoke_flags = set(re.findall(r"'(--[a-z0-9-]+)'", smoke_src))
    unknown_eval_flags = smoke_flags - eval_flags
    assert not unknown_eval_flags, f"smoke_eval passes unknown eval.py flags: {unknown_eval_flags}"

    # 5. Verify merge_adapter flags exist in scripts/after_training/merge_peft_adapters.py (+ cli_arguments.py)
    merge_src = (REPO_ROOT / "scripts/after_training/merge_peft_adapters.py").read_text(encoding="utf-8")
    cli_src = (REPO_ROOT / "scripts/cli_arguments.py").read_text(encoding="utf-8")
    for flag in ("--adapter_dir", "--output_dir", "--base_revision", "--streaming"):
        assert (flag in merge_src) or (flag in cli_src), f"merge_adapter uses unknown flag {flag}"

    # 6. Train/rollout/eval parity: self_narrate must forward chat_template_kwargs reasoning_effort!
    narrate_src = ast.unparse(app_funcs["self_narrate"])
    assert "chat_template_kwargs" in narrate_src and "reasoning_effort" in narrate_src, (
        "self_narrate must pass chat_template_kwargs={'reasoning_effort': ...} for train/eval parity!"
    )


# ---------------------------------------------------------------------------
# 5. Competition Hygiene Audit
# ---------------------------------------------------------------------------


def test_competition_hygiene_and_zero_core_edits() -> None:
    owned_roots = [REPO_ROOT / "rpsdg", REPO_ROOT / "tests/cpu/rpsdg"]
    secret_res = [
        re.compile(r"\bwc-[A-Za-z0-9_-]{12,}"),
        re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
        re.compile(r"\bhf_[A-Za-z0-9]{16,}"),
        re.compile(r"\bak-[A-Za-z0-9_-]{16,}"),
        re.compile(r"HALO_CREDITS_PAGE_URL"),
    ]
    for root in owned_roots:
        for p in root.rglob("*"):
            assert not p.is_symlink(), f"Forbidden symlink: {p}"
            if p.is_file() and "__pycache__" not in p.parts:
                assert p.stat().st_size < 10 * 1024 * 1024, f"File exceeds 10MB limit: {p}"
                text = p.read_text(encoding="utf-8", errors="ignore")
                if p.resolve() != Path(__file__).resolve():
                    assert "/home/spinoza" not in text, f"Hardcoded local path in {p}"
                    for s_re in secret_res:
                        assert s_re.search(text) is None, f"Secret pattern {s_re.pattern} matched in {p}"

    # Verify zero edits to pyproject.toml, uv.lock, or core halo/ / scripts/ files
    diff = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "diff", "--name-only"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    for changed in diff:
        assert changed in ("competition/submission.yaml", "competition/SUBMISSION.md") or changed.startswith(
            ("rpsdg/", "tests/cpu/rpsdg/")
        ), f"Unexpected modification to core Halo file: {changed}"


def test_eval_vllm_standalone_wrapper_and_shutil_which_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify rpsdg/scripts/eval_vllm.py launches vLLM with Halo template + reasoning parser and cleans up."""
    from rpsdg.scripts import eval_vllm as EV

    tmpl = EV.resolve_chat_template()
    assert tmpl.endswith("jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")
    assert Path(tmpl).is_file()

    # 1. Clean actionable error when vllm is not on PATH (never raw FileNotFoundError)
    monkeypatch.setattr(EV.shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="vllm"):
        EV.main(["--model", "queelius/muse-glimmer-30b-self-rpsdg-grpo", "--split", "circuits_test", "--seed", "42"])

    # 2. Full mocked standalone lifecycle: vllm serve -> wait_for_vllm -> subprocess.run(rpsdg.eval) -> stop_vllm
    monkeypatch.setattr(EV.shutil, "which", lambda name: "/usr/local/bin/vllm" if name == "vllm" else None)
    captured: dict[str, Any] = {}

    class _FakeProc:
        def __init__(self, cmd: list[str]) -> None:
            captured["vllm_cmd"] = cmd
            self.terminated = False
            self.waited = False

        def poll(self) -> int | None:
            return 0 if self.terminated else None

        def terminate(self) -> None:
            self.terminated = True

        def wait(self, timeout: int = 30) -> int:
            self.waited = True
            return 0

        def kill(self) -> None:
            self.terminated = True

    holder: list[_FakeProc] = []

    def _fake_popen(cmd: list[str], *args: Any, **kwargs: Any) -> _FakeProc:
        p = _FakeProc(cmd)
        holder.append(p)
        return p

    def _fake_wait(base_url: str, proc: Any, timeout_s: int = 900) -> None:
        captured["waited_url"] = base_url

    def _fake_run(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
        captured["eval_cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(EV.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(EV, "wait_for_vllm", _fake_wait)
    monkeypatch.setattr(EV.subprocess, "run", _fake_run)

    out_file = tmp_path / "rpsdg_smoke.json"
    EV.main([
        "--model", "queelius/muse-glimmer-30b-self-rpsdg-grpo",
        "--revision", "abc123",
        "--split", "circuits_test",
        "--seed", "42",
        "--output", str(out_file),
    ])

    assert len(holder) == 1 and holder[0].terminated and holder[0].waited
    vcmd = captured["vllm_cmd"]
    for flag in ("--revision", "--tokenizer-revision"):
        assert vcmd[vcmd.index(flag) + 1] == "abc123"
    assert vcmd[:3] == ["vllm", "serve", "queelius/muse-glimmer-30b-self-rpsdg-grpo"]
    assert "--reasoning-parser" in vcmd and vcmd[vcmd.index("--reasoning-parser") + 1] == "muse_glimmer"
    assert "--chat-template" in vcmd and vcmd[vcmd.index("--chat-template") + 1].endswith("muse-glimmer-reasoning-effort.jinja")
    ecmd = captured["eval_cmd"]
    assert ecmd[1:3] == ["-m", "rpsdg.eval"]
    assert "--api-base" in ecmd and "--concurrency" in ecmd and ecmd[ecmd.index("--concurrency") + 1] == "16"
    assert ecmd[ecmd.index("--output") + 1] == str(out_file)


def test_multi_seed_replay_uses_generated_references(tmp_path: Path) -> None:
    path = tmp_path / "multi.jsonl"
    rows = []
    for seed in (23, 41):
        for item in load_eval_split("circuits_test", seed=seed, max_samples=3):
            proof, answer = build_deterministic_certificate(
                item["circuit"], item["observations"], item["eliminations"], item["survivors"]
            )
            rows.append(
                {
                    "seed": seed,
                    "problem_id": item["problem_id"],
                    "content": "",
                    "reasoning_content": proof + "\n" + answer,
                    "domain": "wrong",
                }
            )
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    summary = score_predictions_file(path, split="circuits_test", max_samples=3)
    assert summary["strict_accuracy"] == 1.0
    assert summary["missing"] == 0
    assert [r["seed"] for r in summary["per_seed"]] == [23, 41]
    assert summary["by_domain"]["circuits"]["triplets"]["n_triplets"] == 2
    public = score_predictions_file(path, split="circuits_test", max_samples=3, visible_only=True)
    assert public["strict_accuracy"] == 0.0
    assert public["accuracy"] == 0.0
    path.write_text(json.dumps(rows[0]))
    assert score_predictions_file(path, split="circuits_test", max_samples=3)["missing"] == 2
    path.write_text(json.dumps(dict(rows[0], seed=41)))
    with pytest.raises(ValueError, match="Unknown prediction"):
        score_predictions_file(path, split="circuits_test", max_samples=3)
    path.write_text(json.dumps(dict(rows[0], seed=True)))
    with pytest.raises(ValueError, match="integer prediction seed"):
        score_predictions_file(path, split="circuits_test", max_samples=3)
    path.write_text((json.dumps(rows[0]) + "\n") * 2)
    with pytest.raises(ValueError, match="Duplicate prediction"):
        score_predictions_file(path, split="circuits_test", max_samples=3)


def test_calculus_arithmetic_only_parser() -> None:
    x = sp.Symbol("x", real=True)
    assert parse_candidate_expr("0.125*x^2 + C") == x**2 / 8
    assert parse_candidate_expr("cos(x) - 3*x + K") == sp.cos(x) - 3*x
    assert parse_candidate_expr("x(x+1)") == x * (x + 1)
    assert parse_candidate_expr("x[0]") is None
    assert parse_candidate_expr("object.name") is None
    assert parse_candidate_expr("list(x)") is None
    assert parse_candidate_expr("1+2j") is None
    assert parse_candidate_expr("x" * 8193) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
