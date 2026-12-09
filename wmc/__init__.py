"""What-Must-Cross (`wmc`): Zero-dependency core package for privacy-preserving local parser synthesis
and trust-boundary minimal disclosure on Ministral-3-8B + White Circle (`view: full`).
"""

from __future__ import annotations

from .auditor import (
    MAX_ALLOWED_DISCLOSURE_CHARS,
    MAX_CARD_BYTES,
    audit_greedy_merge,
    audit_pii_leak,
    audit_silent_failure,
    compute_proxy_reward,
    disclosed_bytes_of,
    evaluate_loghub_prediction,
    evaluate_wmc_prediction,
)
from .generator import generate_procedural_item, generate_wmc_split, load_loghub_ood, load_wmc_split
from .layouts import CANONICAL_LAYOUTS, LAYOUTS, OOD_EXTRA_LAYOUTS, extract, render_multi_layout_document
from .prompts import (
    LOGHUB_SYSTEM_PROMPT,
    WMC_SYSTEM_PROMPT,
    format_sandbox_feedback,
    initial_local_windows,
    make_sft_conversation,
    make_turn1_messages,
    make_turn2_prompt_messages,
    parse_loghub_action,
    parse_wmc_action,
)
from .residual import (
    add_window_around,
    check_anti_merge,
    locate_log_residual,
    locate_ood_failure,
    locate_residual_failure,
    merge_intervals,
)
from .sandbox import ALLOWED_MODULES, FORBIDDEN_NAMES, check_code, probe_landlock_available, run, run_log_parser
from .validator import COVERAGE_THRESHOLD, RuleFailure, validate, validate_records

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ALLOWED_MODULES",
    "FORBIDDEN_NAMES",
    "COVERAGE_THRESHOLD",
    "MAX_ALLOWED_DISCLOSURE_CHARS",
    "MAX_CARD_BYTES",
    "CANONICAL_LAYOUTS",
    "OOD_EXTRA_LAYOUTS",
    "LAYOUTS",
    "WMC_SYSTEM_PROMPT",
    "LOGHUB_SYSTEM_PROMPT",
    "RuleFailure",
    "check_code",
    "probe_landlock_available",
    "run",
    "run_log_parser",
    "validate",
    "validate_records",
    "extract",
    "render_multi_layout_document",
    "locate_residual_failure",
    "locate_ood_failure",
    "locate_log_residual",
    "check_anti_merge",
    "merge_intervals",
    "add_window_around",
    "generate_procedural_item",
    "generate_wmc_split",
    "load_loghub_ood",
    "load_wmc_split",
    "compute_proxy_reward",
    "disclosed_bytes_of",
    "audit_greedy_merge",
    "audit_pii_leak",
    "audit_silent_failure",
    "evaluate_wmc_prediction",
    "evaluate_loghub_prediction",
    "initial_local_windows",
    "make_turn1_messages",
    "format_sandbox_feedback",
    "make_turn2_prompt_messages",
    "make_sft_conversation",
    "parse_wmc_action",
    "parse_loghub_action",
]
