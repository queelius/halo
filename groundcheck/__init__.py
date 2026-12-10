"""GroundCheck: Live-Web Evidence Verification & Quote-Grounded Extraction for Nemotron-3.5-Lightning."""

from .prompts import CLAIM_GEN_SYSTEM, SYSTEM_SOLVER, build_messages, extract_dense_window, format_user_prompt
from .schema import (
    REGIMES,
    VERDICTS,
    EvidenceQuote,
    GroundCheckItem,
    VerificationResult,
    load_jsonl,
    normalize_ws,
    parse_json_obj,
    save_jsonl,
)
from .verifier import aggregate_results, verify_prediction

__all__ = [
    "CLAIM_GEN_SYSTEM",
    "SYSTEM_SOLVER",
    "REGIMES",
    "VERDICTS",
    "EvidenceQuote",
    "GroundCheckItem",
    "VerificationResult",
    "aggregate_results",
    "build_messages",
    "extract_dense_window",
    "format_user_prompt",
    "load_jsonl",
    "normalize_ws",
    "parse_json_obj",
    "save_jsonl",
    "verify_prediction",
]
