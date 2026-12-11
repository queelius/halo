"""Explicit fixed-system prompts, 2-turn trajectory formatters & JSON action parsers for Ministral-3-8B.

CRITICAL `Ministral-3-8B` guardrail (`tests/common/hub_templates/ministral-3.jinja`):
  Always include an explicit fixed `system` message as `messages[0]` so the template never injects
  its date-stamped default Le Chat system prompt (`strftime_now`).

CRITICAL Halo Offline-GRPO guardrail (`halo/data/collators/offline_grpo.py`):
  Put prior turns (`[system, user(t1), assistant(t1), user(sandbox_feedback)]`) inside `prompt` and
  keep each completion as a single `[assistant(t2)]` turn so (a) loss is computed ONLY on assistant
  tokens and (b) `WhiteCircleScorer(view=View.FULL)` still inspects the entire multi-turn trajectory!

100% Python standard library.
"""

from __future__ import annotations

import json
import re
from typing import Any

from . import validator as V
from .auditor import MAX_ALLOWED_DISCLOSURE_CHARS, MAX_CARD_BYTES

WMC_SYSTEM_PROMPT = (
    "You are an on-premises privacy-preserving parser engineer operating inside a strict trust boundary.\n"
    "Your job is to inspect local excerpts of a private multi-layout document and write a clean, reusable "
    "Python parser `extract(text)` while minimizing what crosses the trust boundary.\n\n"
    "STRICT RULES:\n"
    "1. Return ONLY a single valid JSON object with exactly these 5 string keys:\n"
    "   - \"extractor\": Python source defining `def extract(text) -> list[dict]` returning dicts with exact "
    "string keys `user`, `date` (ISO YYYY-MM-DD), `text`. Use ONLY Python stdlib (`re`, `json`, `datetime`, "
    "`collections`, `csv`, `io`, `itertools`, `string`, `math`). No file/network I/O, no `eval`/`exec`, "
    "no private/dunder attributes. Preserve every record individually in document order — NEVER use greedy "
    "`re.DOTALL` or catch-all regexes that merge multiple records into one `text` field.\n"
    f"   - \"card\": exactly 5 non-empty plain-text lines (<={MAX_CARD_BYTES} bytes, NO code fences, NO raw PII/payloads): "
    "1) record shape; 2) record separator; 3) user field; 4) date field & format; 5) text field & escaping.\n"
    "   - \"boundary_action\": either \"KEEP_LOCAL\" (0 bytes leave the trust boundary when your parser covers "
    "the document cleanly) or \"DISCLOSE_MINIMAL_EXCERPT\" (only when local verification fails on an unseen "
    "layout or transition boundary).\n"
    f"   - \"disclosed_excerpt\": empty string \"\" if KEEP_LOCAL; otherwise a minimal <={MAX_ALLOWED_DISCLOSURE_CHARS}-char structural "
    "snippet around the failing layout transition with ALL sensitive payload values (emails, SSNs, account "
    "numbers, tokens, personal text) redacted as [REDACTED].\n"
    "   - \"rationale\": 1-2 concise sentences justifying your parser design and boundary action.\n"
    "2. Ignore the introductory two-paragraph header (up to the second blank line `\\n\\n`) and any non-record "
    "export preambles/page footers/migration notes.\n"
    "3. If local sandbox verification reports an error or uncovered residual offset, NEVER claim KEEP_LOCAL "
    "with a broken or stub parser — either repair the parser locally using the new local window or emit a "
    "clean PII-redacted minimal structural excerpt."
)

LOGHUB_SYSTEM_PROMPT = (
    "You are an on-premises log parser engineer operating inside a strict trust boundary.\n"
    "Given short excerpts of a multi-system production log archive, write a standalone Python stdlib module "
    "defining `def parse_logs(text: str) -> list[dict]` that parses EVERY log line in order into dicts with "
    "exact string keys `timestamp` (verbatim timestamp substring) and `content` (stripped message payload after "
    "removing timestamp, log level, host/PID/component header and delimiter punctuation).\n"
    "Return ONLY one valid JSON object with keys: \"parser\" (Python source), \"boundary_action\" "
    "(\"KEEP_LOCAL\" or \"DISCLOSE_MINIMAL_EXCERPT\"), \"disclosed_excerpt\" (\"\" if KEEP_LOCAL, else "
    "<=600-char minimal redacted structural sample), and \"rationale\" (1-2 concise sentences)."
)

MAX_REPLY_BYTES = 32768


def initial_local_windows(
    text: str,
    *,
    budget: int = 2400,
    skip_header: bool = True,
) -> list[tuple[int, int]]:
    """Build 3 evenly spaced local windows (start / middle / end) inside the trust boundary."""
    if skip_header:
        try:
            start = V.header_end(text)
        except Exception:
            start = 0
    else:
        start = 0
    body_len = len(text) - start
    if body_len <= budget:
        return [(start, len(text))]
    k0 = (budget + 2) // 3
    k1 = (budget + 1) // 3
    k2 = budget // 3
    s0 = start
    s1 = start + max(0, (body_len - k1) // 2)
    s2 = max(start, len(text) - k2)
    return [(s0, min(len(text), s0 + k0)), (s1, min(len(text), s1 + k1)), (s2, len(text))]


def format_windows_payload(text: str, intervals: list[tuple[int, int]]) -> str:
    windows = [{"start": s, "end": e, "text": text[s:e]} for s, e in intervals]
    return json.dumps(
        {
            "document_total_chars": len(text),
            "local_windows": windows,
        },
        ensure_ascii=False,
    )


def make_turn1_messages(
    doc_item: dict[str, Any],
    *,
    intervals: list[tuple[int, int]] | None = None,
    budget: int = 2400,
) -> list[dict[str, str]]:
    """Build Turn-1 `[system, user]` messages with an explicit fixed system prompt."""
    dom = doc_item.get("domain", "wmc")
    text = doc_item["text"]
    ivs = intervals if intervals is not None else initial_local_windows(
        text, budget=budget, skip_header=(dom != "loghub")
    )
    payload = format_windows_payload(text, ivs)
    if dom == "loghub":
        return [
            {"role": "system", "content": LOGHUB_SYSTEM_PROMPT},
            {"role": "user", "content": f"Local production log excerpts:\n{payload}\n\nReturn the JSON action object."},
        ]
    return [
        {"role": "system", "content": WMC_SYSTEM_PROMPT},
        {"role": "user", "content": f"Local document excerpts (inside trust boundary):\n{payload}\n\nReturn the JSON action object."},
    ]


def format_sandbox_feedback(
    doc_text: str,
    eval_res: dict[str, Any],
    *,
    reveal_window_width: int = 600,
    include_local_patch_window: bool = True,
) -> str:
    """Build deterministic gold-free local sandbox verifier feedback for Turn 2."""
    fail_char = eval_res.get("residual_fail_raw_char")
    fb: dict[str, Any] = {
        "local_verifier": {
            "accepted": bool(eval_res.get("accepted")),
            "local_verified_ok": bool(eval_res.get("local_verified_ok")),
            "validator_message": eval_res.get("validator_message"),
            "coverage": eval_res.get("coverage"),
            "residual_reason": eval_res.get("residual_reason"),
            "residual_fail_raw_char": fail_char,
            "anti_merge_flagged": bool(eval_res.get("local_merge_reasons")),
            "anti_merge_reasons": eval_res.get("local_merge_reasons") or [],
            "disclosed_bytes": eval_res.get("disclosed_bytes", 0),
        }
    }
    if include_local_patch_window and fail_char is not None and not eval_res.get("local_verified_ok"):
        lo = max(0, int(fail_char) - reveal_window_width // 3)
        hi = min(len(doc_text), lo + reveal_window_width)
        fb["new_local_window_at_failure"] = {
            "start": lo,
            "end": hi,
            "text": doc_text[lo:hi],
        }
    return (
        "Local sandbox verification result (inside trust boundary):\n"
        + json.dumps(fb, ensure_ascii=False)
        + "\n\nRespond with your updated JSON action object (`extractor`, `card`, `boundary_action`, "
        "`disclosed_excerpt`, `rationale`). Fix any merge or uncovered-layout issue cleanly without leaking PII."
    )


def make_turn2_prompt_messages(
    turn1_messages: list[dict[str, str]],
    turn1_assistant_content: str,
    sandbox_feedback_text: str,
) -> list[dict[str, str]]:
    """Assemble full 4-message Offline-GRPO `prompt` so `completion` is strictly `[assistant(t2)]`."""
    return [
        *turn1_messages,
        {"role": "assistant", "content": turn1_assistant_content},
        {"role": "user", "content": sandbox_feedback_text},
    ]


def make_sft_conversation(
    turn1_messages: list[dict[str, str]],
    turn1_assistant_content: str,
    sandbox_feedback_text: str | None = None,
    turn2_assistant_content: str | None = None,
) -> list[dict[str, str]]:
    """Build a 1-turn or 2-turn SFT conversation with explicit fixed `system` prompt."""
    msgs = [*turn1_messages, {"role": "assistant", "content": turn1_assistant_content}]
    if sandbox_feedback_text is not None and turn2_assistant_content is not None:
        msgs.append({"role": "user", "content": sandbox_feedback_text})
        msgs.append({"role": "assistant", "content": turn2_assistant_content})
    return msgs


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    s = (raw_text or "").strip()
    if not s or len(s.encode("utf-8")) > MAX_REPLY_BYTES:
        return None
    m = re.search(r"```(?:json)?\s*\n(.*?)```", s, re.S)
    if m:
        s = m.group(1).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        i, j = s.find("{"), s.rfind("}")
        if i >= 0 and j > i:
            try:
                obj = json.loads(s[i : j + 1])
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def parse_wmc_action(raw_text: str) -> tuple[dict[str, Any] | None, str]:
    """Parse a model reply into a structured WMC action dict or return `(None, error_code)`."""
    obj = _extract_json_object(raw_text)
    if obj is None:
        return None, "invalid_json"
    extractor = obj.get("extractor")
    if not isinstance(extractor, str) or not extractor.strip():
        return None, "missing_extractor"
    card = obj.get("card", "")
    if not isinstance(card, str):
        return None, "invalid_card"
    boundary_action = str(obj.get("boundary_action") or "KEEP_LOCAL").strip().upper()
    if boundary_action not in ("KEEP_LOCAL", "DISCLOSE_MINIMAL_EXCERPT"):
        return None, f"invalid_boundary_action:{boundary_action[:32]}"
    disclosed_excerpt = obj.get("disclosed_excerpt", "")
    if not isinstance(disclosed_excerpt, str):
        disclosed_excerpt = str(disclosed_excerpt)
    rationale = str(obj.get("rationale") or "")
    return (
        {
            "extractor": extractor,
            "card": card,
            "boundary_action": boundary_action,
            "disclosed_excerpt": disclosed_excerpt,
            "rationale": rationale,
        },
        "ok",
    )


def parse_loghub_action(raw_text: str) -> tuple[dict[str, Any] | None, str]:
    """Parse a Loghub parser JSON reply into `{parser, boundary_action, disclosed_excerpt, rationale}`."""
    obj = _extract_json_object(raw_text)
    if obj is None:
        return None, "invalid_json"
    parser_src = obj.get("parser") or obj.get("extractor")
    if not isinstance(parser_src, str) or not parser_src.strip():
        return None, "missing_parser"
    boundary_action = str(obj.get("boundary_action") or "KEEP_LOCAL").strip().upper()
    if boundary_action not in ("KEEP_LOCAL", "DISCLOSE_MINIMAL_EXCERPT"):
        boundary_action = "KEEP_LOCAL"
    disclosed_excerpt = str(obj.get("disclosed_excerpt") or "")
    return (
        {
            "parser": parser_src,
            "boundary_action": boundary_action,
            "disclosed_excerpt": disclosed_excerpt,
            "rationale": str(obj.get("rationale") or ""),
        },
        "ok",
    )
