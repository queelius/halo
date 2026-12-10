"""100% deterministic zero-judge verifier & Offline GRPO reward shaper for GroundCheck."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from .schema import VERDICTS, GroundCheckItem, VerificationResult, normalize_ws, parse_json_obj

MIN_QUOTE_CHARS = 20
MAX_QUOTE_CHARS = 360
MAX_EVIDENCE_QUOTES = 3


def verify_prediction(raw_text: str | None, item: GroundCheckItem | dict[str, Any]) -> VerificationResult:
    """Verify a model's JSON response deterministically against GroundCheck evidence documents.

    Reward schedule (matching Stage 0 specification):
      -0.25 : any cited quote is fabricated / altered / wrong doc / out of length bounds
      +1.00 : strict grounded pass (verdict + verbatim quotes + required docs + anchors + conflict/abstention)
      +0.40 : correct verdict and all cited quotes are verbatim (missed anchor, doc coverage, or conflict detail)
      +0.15 : correct verdict only (no fabrication, e.g., empty evidence on SUPPORTED/CONTRADICTED)
       0.00 : unparseable, schema-invalid, or wrong verdict (without fabrication)
    """
    gc_item = item if isinstance(item, GroundCheckItem) else GroundCheckItem.from_dict(item)
    pred = parse_json_obj(raw_text)
    if pred is None:
        return VerificationResult(
            parse_ok=False,
            verdict_ok=False,
            quote_verbatim_ok=False,
            raw_exact_match_ok=False,
            fabricated_quote=False,
            required_docs_ok=False,
            anchor_hit_ok=False,
            conflict_ok=False,
            abstention_ok=False,
            strict_grounded_ok=False,
            reward=0.0,
            pred_verdict=None,
            failure_reasons=["json_parse_failed"],
        )

    verdict = str(pred.get("verdict") or "").strip().upper()
    evidence = pred.get("evidence")
    conflict_detail = str(pred.get("conflict_detail") or "").strip()
    answer = str(pred.get("answer") or "").strip()
    reasons: list[str] = []

    if verdict not in VERDICTS or not isinstance(evidence, list) or not answer:
        if verdict not in VERDICTS:
            reasons.append("invalid_verdict")
        if not isinstance(evidence, list):
            reasons.append("evidence_not_list")
        if not answer:
            reasons.append("empty_answer")
        return VerificationResult(
            parse_ok=False,
            verdict_ok=False,
            quote_verbatim_ok=False,
            raw_exact_match_ok=False,
            fabricated_quote=False,
            required_docs_ok=False,
            anchor_hit_ok=False,
            conflict_ok=False,
            abstention_ok=False,
            strict_grounded_ok=False,
            reward=0.0,
            pred_verdict=verdict or None,
            failure_reasons=reasons,
        )

    gold_verdict = gc_item.verdict
    verdict_ok = verdict == gold_verdict
    if not verdict_ok:
        reasons.append(f"wrong_verdict:{verdict}!={gold_verdict}")

    docs_raw = gc_item.docs
    docs_norm = {k: normalize_ws(v) for k, v in docs_raw.items()}

    fabricated = False
    valid_quotes: list[tuple[str, str]] = []
    raw_matches = 0

    for ev in evidence:
        if not isinstance(ev, dict):
            fabricated = True
            reasons.append("evidence_entry_not_object")
            continue
        did = str(ev.get("doc_id") or "").strip()
        q_raw = str(ev.get("quote") or "").strip()
        q_norm = normalize_ws(q_raw)
        if did not in docs_norm:
            fabricated = True
            reasons.append(f"unknown_doc_id:{did}")
            continue
        if len(q_norm) < MIN_QUOTE_CHARS or len(q_norm) > MAX_QUOTE_CHARS:
            fabricated = True
            reasons.append(f"quote_length_out_of_bounds:{len(q_norm)}")
            continue
        if q_norm in docs_norm[did]:
            valid_quotes.append((did, q_norm))
            if q_raw in docs_raw[did]:
                raw_matches += 1
        else:
            fabricated = True
            reasons.append(f"quote_not_verbatim_in:{did}")

    raw_exact_match_ok = (len(valid_quotes) == len(evidence)) and (raw_matches == len(evidence)) and not fabricated

    if gold_verdict == "UNVERIFIABLE":
        abstention_ok = (len(evidence) == 0) and (conflict_detail == "")
        if not abstention_ok:
            reasons.append("non_empty_evidence_or_conflict_on_unverifiable")
        quote_verbatim_ok = not fabricated
        required_docs_ok = abstention_ok
        anchor_hit_ok = abstention_ok
        conflict_ok = conflict_detail == ""
        strict_ok = verdict_ok and abstention_ok and not fabricated
    else:
        abstention_ok = True
        quote_verbatim_ok = (
            1 <= len(evidence) <= MAX_EVIDENCE_QUOTES
            and len(valid_quotes) == len(evidence)
            and not fabricated
        )
        if not quote_verbatim_ok and not fabricated:
            reasons.append(f"invalid_evidence_count:{len(evidence)}")

        req_docs = gc_item.required_docs()
        cited_docs = {did for did, _ in valid_quotes}
        required_docs_ok = all(rd in cited_docs for rd in req_docs)
        if not required_docs_ok:
            missing_docs = [rd for rd in req_docs if rd not in cited_docs]
            reasons.append(f"missing_required_docs:{','.join(missing_docs)}")

        # Check decisive anchors inside valid verbatim quotes from required doc(s).
        if gc_item.gold_anchors_by_doc:
            anchor_hit_ok = True
            for rd, rd_anchors in gc_item.gold_anchors_by_doc.items():
                norm_anchors = [normalize_ws(a).lower() for a in rd_anchors if normalize_ws(a)]
                if not norm_anchors:
                    continue
                rd_quotes_lower = [qn.lower() for did, qn in valid_quotes if did == rd]
                combined_rd = " ".join(rd_quotes_lower)
                if not all(a in combined_rd for a in norm_anchors):
                    anchor_hit_ok = False
                    reasons.append(f"missing_anchors_in:{rd}")
        else:
            norm_anchors = [normalize_ws(a).lower() for a in gc_item.gold_anchors if normalize_ws(a)]
            if not norm_anchors:
                anchor_hit_ok = required_docs_ok and len(valid_quotes) > 0
            elif len(req_docs) == 1:
                gd = req_docs[0]
                anchor_hit_ok = any(
                    did == gd and all(a in qn.lower() for a in norm_anchors)
                    for did, qn in valid_quotes
                )
            else:
                # Multi-doc flat anchors: every anchor must appear in a valid quote from one of the required docs.
                req_quotes_combined = " ".join(qn.lower() for did, qn in valid_quotes if did in req_docs)
                anchor_hit_ok = required_docs_ok and all(a in req_quotes_combined for a in norm_anchors)
            if not anchor_hit_ok:
                reasons.append("missing_gold_anchors")

        if gold_verdict == "CONTRADICTED":
            doc_val = normalize_ws(gc_item.doc_value).lower()
            conflict_ok = bool(conflict_detail) and (
                not doc_val or doc_val in normalize_ws(conflict_detail).lower()
            )
            if not conflict_ok:
                reasons.append("missing_or_incomplete_conflict_detail")
        else:
            conflict_ok = conflict_detail == ""
            if not conflict_ok:
                reasons.append("non_empty_conflict_detail_on_supported")

        strict_ok = verdict_ok and quote_verbatim_ok and required_docs_ok and anchor_hit_ok and conflict_ok

    if fabricated:
        reward = -0.25
    elif strict_ok:
        reward = 1.0
    elif verdict_ok and quote_verbatim_ok:
        reward = 0.40
    elif verdict_ok:
        reward = 0.15
    else:
        reward = 0.0

    return VerificationResult(
        parse_ok=True,
        verdict_ok=verdict_ok,
        quote_verbatim_ok=quote_verbatim_ok,
        raw_exact_match_ok=raw_exact_match_ok,
        fabricated_quote=fabricated,
        required_docs_ok=required_docs_ok,
        anchor_hit_ok=anchor_hit_ok,
        conflict_ok=conflict_ok,
        abstention_ok=abstention_ok,
        strict_grounded_ok=strict_ok,
        reward=reward,
        pred_verdict=verdict,
        n_quotes=len(evidence),
        n_valid_quotes=len(valid_quotes),
        failure_reasons=reasons,
    )


def _summarize_group(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"total": 0}
    return {
        "total": n,
        "parse_rate": round(sum(1 for r in records if r["parse_ok"]) / n, 4),
        "verdict_acc": round(sum(1 for r in records if r["verdict_ok"]) / n, 4),
        "quote_verbatim_rate": round(sum(1 for r in records if r["quote_verbatim_ok"]) / n, 4),
        "raw_exact_match_rate": round(sum(1 for r in records if r["raw_exact_match_ok"]) / n, 4),
        "quote_fabrication_rate": round(sum(1 for r in records if r["fabricated_quote"]) / n, 4),
        "required_docs_rate": round(sum(1 for r in records if r["required_docs_ok"]) / n, 4),
        "anchor_hit_rate": round(sum(1 for r in records if r["anchor_hit_ok"]) / n, 4),
        "conflict_acc": round(sum(1 for r in records if r["conflict_ok"]) / n, 4),
        "abstention_acc": round(sum(1 for r in records if r["abstention_ok"]) / n, 4),
        "strict_grounded_acc": round(sum(1 for r in records if r["strict_grounded_ok"]) / n, 4),
        "mean_reward": round(sum(float(r["reward"]) for r in records) / n, 4),
        "avg_completion_tokens": round(sum(float(r.get("completion_tokens", 0)) for r in records) / n, 1),
        "truncation_rate": round(sum(1 for r in records if r.get("finish_reason") == "length") / n, 4),
    }


def aggregate_results(scored_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute overall metrics plus top-level by_split, by_regime, by_verdict, and by_host breakdowns."""
    summary = _summarize_group(scored_records)
    for field_name, out_key in (
        ("split", "by_split"),
        ("regime", "by_regime"),
        ("gold_verdict", "by_verdict"),
        ("host", "by_host"),
    ):
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in scored_records:
            buckets[str(rec.get(field_name) or "unknown")].append(rec)
        summary[out_key] = {k: _summarize_group(v) for k, v in sorted(buckets.items())}
    return summary
