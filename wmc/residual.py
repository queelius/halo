"""Template-free, gold-free local residual-coverage verifier, anti-merge detector & OOD boilerplate filter.

Combines `what-must-cross/src/residual.py` (frozen `(12, 5)` gap/line residual check + `check_anti_merge`),
`experiments/ood_boilerplate/ood_verifier.py` (repeating-line filter + seen-region boilerplate suppression),
and `experiments/ood_loghub/run_loghub_ood.py` (`locate_log_residual`).
100% Python standard library.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from typing import Any

from . import validator as V

MONTHS: dict[str, set[str]] = {
    "01": {"jan", "january"},
    "02": {"feb", "february"},
    "03": {"mar", "march"},
    "04": {"apr", "april"},
    "05": {"may"},
    "06": {"jun", "june"},
    "07": {"jul", "july"},
    "08": {"aug", "august"},
    "09": {"sep", "sept", "september"},
    "10": {"oct", "october"},
    "11": {"nov", "november"},
    "12": {"dec", "december"},
}

MAX_GAP_RESID_TOKENS = 12
MAX_LINE_RESID_TOKENS = 5


def normalize_with_raw_map(text: str) -> tuple[str, list[int]]:
    """Decode recognized escapes once left-to-right, returning `(norm_text, norm_to_raw_char_idx)`."""
    out_chars: list[str] = []
    raw_map: list[int] = []
    pos = 0
    for m in V.ESCAPE.finditer(text):
        s, e = m.start(), m.end()
        if s > pos:
            chunk = text[pos:s]
            out_chars.append(chunk)
            raw_map.extend(range(pos, s))
        decoded = json.loads('"' + m.group(0) + '"')
        out_chars.append(decoded)
        raw_map.extend([s] * len(decoded))
        pos = e
    if pos < len(text):
        out_chars.append(text[pos:])
        raw_map.extend(range(pos, len(text)))
    norm_text = "".join(out_chars)
    raw_map.append(len(text))
    return norm_text, raw_map


def word_token_spans(norm_text: str) -> tuple[list[str], list[tuple[int, int]]]:
    """Return `(tokens, [(char_start, char_end), ...])` matching `validator.word_tokens` exactly."""
    tokens: list[str] = []
    spans: list[tuple[int, int]] = []
    st: int | None = None
    for idx, ch in enumerate(norm_text):
        if ch.isalpha() or ch.isdigit():
            if st is None:
                st = idx
        elif st is not None:
            tokens.append(norm_text[st:idx])
            spans.append((st, idx))
            st = None
    if st is not None:
        tokens.append(norm_text[st:])
        spans.append((st, len(norm_text)))
    return tokens, spans


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for s, e in sorted(intervals):
        if e <= s:
            continue
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def add_window_around(
    intervals: list[tuple[int, int]],
    center: int,
    width: int,
    lo: int,
    hi: int,
) -> list[tuple[int, int]]:
    """Add a window of width `width` centered on `center` within `[lo, hi]`, expanding if already covered."""
    if hi - lo <= 0:
        return merge_intervals(intervals)
    cur = merge_intervals(intervals)
    cur_total = sum(e - s for s, e in cur)
    if cur_total >= hi - lo:
        return [(lo, hi)]

    c = max(lo, min(hi, center))
    w = min(width, hi - lo)
    s = max(lo, min(hi - w, c - w // 2))
    e = s + w

    cand = merge_intervals(cur + [(s, e)])
    if sum(b - a for a, b in cand) > cur_total:
        return cand

    for a, b in cur:
        if a <= c <= b:
            add_r = min(width, hi - b)
            rem = width - add_r
            add_l = min(rem, a - lo)
            return merge_intervals(cur + [(a - add_l, b + add_r)])
    pos = lo
    for a, b in cur:
        if pos < a:
            return merge_intervals(cur + [(pos, min(hi, pos + width))])
        pos = max(pos, b)
    if pos < hi:
        return merge_intervals(cur + [(pos, min(hi, pos + width))])
    return cur


def _adjacent_metadata_tokens(recs: list[dict[str, str]], g_idx: int) -> set[str]:
    adj: set[str] = set()
    for j in (g_idx - 1, g_idx):
        if 0 <= j < len(recs):
            for ut in V.word_tokens(str(recs[j].get("user", ""))):
                adj.add(ut.lower())
            dstr = str(recs[j].get("date", ""))
            if len(dstr) == 10 and dstr[4] == "-" and dstr[7] == "-":
                y, m, d = dstr.split("-")
                adj.update([y, m, d])
                if m.isdigit():
                    adj.add(str(int(m)))
                    adj.update(MONTHS.get(m, ()))
                if d.isdigit():
                    adj.add(str(int(d)))
    return adj


def check_anti_merge(recs: list[dict[str, str]] | None, doc_text: str) -> dict[str, Any]:
    """Template-free, OOD-general anti-merge self-consistency check.

    Flags any returned record whose `text` spans multiple raw lines and contains an internal line
    whose normalized structural signature repeats across the document body (>= 2 occurrences)
    with structural cues. Verified 0/192 false alarms on ground truth.
    """
    if not recs:
        return {"ok": True, "reason": "empty", "fail_raw_char": None}
    h = V.header_end(doc_text)
    body = doc_text[h:]

    multi = [
        (i, str(r.get("text", "")).split("\n"))
        for i, r in enumerate(recs)
        if isinstance(r, dict) and "\n" in str(r.get("text", ""))
    ]
    if not multi:
        return {"ok": True, "reason": "ok", "fail_raw_char": None}

    def line_sig(ln: str) -> str:
        s = ln.strip()
        if not s:
            return ""
        s = re.sub(r'"[^"]*"', "<Q>", s)
        s = re.sub(r"\b\d{4}[-./]\d{2}[-./]\d{2}\b|\b\d{2}[-./]\d{2}[-./]\d{4}\b|\b\d+\b", "<N>", s)
        return " ".join(s.split()[:3])

    body_sigs = Counter(line_sig(ln) for ln in body.split("\n") if ln.strip())
    for idx, lns in multi:
        for ln in lns[1:]:
            sg = line_sig(ln)
            if sg and body_sigs[sg] >= 2 and (
                "<Q>" in sg
                or "<N>" in sg
                or sg.endswith((":", "."))
                or (len(sg.split()) <= 2 and body_sigs[sg] >= 3)
            ):
                pos = doc_text.find(ln.strip(), h)
                fail_c = pos if pos >= h else h
                return {"ok": False, "reason": f"greedy_merge_rec_{idx}", "fail_raw_char": fail_c}
    return {"ok": True, "reason": "ok", "fail_raw_char": None}


def locate_residual_failure(
    recs: list[dict[str, str]] | None,
    text: str,
    *,
    max_gap_resid: int = MAX_GAP_RESID_TOKENS,
    max_line_resid: int = MAX_LINE_RESID_TOKENS,
) -> dict[str, Any]:
    """Check strict left-to-right coverage and return earliest raw failure offset if any."""
    boundary = V.header_end(text)
    if not recs:
        return {
            "ok": False,
            "reason": "empty_records",
            "fail_raw_char": boundary,
            "max_gap_resid": None,
            "max_line_resid": None,
        }

    norm_full, raw_map = normalize_with_raw_map(text)
    all_tokens, tok_spans = word_token_spans(norm_full)
    prefix = len(V.word_tokens(V.normalize_document(text[:boundary])))
    n_tot = len(all_tokens)

    positions: dict[str, list[int]] = defaultdict(list)
    for i, tok in enumerate(all_tokens):
        positions[tok].append(i)

    cursor = prefix
    matched: list[tuple[int, int]] = []
    for r in recs:
        pt = V.word_tokens(str(r.get("text", "")))
        if not pt:
            fail_norm = tok_spans[cursor][0] if cursor < len(tok_spans) else len(norm_full)
            return {
                "ok": False,
                "reason": "empty_record_text",
                "fail_raw_char": max(boundary, raw_map[fail_norm]),
                "max_gap_resid": None,
                "max_line_resid": None,
            }
        found = None
        for p in positions.get(pt[0], ()):
            if p >= cursor and all_tokens[p : p + len(pt)] == pt:
                found = (p, p + len(pt))
                break
        if found is None:
            fail_norm = tok_spans[cursor][0] if cursor < len(tok_spans) else len(norm_full)
            return {
                "ok": False,
                "reason": "non_monotonic_or_missing",
                "fail_raw_char": max(boundary, raw_map[fail_norm]),
                "max_gap_resid": None,
                "max_line_resid": None,
            }
        matched.append(found)
        cursor = found[1]

    gaps = [(0, prefix, matched[0][0])]
    for i in range(len(matched) - 1):
        gaps.append((i + 1, matched[i][1], matched[i + 1][0]))
    gaps.append((len(matched), matched[-1][1], n_tot))

    worst_gap_resid = 0
    worst_line_resid = 0
    first_fail: tuple[str, int] | None = None

    for g_idx, gs, ge in gaps:
        if gs >= ge:
            continue
        adj = _adjacent_metadata_tokens(recs, g_idx)
        gtoks = [t for t in all_tokens[gs:ge] if t.lower() not in adj]
        g_len = len(gtoks)
        worst_gap_resid = max(worst_gap_resid, g_len)

        c0 = tok_spans[gs][0]
        c1 = tok_spans[ge - 1][1]
        cur_c = c0
        gap_line_fail_c: int | None = None
        for raw_ln in norm_full[c0:c1].splitlines(keepends=True):
            lt = [t for t in V.word_tokens(raw_ln) if t.lower() not in adj]
            worst_line_resid = max(worst_line_resid, len(lt))
            if len(lt) > max_line_resid and gap_line_fail_c is None:
                gap_line_fail_c = cur_c
            cur_c += len(raw_ln)

        if first_fail is None:
            if gap_line_fail_c is not None:
                first_fail = ("uncovered_line_residual", max(boundary, raw_map[gap_line_fail_c]))
            elif g_len > max_gap_resid:
                first_fail = ("uncovered_gap_residual", max(boundary, raw_map[c0]))

    if first_fail is not None:
        return {
            "ok": False,
            "reason": first_fail[0],
            "fail_raw_char": first_fail[1],
            "max_gap_resid": worst_gap_resid,
            "max_line_resid": worst_line_resid,
        }
    return {
        "ok": True,
        "reason": "ok",
        "fail_raw_char": None,
        "max_gap_resid": worst_gap_resid,
        "max_line_resid": worst_line_resid,
    }


def _norm_boilerplate_line(ln: str) -> str:
    toks = [re.sub(r"\d+", "<N>", t.lower()) for t in V.word_tokens(ln)]
    return " ".join(toks)


def _repeating_boilerplate_lines(body: str, min_repeats: int = 3) -> set[str]:
    counts = Counter(_norm_boilerplate_line(ln) for ln in body.split("\n") if ln.strip())
    out: set[str] = set()
    for norm_ln, cnt in counts.items():
        if cnt < min_repeats:
            continue
        quoted = re.findall(r'"[^"]*"', norm_ln)
        if any(len(q) > 30 for q in quoted):
            continue
        out.add(norm_ln)
    return out


def _is_contained(a: int, b: int, intervals: list[tuple[int, int]]) -> bool:
    merged = merge_intervals(intervals)
    return any(s <= a and b <= e for s, e in merged)


def locate_ood_failure(
    recs: list[dict[str, str]] | None,
    doc_text: str,
    *,
    mode: str = "ood_general",
    seen_intervals: list[tuple[int, int]] | None = None,
    max_gap_resid: int = MAX_GAP_RESID_TOKENS,
    max_line_resid: int = MAX_LINE_RESID_TOKENS,
    max_seen_boilerplate_chars: int = 1000,
) -> dict[str, Any]:
    """OOD-general residual verifier with anti-merge, repeating-line filter, & seen-region suppression."""
    if mode == "naive_residual":
        return locate_residual_failure(recs, doc_text, max_gap_resid=max_gap_resid, max_line_resid=max_line_resid)

    if recs:
        mchk = check_anti_merge(recs, doc_text)
        if not mchk["ok"]:
            return {
                "ok": False,
                "reason": mchk["reason"],
                "fail_raw_char": mchk["fail_raw_char"],
                "max_gap_resid": 0,
                "max_line_resid": 0,
                "suppressed_seen_gaps": 0,
            }

    boundary = V.header_end(doc_text)
    if not recs:
        return {
            "ok": False,
            "reason": "empty_records",
            "fail_raw_char": boundary,
            "max_gap_resid": None,
            "max_line_resid": None,
            "suppressed_seen_gaps": 0,
        }

    norm_full, raw_map = normalize_with_raw_map(doc_text)
    all_tokens, tok_spans = word_token_spans(norm_full)
    n_tok = len(all_tokens)
    body_tok_start = len(V.word_tokens(V.normalize_document(doc_text[:boundary])))
    norm_body_char_start = tok_spans[body_tok_start][0] if body_tok_start < n_tok else 0
    rep_lines = _repeating_boilerplate_lines(norm_full[norm_body_char_start:], min_repeats=3)

    idx_by_tok: dict[str, list[int]] = {}
    for i in range(body_tok_start, n_tok):
        idx_by_tok.setdefault(all_tokens[i], []).append(i)

    cursor = body_tok_start
    matched_spans: list[tuple[int, int]] = []
    for rec in recs:
        rtoks = V.word_tokens(str(rec.get("text", "")))
        if not rtoks:
            continue
        k = len(rtoks)
        found = None
        for pos in idx_by_tok.get(rtoks[0], ()):
            if pos >= cursor and pos + k <= n_tok and all_tokens[pos : pos + k] == rtoks:
                found = pos
                break
        if found is None:
            fail_c = raw_map[tok_spans[min(cursor, n_tok - 1)][0]] if n_tok else boundary
            return {
                "ok": False,
                "reason": "non_monotonic_or_missing_text",
                "fail_raw_char": max(boundary, fail_c),
                "max_gap_resid": None,
                "max_line_resid": None,
                "suppressed_seen_gaps": 0,
            }
        matched_spans.append((found, found + k))
        cursor = found + k

    if not matched_spans:
        return {
            "ok": False,
            "reason": "no_matched_spans",
            "fail_raw_char": boundary,
            "max_gap_resid": None,
            "max_line_resid": None,
            "suppressed_seen_gaps": 0,
        }

    gaps: list[tuple[int, int, int]] = [(0, body_tok_start, matched_spans[0][0])]
    for i in range(len(matched_spans) - 1):
        gaps.append((i + 1, matched_spans[i][1], matched_spans[i + 1][0]))
    gaps.append((len(matched_spans), matched_spans[-1][1], n_tok))

    worst_gap_resid = 0
    worst_line_resid = 0
    first_fail: tuple[str, int] | None = None
    suppressed_seen = 0
    seen_ivs = seen_intervals or []

    for g_idx, gs, ge in gaps:
        if gs >= ge:
            continue
        adj = _adjacent_metadata_tokens(recs, g_idx)
        c0 = tok_spans[gs][0]
        c1 = tok_spans[ge - 1][1]
        raw_g0 = max(boundary, raw_map[c0])
        raw_g1 = max(boundary, raw_map[min(c1, len(raw_map) - 1)])

        non_rep_tokens: list[str] = []
        cur_c = c0
        gap_line_fail_c: int | None = None
        for raw_ln in norm_full[c0:c1].splitlines(keepends=True):
            if _norm_boilerplate_line(raw_ln) in rep_lines:
                cur_c += len(raw_ln)
                continue
            lt = [t for t in V.word_tokens(raw_ln) if t.lower() not in adj]
            non_rep_tokens.extend(lt)
            worst_line_resid = max(worst_line_resid, len(lt))
            if len(lt) > max_line_resid and gap_line_fail_c is None:
                gap_line_fail_c = cur_c
            cur_c += len(raw_ln)

        g_len = len(non_rep_tokens)
        worst_gap_resid = max(worst_gap_resid, g_len)
        is_fail = gap_line_fail_c is not None or g_len > max_gap_resid
        if is_fail:
            # Seen-region boilerplate suppression (`ood_general`)
            if (
                mode == "ood_general"
                and seen_ivs
                and (raw_g1 - raw_g0) <= max_seen_boilerplate_chars
                and _is_contained(raw_g0, raw_g1, seen_ivs)
            ):
                suppressed_seen += 1
                continue
            if first_fail is None:
                if gap_line_fail_c is not None:
                    first_fail = ("uncovered_line_residual", max(boundary, raw_map[gap_line_fail_c]))
                else:
                    first_fail = ("uncovered_gap_residual", raw_g0)

    if first_fail is not None:
        return {
            "ok": False,
            "reason": first_fail[0],
            "fail_raw_char": first_fail[1],
            "max_gap_resid": worst_gap_resid,
            "max_line_resid": worst_line_resid,
            "suppressed_seen_gaps": suppressed_seen,
        }
    return {
        "ok": True,
        "reason": "ok",
        "fail_raw_char": None,
        "max_gap_resid": worst_gap_resid,
        "max_line_resid": worst_line_resid,
        "suppressed_seen_gaps": suppressed_seen,
    }


def locate_log_residual(rows: list[dict[str, str]] | None, text: str) -> dict[str, Any]:
    """Template-free line-coverage residual check for real multi-system Loghub archives."""
    line_items: list[tuple[int, int, str]] = []
    pos = 0
    for raw_ln in text.splitlines(keepends=True):
        end = pos + len(raw_ln)
        s = raw_ln.strip()
        if s:
            line_items.append((pos, end, s))
        pos = end
    if not rows:
        return {
            "ok": False,
            "reason": "no_rows",
            "fail_raw_char": 0,
            "matched_lines": 0,
            "total_lines": len(line_items),
        }

    cursor = 0
    matched_idx: set[int] = set()
    for r in rows:
        ts = str(r.get("timestamp", "")).strip()
        ct = str(r.get("content", "")).strip()
        if not ct or not ts:
            continue
        found = None
        for i in range(cursor, len(line_items)):
            ln = line_items[i][2]
            if ct in ln and ts in ln and len(ct) <= len(ln) - 5:
                found = i
                break
        if found is None:
            continue
        matched_idx.add(found)
        cursor = found + 1

    unmatched = [i for i in range(len(line_items)) if i not in matched_idx]
    if unmatched:
        return {
            "ok": False,
            "reason": "uncovered_log_line",
            "fail_raw_char": line_items[unmatched[0]][0],
            "matched_lines": len(matched_idx),
            "total_lines": len(line_items),
        }
    return {
        "ok": True,
        "reason": "ok",
        "fail_raw_char": None,
        "matched_lines": len(matched_idx),
        "total_lines": len(line_items),
    }
