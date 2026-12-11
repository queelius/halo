"""Separate changes in channel choice and conditional response on the paired prefill grid.

This is arithmetic on the outputs from the four interventions. Re-supplying the original
header can change a continuation. Keep that mismatch in the decomposition.
"""

from collections import Counter, defaultdict

from harmony_mirage.paired import TaskPair, compare


def entries(rows):
    return {
        "correct": sum(r["exact"] for r in rows),
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "completion_tokens": sum(r["completion_tokens"] for r in rows),
        "supplied_tokens": sum(r["prefill_tokens"] for r in rows),
        "hit_cap": sum(r["finish_reason"] == "length" for r in rows),
    }


def summarize(rows, scale):
    result = compare(rows)
    return {
        "delta_pp": scale * result["delta_pp"],
        "task_bootstrap_95_pp": [scale * x for x in result["task_bootstrap_95_pp"]],
    }


def contrast(groups, panel, before, after):
    """Give equal weight to both orders of changing checkpoint and header policy."""
    models = (before, after)
    choices = ("analysis", "final")
    cells = {(i, c): groups[m, panel, "medium-" + c] for i, m in enumerate(models) for c in ("auto", *choices)}
    ids = cells[0, "auto"].keys()
    if not ids or any(rows.keys() != ids for rows in cells.values()):
        raise ValueError("Control task mismatch")
    shifts = Counter()
    pairings = defaultdict(list)
    scores = defaultdict(list)
    identical = Counter()
    eligible = 0
    for uid in ids:
        identity = {
            (rows[uid]["seed"], rows[uid]["prompt_sha256"], rows[uid]["prompt_tokens"]) for rows in cells.values()
        }
        if len(identity) != 1:
            raise ValueError("Control prompt mismatch")
        a, b = (cells[i, "auto"][uid] for i in range(2))
        c, d = a["observed_first"], b["observed_first"]
        shifts[c + " to " + d] += 1
        if c not in choices or d not in choices:
            continue
        eligible += 1
        aa, ab, ba, bb = [cells[i, header][uid] for i in range(2) for header in (c, d)]
        for r, name in (
            (a, "auto_before"),
            (b, "auto_after"),
            (aa, "before_header_before"),
            (ab, "before_header_after"),
            (ba, "after_header_before"),
            (bb, "after_header_after"),
        ):
            scores[name].append(r)
        identical[before] += a["response_sha256"] == aa["response_sha256"]
        identical[after] += b["response_sha256"] == bb["response_sha256"]
        pairs = {
            "total": ((a,), (b,)),
            "header_choice": ((aa, ba), (ab, bb)),
            "conditional_response": ((aa, ab), (ba, bb)),
            "same_header_mismatch": ((bb, a), (b, aa)),
        }
        for label, (left, right) in pairs.items():
            pairings[label].append(
                TaskPair(
                    "control",
                    panel,
                    uid,
                    len(left),
                    sum(int(r["exact"]) for r in left),
                    sum(int(r["exact"]) for r in right),
                )
            )
        if (
            sum(pairings[k][-1].delta for k in ("header_choice", "conditional_response"))
            + 2 * pairings["same_header_mismatch"][-1].delta
            != 2 * pairings["total"][-1].delta
        ):
            raise ValueError("Score decomposition failed")
    return {
        "before": before,
        "after": after,
        "n": len(ids),
        "eligible": eligible,
        "excluded": len(ids) - eligible,
        "header_changes": shifts,
        "same_header_identical_tokens": identical,
        "cells": {k: entries(v) for k, v in scores.items()},
        # The residual is a difference of two gaps. The two main terms are averages over two paths.
        "terms": {k: summarize(v, 2 if k == "same_header_mismatch" else 1) for k, v in pairings.items()},
    }


def account(groups, panel, midpoint):
    comparisons = (
        ("self_code", "harmony"),
        ("base", "self_code"),
        ("base", "harmony"),
        ("self_code", midpoint),
        ("harmony", midpoint),
    )
    return {b + "_minus_" + a: contrast(groups, panel, a, b) for a, b in comparisons}
