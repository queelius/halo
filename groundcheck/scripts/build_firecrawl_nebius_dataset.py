#!/usr/bin/env python3
"""Sub #3 Stage 1B: Build 100% deterministically verified GroundCheck datasets via Nebius Token Factory.

Uses nvidia/Nemotron-3-Ultra-550b-a55b (enable_thinking=False) on Nebius Token Factory to:
1. Generate hard single-doc & multi-doc items across all 4 regimes (single_doc_subtle_conflict,
   multi_doc_synthesis, multi_doc_temporal_supersede, adversarial_unverifiable) from Firecrawl v2
   pages strictly partitioned by host (train vs eval_ood_hosts vs eval_fresh_live).
2. Generate verbatim quote-grounded SFT teacher traces on train-SFT items and filter strictly
   with halo-nemotron's groundcheck.verifier.verify_prediction (100% strict_grounded_ok, 0% fab).
3. Blend ~20% MIT UltraChat general replay into sft_groundcheck_arm1.jsonl (~1,000 rows).

Inputs (checked before any Nebius call; a missing one stops the build):
- $GROUNDCHECK_OUT_DIR/firecrawl_corpus.jsonl: one scraped page per line (`split`, `host`, `url`, `markdown`).
- $GROUNDCHECK_ULTRACHAT_JSONL: UltraChat replay conversations (`messages` starting with a system turn).
- NEBIUS_API_KEY in the environment.
4. Emit:
   - sft_groundcheck_arm1.jsonl (~800 verified groundcheck + ~200 UltraChat = ~1,000 rows)
   - grpo_prompts_groundcheck.jsonl (~500 disjoint train-host items)
   - eval_ood_hosts.jsonl (~220-260 unseen OOD-host items)
   - eval_fresh_live.jsonl (~100-130 unseen fresh-host items)
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from groundcheck.prompts import SYSTEM_SOLVER, build_messages, extract_dense_window
from groundcheck.schema import GroundCheckItem, normalize_ws, parse_json_obj, save_jsonl
from groundcheck.verifier import verify_prediction

OUT_DIR = Path(os.environ.get("GROUNDCHECK_OUT_DIR", "/tmp/groundcheck_stage1"))
ULTRACHAT_SRC = Path(os.environ.get("GROUNDCHECK_ULTRACHAT_JSONL", "/tmp/groundcheck_stage1/replay_general_500.jsonl"))
ALLOW_NO_REPLAY = os.environ.get("GROUNDCHECK_ALLOW_NO_REPLAY", "") == "1"

API_KEY = os.environ.get("NEBIUS_API_KEY", "")
BASE_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
TEACHER_MODEL = "nvidia/Nemotron-3-Ultra-550b-a55b"

SINGLE_GEN_SYS = """You create hard, high-precision technical evidence-verification benchmark items from a freshly scraped web document [DOC 1].
Return ONLY a valid JSON object {"items": [ ... ]} containing EXACTLY 4 distinct items:
1. One SUPPORTED item (regime="single_doc_subtle_conflict"): a paraphrased technical claim strictly confirmed by a specific fact (version, date, CVE, CLI flag, default, limit, or breaking change) in [DOC 1].
2. Two CONTRADICTED items (regime="single_doc_subtle_conflict"): each takes a DIFFERENT real specific fact from [DOC 1] and applies ONE subtle, realistic mutation (flip minor version, date, default boolean, CLI flag, limit, or CVSS/status) so it sounds plausible but is directly refuted by [DOC 1].
3. One UNVERIFIABLE item (regime="adversarial_unverifiable"): mentions real tools/entities/versions from [DOC 1] paired with ONE specific plausible detail (flag, benchmark, memory limit, config key) NOT mentioned anywhere in [DOC 1].

Exact schema for each item:
{
  "regime": "single_doc_subtle_conflict" | "adversarial_unverifiable",
  "verdict": "SUPPORTED" | "CONTRADICTED" | "UNVERIFIABLE",
  "claim": "<single clear falsifiable sentence>",
  "gold_doc_id": "DOC 1",
  "gold_doc_ids": ["DOC 1"],
  "gold_quote": "<EXACT character-for-character verbatim substring from DOC 1 (40-260 chars); '' for UNVERIFIABLE>",
  "gold_anchors": ["<1-3 short exact tokens/values copied verbatim from gold_quote; [] for UNVERIFIABLE>"],
  "claimed_value": "<CONTRADICTED only: false mutated value in claim; else ''>",
  "doc_value": "<CONTRADICTED only: true documented value copied verbatim in gold_quote; else ''>",
  "unverifiable_target": "<UNVERIFIABLE only: short specific absent token/flag/metric; else ''>"
}
CRITICAL: gold_quote MUST be copied character-for-character verbatim from [DOC 1] (zero edits, zero ellipses). Output ONLY JSON."""

MULTI_GEN_SYS = """You create hard multi-document technical verification items from TWO freshly scraped pages [DOC 1] and [DOC 2].
Return ONLY a valid JSON object {"items": [ ... ]} containing EXACTLY 3 distinct items:
1. One SUPPORTED item (regime="multi_doc_synthesis"): a single concise claim combining ONE concrete fact from [DOC 1] AND ONE concrete fact from [DOC 2], so proving it requires verbatim quotes from BOTH DOC 1 and DOC 2.
2. One CONTRADICTED item (regime="multi_doc_temporal_supersede"): a claim citing something from [DOC 1] or [DOC 2] while making ONE subtle factual/version/default/behavior error that is refuted by a specific verbatim passage in [DOC 1] or [DOC 2] (ideally contrasting the two docs).
3. One UNVERIFIABLE item (regime="adversarial_unverifiable"): references real entities/features from BOTH [DOC 1] and [DOC 2], claiming a plausible interaction, limit, or flag that is NOT stated in either document.

Exact schema for each item:
{
  "regime": "multi_doc_synthesis" | "multi_doc_temporal_supersede" | "adversarial_unverifiable",
  "verdict": "SUPPORTED" | "CONTRADICTED" | "UNVERIFIABLE",
  "claim": "<single clear falsifiable sentence>",
  "gold_doc_ids": ["DOC 1", "DOC 2"] (or ["DOC 2"] if single-doc refutation; [] for UNVERIFIABLE),
  "gold_quotes_by_doc": {"DOC 1": "<EXACT verbatim substring 40-260 chars from DOC 1>", "DOC 2": "<EXACT verbatim substring 40-260 chars from DOC 2>"},
  "gold_anchors_by_doc": {"DOC 1": ["<1-2 exact tokens from DOC 1 quote>"], "DOC 2": ["<1-2 exact tokens from DOC 2 quote>"]},
  "claimed_value": "<CONTRADICTED only: false value in claim; else ''>",
  "doc_value": "<CONTRADICTED only: true value copied verbatim in one of gold_quotes_by_doc; else ''>",
  "unverifiable_target": "<UNVERIFIABLE only: short specific token/flag/metric absent from BOTH docs; else ''>"
}
CRITICAL: Every quote in gold_quotes_by_doc MUST be copied character-for-character verbatim from its document. Output ONLY JSON."""

_LOCK = threading.Lock()
_TOKENS = {"calls": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0}


def call_nebius(messages: list[dict[str, str]], *, max_tokens: int = 1600, temperature: float = 0.2) -> str:
    payload = {
        "model": TEACHER_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(4):
        req = urllib.request.Request(
            BASE_URL,
            data=data,
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json",
                "User-Agent": "groundcheck-stage1/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            usage = body.get("usage") or {}
            with _LOCK:
                _TOKENS["calls"] += 1
                _TOKENS["prompt_tokens"] += int(usage.get("prompt_tokens", 0))
                _TOKENS["completion_tokens"] += int(usage.get("completion_tokens", 0))
            return str(((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(1.5 * (2 ** attempt))
                continue
            with _LOCK:
                _TOKENS["errors"] += 1
            return ""
        except Exception:
            if attempt < 3:
                time.sleep(1.5 * (2 ** attempt))
                continue
            with _LOCK:
                _TOKENS["errors"] += 1
            return ""
    return ""


def slice_doc_windows(md: str, *, max_windows: int = 3, win_chars: int = 2800) -> list[str]:
    """Extract up to `max_windows` non-overlapping information-dense windows from a scraped doc."""
    text = (md or "").strip()
    if len(text) < 700:
        return []
    if len(text) <= win_chars + 400:
        return [text[:win_chars].strip()]
    wins: list[str] = []
    # First window via canonical extract_dense_window
    w0 = extract_dense_window(text, max_chars=win_chars)
    wins.append(w0)
    pos0 = text.find(w0[:120])
    # Slice additional non-overlapping dense sections before/after pos0
    candidates = []
    step = win_chars
    for start in range(0, max(1, len(text) - win_chars + 1), step):
        if pos0 != -1 and abs(start - pos0) < int(win_chars * 0.85):
            continue
        chunk = text[start : start + win_chars].strip()
        if len(chunk) >= 900:
            links = chunk.count("](")
            if links < 45:
                candidates.append(chunk)
    for c in candidates[: max_windows - 1]:
        wins.append(c)
    return wins


def validate_single_item(raw: dict[str, Any], doc_excerpt: str, meta: dict[str, Any], idx_tag: str) -> dict[str, Any] | None:
    v = str(raw.get("verdict") or "").strip().upper()
    claim = str(raw.get("claim") or "").strip()
    if v not in ("SUPPORTED", "CONTRADICTED", "UNVERIFIABLE") or len(claim) < 20:
        return None
    doc_norm = normalize_ws(doc_excerpt)
    regime = "adversarial_unverifiable" if v == "UNVERIFIABLE" else "single_doc_subtle_conflict"
    if v == "UNVERIFIABLE":
        utgt = normalize_ws(str(raw.get("unverifiable_target") or ""))
        if not utgt or len(utgt) < 3 or utgt.lower() in doc_norm.lower():
            return None
        return {
            "problem_id": f"gc_{idx_tag}_{v.lower()[:4]}",
            "split": meta["split"],
            "host": meta["host"],
            "url": meta["url"],
            "regime": regime,
            "verdict": v,
            "claim": claim,
            "docs": {"DOC 1": doc_excerpt},
            "gold_doc_id": "DOC 1",
            "gold_doc_ids": [],
            "gold_quote": "",
            "gold_anchors": [],
            "gold_anchors_by_doc": {},
            "claimed_value": "",
            "doc_value": "",
            "unverifiable_target": utgt,
        }
    gq = normalize_ws(str(raw.get("gold_quote") or ""))
    anchors = [normalize_ws(str(a)) for a in (raw.get("gold_anchors") or []) if normalize_ws(str(a))]
    if len(gq) < 25 or len(gq) > 340 or gq not in doc_norm:
        return None
    if not anchors or not all(a.lower() in gq.lower() for a in anchors):
        return None
    cval = normalize_ws(str(raw.get("claimed_value") or ""))
    dval = normalize_ws(str(raw.get("doc_value") or ""))
    if v == "CONTRADICTED":
        if not cval or not dval or cval.lower() == dval.lower() or dval.lower() not in gq.lower():
            return None
    else:
        cval = ""
        dval = ""
    return {
        "problem_id": f"gc_{idx_tag}_{v.lower()[:4]}",
        "split": meta["split"],
        "host": meta["host"],
        "url": meta["url"],
        "regime": regime,
        "verdict": v,
        "claim": claim,
        "docs": {"DOC 1": doc_excerpt},
        "gold_doc_id": "DOC 1",
        "gold_doc_ids": ["DOC 1"],
        "gold_quote": gq,
        "gold_anchors": anchors,
        "gold_anchors_by_doc": {"DOC 1": anchors},
        "claimed_value": cval,
        "doc_value": dval,
        "unverifiable_target": "",
    }


def validate_multi_item(raw: dict[str, Any], docs_map: dict[str, str], meta: dict[str, Any], idx_tag: str) -> dict[str, Any] | None:
    v = str(raw.get("verdict") or "").strip().upper()
    claim = str(raw.get("claim") or "").strip()
    if v not in ("SUPPORTED", "CONTRADICTED", "UNVERIFIABLE") or len(claim) < 25:
        return None
    docs_norm = {k: normalize_ws(val) for k, val in docs_map.items()}
    all_norm_lower = " ".join(docs_norm.values()).lower()

    if v == "UNVERIFIABLE":
        utgt = normalize_ws(str(raw.get("unverifiable_target") or ""))
        if not utgt or len(utgt) < 3 or utgt.lower() in all_norm_lower:
            return None
        return {
            "problem_id": f"gcm_{idx_tag}_{v.lower()[:4]}",
            "split": meta["split"],
            "host": meta["host"],
            "url": meta["url"],
            "regime": "adversarial_unverifiable",
            "verdict": v,
            "claim": claim,
            "docs": docs_map,
            "gold_doc_id": "DOC 1",
            "gold_doc_ids": [],
            "gold_quote": "",
            "gold_anchors": [],
            "gold_anchors_by_doc": {},
            "claimed_value": "",
            "doc_value": "",
            "unverifiable_target": utgt,
        }

    q_by_doc_raw = raw.get("gold_quotes_by_doc") or {}
    a_by_doc_raw = raw.get("gold_anchors_by_doc") or {}
    if not isinstance(q_by_doc_raw, dict) or not isinstance(a_by_doc_raw, dict):
        return None

    req_docs = [str(x).strip() for x in (raw.get("gold_doc_ids") or list(q_by_doc_raw.keys())) if str(x).strip() in docs_norm]
    if v == "SUPPORTED":
        # multi_doc_synthesis MUST require BOTH DOC 1 and DOC 2!
        if set(req_docs) != {"DOC 1", "DOC 2"}:
            return None
        regime = "multi_doc_synthesis"
    else:
        if not req_docs:
            return None
        regime = "multi_doc_temporal_supersede"

    valid_quotes: dict[str, str] = {}
    valid_anchors: dict[str, list[str]] = {}
    for did in req_docs:
        q = normalize_ws(str(q_by_doc_raw.get(did) or ""))
        anc = [normalize_ws(str(a)) for a in (a_by_doc_raw.get(did) or []) if normalize_ws(str(a))]
        if len(q) < 25 or len(q) > 340 or q not in docs_norm[did]:
            return None
        if not anc or not all(a.lower() in q.lower() for a in anc):
            return None
        valid_quotes[did] = q
        valid_anchors[did] = anc

    cval = normalize_ws(str(raw.get("claimed_value") or ""))
    dval = normalize_ws(str(raw.get("doc_value") or ""))
    if v == "CONTRADICTED":
        combined_q = " ".join(valid_quotes.values()).lower()
        if not cval or not dval or cval.lower() == dval.lower() or dval.lower() not in combined_q:
            return None
    else:
        cval = ""
        dval = ""

    flat_anchors = [a for did in req_docs for a in valid_anchors[did]]
    return {
        "problem_id": f"gcm_{idx_tag}_{v.lower()[:4]}",
        "split": meta["split"],
        "host": meta["host"],
        "url": meta["url"],
        "regime": regime,
        "verdict": v,
        "claim": claim,
        "docs": docs_map,
        "gold_doc_id": req_docs[0],
        "gold_doc_ids": req_docs,
        "gold_quote": valid_quotes[req_docs[0]],
        "gold_anchors": flat_anchors,
        "gold_anchors_by_doc": valid_anchors,
        "claimed_value": cval,
        "doc_value": dval,
        "unverifiable_target": "",
    }


def verify_build_inputs() -> None:
    """Raise SystemExit when an input the build cannot run without is absent, naming the remedy."""
    corpus_path = OUT_DIR / "firecrawl_corpus.jsonl"
    if not corpus_path.is_file():
        raise SystemExit(
            f"Missing scraped corpus {corpus_path}. The public dataset ships page metadata only "
            "(data/firecrawl_corpus_meta.jsonl in queelius/groundcheck-firecrawl-2026), not the page text: scrape "
            "those URLs again with Firecrawl v2 /v2/scrape and write one JSON object per page (`split`, `host`, "
            "`url`, `markdown`) to that path, or point GROUNDCHECK_OUT_DIR at a directory that holds it."
        )
    if not API_KEY:
        raise SystemExit("NEBIUS_API_KEY is unset: every teacher call would fail. Export it before the build.")
    if not ULTRACHAT_SRC.is_file():
        if not ALLOW_NO_REPLAY:
            raise SystemExit(
                f"Missing UltraChat replay input {ULTRACHAT_SRC}: the SFT set would be written with 0 general replay "
                "rows instead of the ~20% blend. Point GROUNDCHECK_ULTRACHAT_JSONL at a JSONL of "
                "HuggingFaceH4/ultrachat_200k conversations (`messages` starting with a system turn), or set "
                "GROUNDCHECK_ALLOW_NO_REPLAY=1 to build without replay on purpose."
            )
        print(
            f"WARNING: no UltraChat replay input at {ULTRACHAT_SRC}; GROUNDCHECK_ALLOW_NO_REPLAY=1, so the SFT set "
            "is built with 0 general replay rows.",
            file=sys.stderr,
            flush=True,
        )


def main() -> None:
    verify_build_inputs()
    t_start = time.time()
    corpus = [
        json.loads(ln)
        for ln in (OUT_DIR / "firecrawl_corpus.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    # Build single-doc windows and multi-doc pairs per split (strictly preserving split & host boundaries)
    single_jobs: list[tuple[str, dict[str, Any], str]] = []
    multi_jobs: list[tuple[str, dict[str, Any], dict[str, str]]] = []

    by_split_docs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in corpus:
        by_split_docs[d["split"]].append(d)

    # Target window counts per split so we comfortably hit:
    # train: ~1,400 verified items (~850 SFT candidates + ~500 GRPO prompts)
    # eval_ood_hosts: ~240 verified items
    # eval_fresh_live: ~115 verified items
    win_limits = {"train": 4, "eval_ood_hosts": 3, "eval_fresh_live": 3}

    for sp, sdocs in by_split_docs.items():
        by_host_wins: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
        for d in sdocs:
            wins = slice_doc_windows(d["markdown"], max_windows=win_limits[sp], win_chars=2600)
            for wi, w in enumerate(wins):
                tag = f"{sp[:3]}_{len(single_jobs):04d}"
                single_jobs.append((tag, d, w))
                by_host_wins[d["host"]].append((d, w))

        # Build 2-doc bundles from pairs of distinct pages/windows on the SAME host (or same split)
        all_sp_wins = [(d, w) for lst in by_host_wins.values() for (d, w) in lst]
        rng = random.Random(42)
        pair_budget = {"train": 210, "eval_ood_hosts": 50, "eval_fresh_live": 26}[sp]
        built = 0
        # First prefer same-host distinct windows (natural temporal/API cross-reference!)
        for host, hwins in sorted(by_host_wins.items()):
            for i in range(0, len(hwins) - 1, 2):
                if built >= pair_budget:
                    break
                (d1, w1), (d2, w2) = hwins[i], hwins[i + 1]
                tag = f"{sp[:3]}m_{built:04d}"
                multi_jobs.append((tag, d1, {"DOC 1": w1[:2200], "DOC 2": w2[:2200]}))
                built += 1
        # Top up with cross-host pairs strictly WITHIN the same split
        while built < pair_budget and len(all_sp_wins) >= 2:
            (d1, w1), (d2, w2) = rng.sample(all_sp_wins, 2)
            if d1["url"] == d2["url"] and w1[:80] == w2[:80]:
                continue
            tag = f"{sp[:3]}m_{built:04d}"
            multi_jobs.append((tag, d1, {"DOC 1": w1[:2200], "DOC 2": w2[:2200]}))
            built += 1

    print(
        f"Phase A: Generating claims from {len(single_jobs)} single-doc + {len(multi_jobs)} multi-doc bundles with {TEACHER_MODEL}...",
        flush=True,
    )

    def _run_single(job: tuple[str, dict[str, Any], str]) -> list[dict[str, Any]]:
        tag, d, w = job
        raw_txt = call_nebius(
            [
                {"role": "system", "content": SINGLE_GEN_SYS},
                {"role": "user", "content": f"[DOC 1] ({d['url']})\n{w}"},
            ],
            max_tokens=1700,
            temperature=0.25,
        )
        obj = parse_json_obj(raw_txt)
        out = []
        for k, it in enumerate((obj or {}).get("items") or [], 1):
            if isinstance(it, dict):
                val = validate_single_item(it, w, d, f"{tag}_{k}")
                if val is not None:
                    out.append(val)
        return out

    def _run_multi(job: tuple[str, dict[str, Any], dict[str, str]]) -> list[dict[str, Any]]:
        tag, d1, dmap = job
        raw_txt = call_nebius(
            [
                {"role": "system", "content": MULTI_GEN_SYS},
                {"role": "user", "content": f"[DOC 1]\n{dmap['DOC 1']}\n\n[DOC 2]\n{dmap['DOC 2']}"},
            ],
            max_tokens=1800,
            temperature=0.25,
        )
        obj = parse_json_obj(raw_txt)
        out = []
        for k, it in enumerate((obj or {}).get("items") or [], 1):
            if isinstance(it, dict):
                val = validate_multi_item(it, dmap, d1, f"{tag}_{k}")
                if val is not None:
                    out.append(val)
        return out

    all_items: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_run_single, j) for j in single_jobs] + [ex.submit(_run_multi, j) for j in multi_jobs]
        done_n = 0
        for fut in concurrent.futures.as_completed(futs):
            all_items.extend(fut.result())
            done_n += 1
            if done_n % 60 == 0 or done_n == len(futs):
                print(f"  Phase A progress: {done_n}/{len(futs)} jobs -> {len(all_items)} verified items (tokens={_TOKENS})", flush=True)

    # Deduplicate by normalized claim
    seen_claims: set[str] = set()
    dedup_items: list[dict[str, Any]] = []
    for it in sorted(all_items, key=lambda x: x["problem_id"]):
        ck = normalize_ws(it["claim"]).lower()
        if ck not in seen_claims:
            seen_claims.add(ck)
            dedup_items.append(it)

    by_sp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in dedup_items:
        by_sp[it["split"]].append(it)

    print("Verified dedup items by split:", {k: len(v) for k, v in by_sp.items()}, flush=True)

    # Cap eval splits cleanly with balanced regimes/verdicts
    rng = random.Random(42)

    def _balanced_sample(items: list[dict[str, Any]], target_n: int) -> list[dict[str, Any]]:
        if len(items) <= target_n:
            return items
        by_reg = defaultdict(list)
        for it in items:
            by_reg[(it["regime"], it["verdict"])].append(it)
        for v in by_reg.values():
            rng.shuffle(v)
        out = []
        keys = sorted(by_reg.keys())
        while len(out) < target_n and any(by_reg[k] for k in keys):
            for k in keys:
                if by_reg[k] and len(out) < target_n:
                    out.append(by_reg[k].pop())
        return sorted(out, key=lambda x: x["problem_id"])

    eval_ood = _balanced_sample(by_sp["eval_ood_hosts"], 240)
    eval_fresh = _balanced_sample(by_sp["eval_fresh_live"], 120)

    train_all = list(by_sp["train"])
    rng.shuffle(train_all)
    # Partition train strictly into SFT candidates (~980) and GRPO prompts (~500), ZERO overlap!
    n_grpo = min(500, max(300, int(len(train_all) * 0.36)))
    grpo_items = sorted(train_all[:n_grpo], key=lambda x: x["problem_id"])
    sft_cands = sorted(train_all[n_grpo:], key=lambda x: x["problem_id"])[:980]

    print(
        f"Phase B: Generating verified SFT teacher traces on {len(sft_cands)} train items with {TEACHER_MODEL}...",
        flush=True,
    )

    def _solve_sft(it: dict[str, Any]) -> dict[str, Any] | None:
        msgs = build_messages(it)
        reply = call_nebius(msgs, max_tokens=900, temperature=0.0)
        res = verify_prediction(reply, it)
        if not (res.strict_grounded_ok and not res.fabricated_quote):
            return None
        # Canonicalize clean JSON string
        parsed = parse_json_obj(reply)
        if not parsed:
            return None
        clean_json = json.dumps(parsed, ensure_ascii=False)
        res2 = verify_prediction(clean_json, it)
        if not (res2.strict_grounded_ok and not res2.fabricated_quote):
            return None
        return {
            "problem_id": it["problem_id"],
            "source": "groundcheck",
            "host": it["host"],
            "regime": it["regime"],
            "verdict": it["verdict"],
            "teacher_model": TEACHER_MODEL,
            "messages": [
                msgs[0],
                msgs[1],
                {"role": "assistant", "content": clean_json},
            ],
        }

    sft_gc_rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_solve_sft, it) for it in sft_cands]
        done_n = 0
        for fut in concurrent.futures.as_completed(futs):
            row = fut.result()
            if row is not None:
                sft_gc_rows.append(row)
            done_n += 1
            if done_n % 100 == 0 or done_n == len(futs):
                print(f"  Phase B progress: {done_n}/{len(futs)} -> {len(sft_gc_rows)} strict-verified SFT traces", flush=True)

    sft_gc_rows = sorted(sft_gc_rows, key=lambda x: x["problem_id"])[:800]

    # Blend ~20% MIT UltraChat general replay rows (exact 200 rows for 800 GroundCheck = 1,000 total)
    replay_rows: list[dict[str, Any]] = []
    if ULTRACHAT_SRC.is_file():
        for ln in ULTRACHAT_SRC.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            msgs = r.get("messages") or []
            if len(msgs) >= 3 and msgs[0].get("role") == "system":
                replay_rows.append({
                    "problem_id": r.get("problem_id", f"uc_{len(replay_rows)}"),
                    "source": "ultrachat_200k",
                    "license": "MIT",
                    "messages": msgs,
                })
    target_replay = min(len(replay_rows), max(100, round(len(sft_gc_rows) * 0.25)))
    replay_kept = replay_rows[:target_replay]

    sft_final = sft_gc_rows + replay_kept
    rng.shuffle(sft_final)

    # Strict disjointness & hygiene assertions
    train_hosts = {r["host"] for r in sft_gc_rows} | {r["host"] for r in grpo_items}
    ood_hosts = {r["host"] for r in eval_ood}
    fresh_hosts = {r["host"] for r in eval_fresh}
    assert not (train_hosts & ood_hosts), f"Train/OOD host leak: {train_hosts & ood_hosts}"
    assert not (train_hosts & fresh_hosts), f"Train/Fresh host leak: {train_hosts & fresh_hosts}"
    assert not (ood_hosts & fresh_hosts), f"OOD/Fresh host leak: {ood_hosts & fresh_hosts}"
    sft_pids = {r["problem_id"] for r in sft_gc_rows}
    grpo_pids = {r["problem_id"] for r in grpo_items}
    assert not (sft_pids & grpo_pids), "SFT/GRPO problem_id overlap!"

    # Save all 4 datasets
    save_jsonl(OUT_DIR / "sft_groundcheck_arm1.jsonl", sft_final)
    save_jsonl(OUT_DIR / "grpo_prompts_groundcheck.jsonl", grpo_items)
    save_jsonl(OUT_DIR / "eval_ood_hosts.jsonl", eval_ood)
    save_jsonl(OUT_DIR / "eval_fresh_live.jsonl", eval_fresh)

    # Estimate Nebius cost (conservative $0.80/1M in, $2.40/1M out for 550B Ultra)
    est_usd = (_TOKENS["prompt_tokens"] * 0.80 + _TOKENS["completion_tokens"] * 2.40) / 1_000_000.0
    summary = {
        "elapsed_s": round(time.time() - t_start, 1),
        "teacher_model": TEACHER_MODEL,
        "sft_total_rows": len(sft_final),
        "sft_groundcheck_verified": len(sft_gc_rows),
        "sft_ultrachat_replay": len(replay_kept),
        "sft_teacher_yield": round(len(sft_gc_rows) / max(1, len(sft_cands)), 4),
        "grpo_prompts": len(grpo_items),
        "eval_ood_hosts": len(eval_ood),
        "eval_fresh_live": len(eval_fresh),
        "host_counts": {"train": len(train_hosts), "eval_ood_hosts": len(ood_hosts), "eval_fresh_live": len(fresh_hosts)},
        "host_overlaps": 0,
        "sft_by_regime": dict(Counter(r["regime"] for r in sft_gc_rows)),
        "sft_by_verdict": dict(Counter(r["verdict"] for r in sft_gc_rows)),
        "grpo_by_regime": dict(Counter(r["regime"] for r in grpo_items)),
        "eval_ood_by_regime": dict(Counter(r["regime"] for r in eval_ood)),
        "eval_ood_by_verdict": dict(Counter(r["verdict"] for r in eval_ood)),
        "eval_fresh_by_regime": dict(Counter(r["regime"] for r in eval_fresh)),
        "eval_fresh_by_verdict": dict(Counter(r["verdict"] for r in eval_fresh)),
        "nebius_tokens": _TOKENS,
        "nebius_est_usd": round(est_usd, 4),
    }
    (OUT_DIR / "stage1_data_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("STAGE1_DATA_BUILD_COMPLETE:\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
