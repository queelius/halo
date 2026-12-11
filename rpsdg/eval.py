"""Tokenless AWS-compliant evaluator for Self-RPSDG (Calculus + Abductive Circuit Diagnosis).

Usage examples:
  # 1. Offline deterministic scoring of saved predictions JSONL (0 GPU, 0 API tokens):
  python -m rpsdg.eval --split ood_integrals --score-predictions preds.jsonl --output summary.json

  # 2. Evaluate against a local OpenAI-compatible vLLM server (e.g. Muse-Glimmer-30B):
  python -m rpsdg.eval --split ood_integrals --api-base http://127.0.0.1:8000/v1 \
      --model meta-models/Muse-Glimmer-30B --seeds 42,137,2026 --output eval_summary.json

  # 3. Evaluate on generated items with a training-overlap screen:
  python -m rpsdg.eval --split fresh --seed 999 --api-base http://127.0.0.1:8000/v1 \
      --model meta-models/Muse-Glimmer-30B --max-samples 100
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

# Support running either as `python rpsdg/eval.py` or `python -m rpsdg.eval`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rpsdg.calculus import (
    detect_hindsight_leak,
    extract_boxed,
    load_ood_integrals,
    verify_calculus_response,
)
from rpsdg.circuits import (
    generate_circuit_split,
    score_circuit_prediction,
)
from rpsdg.prompts import DEFAULT_REASONING_EFFORT, infer_domain, make_inference_messages


def load_eval_split(
    split: str,
    *,
    seed: int = 42,
    max_samples: int | None = None,
) -> list[dict[str, Any]]:
    """Load or deterministically generate evaluation items for a named split."""
    items: list[dict[str, Any]]
    if split == "ood_integrals":
        items = load_ood_integrals()
    elif split == "circuits_test":
        n_circ = ((max_samples + 2) // 3) * 3 if (max_samples is not None and max_samples > 0) else 150
        items = generate_circuit_split("test", count=n_circ, seed=seed)
    elif split == "circuits_extrap":
        n_ext = max_samples if (max_samples is not None and max_samples > 0) else 90
        items = generate_circuit_split("extrap", count=n_ext, seed=seed)
    elif split == "fresh":
        from rpsdg.fresh import generate_fresh

        items = generate_fresh(seed, max_samples if max_samples and max_samples > 0 else 120)
    elif split == "heldout":
        from rpsdg.holdout import heldout_integrals

        items = heldout_integrals(load_ood_integrals()) + generate_circuit_split("test", count=150, seed=seed)
    elif split == "all":
        items = load_ood_integrals() + generate_circuit_split("test", count=150, seed=seed)
    else:
        raise ValueError(f"Unsupported split '{split}'; expected ood_integrals, circuits_test, circuits_extrap, fresh, heldout, all")

    if max_samples is not None and max_samples > 0 and split != "fresh":
        items = items[:max_samples]
    return items


def panel_references(split: str, seeds: list[int], max_samples: int | None) -> dict[int, list[dict]]:
    if split == "fresh":
        from rpsdg.fresh import fresh_panels

        return fresh_panels(seeds, max_samples if max_samples and max_samples > 0 else 120)
    return {s: load_eval_split(split, seed=s, max_samples=max_samples) for s in seeds}


def score_single_item(
    item: dict[str, Any],
    *,
    content: str,
    reasoning_content: str = "",
    gen_tokens: int | None = None,
) -> dict[str, Any]:
    """Deterministically verify one prediction (zero API tokens)."""
    dom = infer_domain(item)
    combined = f"{reasoning_content}\n{content}".strip() if reasoning_content else content
    has_box = extract_boxed(content) is not None or (bool(reasoning_content) and extract_boxed(reasoning_content) is not None)
    leak = detect_hindsight_leak(combined)

    if dom == "calculus":
        ver = verify_calculus_response(item["integrand_str"], content, reasoning_text=reasoning_content)
        return {
            "problem_id": item["problem_id"],
            "domain": "calculus",
            "tier": item.get("tier"),
            "difficulty": item.get("difficulty"),
            "category": item.get("category") or item.get("family"),
            "ok": ver.ok,
            "strict_ok": ver.ok,
            "parse_ok": has_box and ver.method != "parse_error",
            "method": ver.method,
            "reason": ver.reason,
            "hindsight_leak": leak,
            "gen_tokens": gen_tokens,
        }

    if dom == "circuits":
        cver = score_circuit_prediction(item, content, reasoning_content=reasoning_content)
        return {
            "problem_id": item["problem_id"],
            "domain": "circuits",
            "triplet_id": item.get("triplet_id"),
            "variant": item.get("variant"),
            "ok": cver.verdict_ok,
            "strict_ok": cver.strict_certificate_ok,
            "all_steps_valid": cver.all_steps_valid,
            "elimination_coverage": cver.elimination_coverage,
            "parse_ok": cver.parsed_verdict is not None,
            "method": "exact_sim",
            "reason": cver.reason,
            "hindsight_leak": leak,
            "gen_tokens": gen_tokens,
        }

    raise ValueError(f"Unsupported domain: {dom}")


def aggregate_scores(scored_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate scored prediction rows into a clean competition-ready JSON summary."""
    n = len(scored_rows)
    if n == 0:
        return {"total": 0, "accuracy": 0.0, "parse_rate": 0.0, "by_domain": {}}

    n_ok = sum(1 for r in scored_rows if r["ok"])
    n_strict = sum(1 for r in scored_rows if r["strict_ok"])
    n_parse = sum(1 for r in scored_rows if r["parse_ok"])
    n_leaks = sum(1 for r in scored_rows if r.get("hindsight_leak") is not None)
    toks = [int(r["gen_tokens"]) for r in scored_rows if r.get("gen_tokens") is not None]

    by_domain: dict[str, Any] = {}
    grouped_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in scored_rows:
        grouped_dom[r["domain"]].append(r)

    for dom, drows in sorted(grouped_dom.items()):
        dn = len(drows)
        dok = sum(1 for r in drows if r["ok"])
        dstrict = sum(1 for r in drows if r["strict_ok"])
        dparse = sum(1 for r in drows if r["parse_ok"])
        dtoks = [int(r["gen_tokens"]) for r in drows if r.get("gen_tokens") is not None]
        entry: dict[str, Any] = {
            "total": dn,
            "correct": dok,
            "accuracy": round(dok / dn, 4),
            "strict_accuracy": round(dstrict / dn, 4),
            "parse_rate": round(dparse / dn, 4),
            "avg_tokens": round(sum(dtoks) / len(dtoks), 1) if dtoks else None,
        }

        if dom == "calculus":
            by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in drows:
                bkey = str(r.get("difficulty") or (f"tier_{r['tier']}" if r.get("tier") is not None else "unknown"))
                by_bucket[bkey].append(r)
            entry["by_tier_or_difficulty"] = {
                k: {
                    "total": len(v),
                    "correct": sum(1 for x in v if x["ok"]),
                    "accuracy": round(sum(1 for x in v if x["ok"]) / len(v), 4),
                }
                for k, v in sorted(by_bucket.items())
            }
        elif dom == "circuits":
            entry["all_steps_valid_rate"] = round(sum(1 for r in drows if r.get("all_steps_valid")) / dn, 4)
            entry["avg_elimination_coverage"] = round(
                sum(float(r.get("elimination_coverage", 0.0)) for r in drows) / dn, 4
            )
            triplets: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
            for r in drows:
                tid = r.get("triplet_id")
                var = r.get("variant")
                if tid and var in ("cf_a", "cf_b", "ambig"):
                    triplets[tid][var] = r
            full_trips = [t for t in triplets.values() if len(t) == 3]
            if full_trips:
                cf_pair = sum(1 for t in full_trips if t["cf_a"]["ok"] and t["cf_b"]["ok"])
                ambig_ok = sum(1 for t in full_trips if t["ambig"]["ok"])
                trip_exact = sum(1 for t in full_trips if t["cf_a"]["ok"] and t["cf_b"]["ok"] and t["ambig"]["ok"])
                trip_strict = sum(
                    1
                    for t in full_trips
                    if t["cf_a"]["strict_ok"] and t["cf_b"]["strict_ok"] and t["ambig"]["strict_ok"]
                )
                entry["triplets"] = {
                    "n_triplets": len(full_trips),
                    "cf_pair_acc": round(cf_pair / len(full_trips), 4),
                    "ambig_acc": round(ambig_ok / len(full_trips), 4),
                    "triplet_exact_acc": round(trip_exact / len(full_trips), 4),
                    "triplet_strict_cert_acc": round(trip_strict / len(full_trips), 4),
                }

        by_domain[dom] = entry

    return {
        "total": n,
        "correct": n_ok,
        "accuracy": round(n_ok / n, 4),
        "strict_accuracy": round(n_strict / n, 4),
        "parse_rate": round(n_parse / n, 4),
        "hindsight_leaks": n_leaks,
        "avg_tokens": round(sum(toks) / len(toks), 1) if toks else None,
        "by_domain": by_domain,
    }


def score_predictions_file(
    pred_path: Path | str,
    *,
    split: str = "ood_integrals",
    seed: int = 42,
    max_samples: int | None = None,
    visible_only: bool = False,
) -> dict[str, Any]:
    """Replay each seed against its own references, optionally using only visible answers.

    The default retains the original combined-channel score. A saved row
    contributes a response, never its own reference answer. A partial replay
    explicitly reports the number of omitted items for each represented seed.
    """
    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with Path(pred_path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("Expected one JSON object per prediction")
            row_seed = row.get("seed", seed)
            if type(row_seed) is not int:
                raise ValueError("Expected an integer prediction seed")
            by_seed[row_seed].append(row)
    if not by_seed:
        raise ValueError("No saved predictions")
    scored: list[dict[str, Any]] = []
    per_seed = []
    seeds = list(by_seed)
    if split == "fresh":
        # The set of seeds and requested size determine which duplicates get
        # replaced. Preserve them even when replaying a subset in another order.
        recorded = next(iter(by_seed.values()))[0].get("fresh_panel")
        if any(r.get("fresh_panel") != recorded for group in by_seed.values() for r in group):
            raise ValueError("Mixed fresh panels")
        if recorded is not None:
            seeds = recorded["seeds"]
            if not isinstance(seeds, list) or not all(type(v) is int for v in seeds) or not by_seed.keys() <= set(seeds):
                raise ValueError("Invalid fresh seeds")
            if max_samples and max_samples > 0 and max_samples != recorded["size"]:
                raise ValueError("Fresh sample count differs from saved panel")
            max_samples = recorded["size"]
    panels = panel_references(split, seeds, max_samples)
    for row_seed, rows in by_seed.items():
        items = panels[row_seed]
        refs = {item["problem_id"]: item for item in items}
        if len(refs) != len(items):
            raise ValueError(f"Duplicate reference id for seed {row_seed}")
        start = len(scored)
        seen: set[str] = set()
        for rec in rows:
            pid = rec.get("problem_id")
            if not isinstance(pid, str) or pid not in refs:
                raise ValueError(f"Unknown prediction id {pid!r} for split {split} and seed {row_seed}")
            if pid in seen:
                raise ValueError(f"Duplicate prediction for {pid!r} and seed {row_seed}")
            seen.add(pid)
            content = rec.get("content")
            if content is None:
                content = rec.get("response") or rec.get("prediction") or rec.get("text") or ""
            reasoning = "" if visible_only else rec.get("reasoning_content") or rec.get("reasoning") or ""
            scored.append(
                score_single_item(
                    refs[pid], content=str(content), reasoning_content=str(reasoning), gen_tokens=rec.get("gen_tokens")
                )
            )
        per_seed.append({"seed": row_seed, "missing": len(refs) - len(seen), **aggregate_scores(scored[start:])})

    summary = aggregate_scores(scored)
    summary["mode"] = "score_predictions"
    summary["predictions_file"] = str(pred_path)
    summary["visible_only"] = visible_only
    summary["per_seed"] = per_seed
    summary["missing"] = sum(s["missing"] for s in per_seed)
    return summary


def _query_openai_compatible(
    *,
    api_base: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    seed: int,
    reasoning_effort: str,
    timeout_s: float = 180.0,
) -> tuple[str, str, int | None]:
    """Call a local OpenAI-compatible vLLM server using stdlib urllib (zero extra deps)."""
    url = api_base.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    choice = body["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    usage = body.get("usage") or {}
    gen_tokens = usage.get("completion_tokens")
    return str(content), str(reasoning), (int(gen_tokens) if gen_tokens is not None else None)


def _generate_via_api(
    items: list[dict[str, Any]],
    *,
    api_base: str,
    model: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    reasoning_effort: str,
    concurrency: int = 8,
) -> list[dict[str, Any]]:
    def _one(item: dict[str, Any]) -> dict[str, Any]:
        msgs = make_inference_messages(item)
        content, reasoning, gen_tokens = _query_openai_compatible(
            api_base=api_base,
            model=model,
            messages=msgs,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            reasoning_effort=reasoning_effort,
        )
        return {
            "problem_id": item["problem_id"],
            "domain": infer_domain(item),
            "content": content,
            "reasoning_content": reasoning,
            "gen_tokens": gen_tokens,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        return list(pool.map(_one, items))


def _generate_via_hf(
    items: list[dict[str, Any]],
    *,
    model_name: str,
    adapter_path: str | None,
    max_tokens: int,
    temperature: float,
    seed: int,
    reasoning_effort: str,
    chat_template_path: str | None = None,
) -> list[dict[str, Any]]:
    """Local HF Transformers (+ optional PEFT adapter) fallback when --api-base is not given."""
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tmpl_path = Path(chat_template_path) if chat_template_path else (
        Path(__file__).resolve().parents[1] / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja"
    )
    if tmpl_path.is_file():
        tokenizer.chat_template = tmpl_path.read_text(encoding="utf-8")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        model = AutoModelForImageTextToText.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    device = next(model.parameters()).device

    preds: list[dict[str, Any]] = []
    for item in items:
        msgs = make_inference_messages(item)
        prompt = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
        enc = tokenizer(prompt, return_tensors="pt").to(device)
        in_len = enc["input_ids"].shape[1]
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
        else:
            gen_kwargs["do_sample"] = False
        with torch.no_grad():
            out_ids = model.generate(**enc, **gen_kwargs)[0][in_len:]
        raw = tokenizer.decode(out_ids, skip_special_tokens=False)
        # Split Muse-Glimmer `to=self ... <|eom|><|start|>assistant to=user<|message|>...` if present
        reasoning = ""
        content = raw
        if "<|eom|>" in raw and "to=user<|message|>" in raw:
            pre, post = raw.split("to=user<|message|>", 1)
            reasoning = pre.replace("to=self<|message|>", "").replace("<|eom|>", "").replace("<|start|>assistant", "").strip()
            content = post.replace("<|eot|>", "").strip()
        else:
            content = tokenizer.decode(out_ids, skip_special_tokens=True)
        preds.append(
            {
                "problem_id": item["problem_id"],
                "domain": infer_domain(item),
                "content": content,
                "reasoning_content": reasoning,
                "gen_tokens": int(out_ids.shape[0]),
            }
        )
    return preds


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tokenless deterministic evaluator for Self-RPSDG.")
    parser.add_argument(
        "--split",
        type=str,
        default="ood_integrals",
        choices=["ood_integrals", "circuits_test", "circuits_extrap", "fresh", "heldout", "all"],
    )
    parser.add_argument("--seed", type=int, default=42, help="Single eval seed (overridden if --seeds is set).")
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds for multi-seed eval (e.g. 42,137,2026).")
    parser.add_argument(
        "--visible-only", action="store_true", help="Score the visible answer only. Applies to live evaluation and replay."
    )
    parser.add_argument("--score-predictions", type=Path, default=None, help="Score a saved predictions JSONL offline (0 GPU).")
    parser.add_argument("--model", type=str, default=None, help="HF model ID or vLLM served model name.")
    parser.add_argument("--adapter", type=str, default=None, help="Optional PEFT LoRA adapter path (HF local mode).")
    parser.add_argument("--api-base", type=str, default=None, help="Local OpenAI-compatible vLLM base URL (e.g. http://127.0.0.1:8000/v1).")
    parser.add_argument("--chat-template", type=str, default=None, help="Optional path to Jinja chat template (HF local mode).")
    parser.add_argument("--reasoning-effort", type=str, default=DEFAULT_REASONING_EFFORT, choices=["low", "medium", "high"])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=1600)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--save-predictions", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    t0 = time.time()

    if args.score_predictions is not None:
        summary = score_predictions_file(
            args.score_predictions,
            split=args.split,
            seed=args.seed,
            max_samples=args.max_samples,
            visible_only=args.visible_only,
        )
        summary["elapsed_sec"] = round(time.time() - t0, 2)
    else:
        if not args.model:
            parser.error("Either --score-predictions or --model must be provided.")
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] if args.seeds else [args.seed]
        per_seed: list[dict[str, Any]] = []
        all_preds_to_save: list[dict[str, Any]] = []

        panels = panel_references(args.split, seeds, args.max_samples)
        for s in seeds:
            items = panels[s]
            if args.api_base:
                preds = _generate_via_api(
                    items,
                    api_base=args.api_base,
                    model=args.model,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    seed=s,
                    reasoning_effort=args.reasoning_effort,
                    concurrency=args.concurrency,
                )
            else:
                preds = _generate_via_hf(
                    items,
                    model_name=args.model,
                    adapter_path=args.adapter,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    seed=s,
                    reasoning_effort=args.reasoning_effort,
                    chat_template_path=args.chat_template,
                )
            scored = [
                score_single_item(
                    item,
                    content=pred["content"],
                    reasoning_content="" if args.visible_only else pred.get("reasoning_content", ""),
                    gen_tokens=pred.get("gen_tokens"),
                )
                for item, pred in zip(items, preds, strict=True)
            ]
            seed_summary = aggregate_scores(scored)
            seed_summary["seed"] = s
            per_seed.append(seed_summary)
            if args.save_predictions:
                for item, pred, sc in zip(items, preds, scored, strict=True):
                    record = {**pred, "seed": s, "verified_ok": sc["ok"], "strict_ok": sc["strict_ok"],
                              "visible_only": args.visible_only}
                    if args.split == "fresh":
                        record["fresh_panel"] = {"seeds": sorted(seeds), "size": len(items)}
                    all_preds_to_save.append(record)

        if args.save_predictions:
            args.save_predictions.parent.mkdir(parents=True, exist_ok=True)
            args.save_predictions.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in all_preds_to_save) + "\n",
                encoding="utf-8",
            )

        if len(per_seed) == 1:
            summary = per_seed[0]
        else:
            accs = [r["accuracy"] for r in per_seed]
            stricts = [r["strict_accuracy"] for r in per_seed]
            summary = {
                "split": args.split,
                "model": args.model,
                "adapter": args.adapter,
                "seeds": seeds,
                "mean_accuracy": round(statistics.mean(accs), 4),
                "std_accuracy": round(statistics.stdev(accs), 4) if len(accs) > 1 else 0.0,
                "mean_strict_accuracy": round(statistics.mean(stricts), 4),
                "std_strict_accuracy": round(statistics.stdev(stricts), 4) if len(stricts) > 1 else 0.0,
                "per_seed": per_seed,
            }
        summary["visible_only"] = args.visible_only
        summary.setdefault("split", args.split)
        summary.setdefault("model", args.model)
        summary["elapsed_sec"] = round(time.time() - t0, 2)

    out_str = json.dumps(summary, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(out_str + "\n", encoding="utf-8")
    print(out_str)


if __name__ == "__main__":
    main()
