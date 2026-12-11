"""Check saved visible answers against fresh ground truth and a second verifier.

The second circuit checker propagates every hypothesis in parallel, verifies
all elimination lines and checks the final verdict. The numerical check
estimates the derivative directly at positive and negative sample points.
It can detect conflicts, but agreement at finitely many points cannot
prove that an expression is correct on every interval.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mpmath as mp
import sympy as sp

from rpsdg.calculus import X, _time_limit, extract_boxed, parse_candidate_expr
from rpsdg.circuits import parse_verdict_box
from rpsdg.eval import load_eval_split, score_single_item
from rpsdg.holdout import arithmetic
from rpsdg.prompts import make_inference_messages


def all_outputs(item):
    """Propagate all fault hypotheses simultaneously, one bit per candidate."""
    circuit = item["circuit"]
    gates = circuit["gates"]
    candidates = ["NO_FAULT"] + [f"{g['name']}@{v}" for g in gates for v in [0, 1]]
    mask = (1 << len(candidates)) - 1
    predictions = {}
    for obs in item["observations"]:
        env = {k: int(v) * mask for k, v in zip(circuit["inputs"], obs["inputs"], strict=True)}
        for i, gate in enumerate(gates):
            operands = [env[s] for s in gate["inputs"]]
            match gate["op"], operands:
                case "AND", [x, y]:
                    z = x & y
                case "OR", [x, y]:
                    z = x | y
                case "XOR", [x, y]:
                    z = x ^ y
                case "NOR", [x, y]:
                    z = ~(x | y)
                case "NAND", [x, y]:
                    z = ~(x & y)
                case "NOT", [x]:
                    z = ~x
                case _:
                    raise ValueError(gate)
            env[gate["name"]] = (z & ~(1 << (2 * i + 1))) | (1 << (2 * i + 2))
        predictions[obs["obs_id"]] = {
            h: "".join(str((env[key] >> i) & 1) for key in circuit["outputs"]) for i, h in enumerate(candidates)
        }
    if len(predictions) != len(item["observations"]):
        raise ValueError("Repeated observation id")
    return predictions


def compatible(expected, measured):
    return all(v == "?" or u == v for u, v in zip(expected, measured, strict=True))


STEP = re.compile(
    r"ELIMINATE\s+([A-Za-z0-9_@]+)\s+VIA\s+obs\s*#?\s*(\d{1,8})\s*:\s*"
    r"predicts\s+([01]+)\s*(?:!=|≠)\s*observed\s+([01?]+)[.;]?",
    re.I,
)
HEADING = re.compile(
    r"Observation\s+(\d{1,8})\s+\(inputs=([01]+),\s*observed=([01?]+)\)"
    r"\s+eliminates\s+(\d{1,8})\s+rival\(s\):",
    re.I,
)
NO_MARKUP = re.compile(r"^(?:(?:[-*]|\d+[.)])\s+)?(?:\x60{1,3}|\*{1,2})?")


def proof(item: dict, answer: str) -> dict:
    table = all_outputs(item)
    obs = {o["obs_id"]: o for o in item["observations"]}
    suspects = set(next(iter(table.values())))
    truth = {h for h in suspects if all(compatible(table[i][h], o["outputs"]) for i, o in obs.items())}
    if truth != set(item["survivors"]):
        raise ValueError("Simulator and reference disagree")
    verdict = parse_verdict_box(extract_boxed(answer), suspects)
    cited = Counter()
    bad = Counter()
    groups = []
    valid = set()
    line_count = 0
    for line in answer.splitlines():
        line = NO_MARKUP.sub("", line.strip()).rstrip("\x60*").rstrip()
        head = HEADING.fullmatch(line)
        if head:
            oid, x, y, n = head.groups()
            groups.append((int(oid), x, y, int(n), []))
            continue
        if not re.match(r"(?i)^ELIMINATE\b", line):
            continue
        line_count += 1
        step = STEP.fullmatch(line)
        if step is None:
            bad["syntax"] += 1
            continue
        name, oi, pred, quote = step.groups()
        oid = int(oi)
        if groups:
            groups[-1][-1].append((name, oid))
        cited[name] += 1
        if name not in suspects or oid not in obs:
            bad["reference"] += 1
        elif quote != obs[oid]["outputs"]:
            bad["quote"] += 1
        elif pred != table[oid][name]:
            bad["prediction"] += 1
        elif compatible(pred, quote):
            bad["consistent"] += 1
        else:
            valid.add(name)
    group_errors = Counter()
    for oid, x, y, n, steps in groups:
        if oid not in obs or obs[oid]["inputs"] != x or obs[oid]["outputs"] != y:
            group_errors["observation"] += 1
        if len(steps) != n:
            group_errors["count"] += 1
        if any(idx != oid for _, idx in steps):
            group_errors["id"] += 1
        if len({name for name, _ in steps}) != len(steps):
            group_errors["duplicate"] += 1
    remaining = suspects - valid
    complete = remaining == truth
    right = verdict == sorted(truth)
    sound = complete and right and not bad
    claims_answer = bool(verdict is not None and sorted(remaining) == verdict)
    n_dupes = sum(cited.values()) - len(cited)
    return {
        "gates": len(item["circuit"]["gates"]),
        "observations": len(obs),
        "faults": len(suspects),
        "survivors": len(truth),
        "step_lines": line_count,
        "distinct_valid": len(valid),
        "redundant": n_dupes,
        "malformed": bad["syntax"],
        "invalid": dict(bad),
        "visible_verdict_ok": right,
        "complete": complete,
        "self_consistent": claims_answer and not bad,
        "independent": sound,
        "headings": len(groups),
        "heading_errors": dict(group_errors),
        "unique_steps": sound and not n_dupes,
        "fully_consistent": sound and not n_dupes and not group_errors,
        "min_remaining": len(remaining) - len(truth),
    }


def verify(f, primitive):
    # f and primitive are validated arithmetic ASTs. Do not evaluate raw text.
    phi = sp.lambdify(X, primitive, modules="mpmath", cse=True)
    target = sp.lambdify(X, f, modules="mpmath", cse=True)
    counts = Counter()
    rng = random.Random(int(hashlib.sha256(str(f).encode()).hexdigest(), 16))
    max_error = mp.mpf(0)
    with mp.workdps(84):
        tol = mp.mpf("1e-12")
        h = mp.mpf("1e-21")
        radii = [mp.mpf(x) for x in ("0.2", "0.8", "1.7", "3.1", "5.3", "9.4")]
        for _ in range(3):
            for r in radii:
                for sign in (-1, 1):
                    x = sign * r * mp.mpf(rng.randrange(55001, 139999)) / 100000
                    try:
                        y = target(x)
                        if not mp.isfinite(y) or abs(y) > mp.mpf("1e60"):
                            counts["singular"] += 1
                            continue
                        if abs(mp.im(y)) > tol:
                            counts["complex_target"] += 1
                            continue
                        # The derivative of log(x) on the negative axis can
                        # be real even if the primitive has a constant phase.
                        d = (phi(x + h) - phi(x - h)) / (2 * h)
                        d2 = (phi(x + h / 2) - phi(x - h / 2)) / h
                        if not (mp.isfinite(d) and mp.isfinite(d2)):
                            counts["nonfinite"] += 1
                            continue
                        scale = max(1, abs(y))
                        if abs(d - d2) > mp.mpf("1e-22") * max(scale, abs(d), abs(d2)):
                            counts["unstable"] += 1
                            continue
                        err = abs(d2 - y) / scale
                        counts["tested"] += 1
                        max_error = max(max_error, err)
                        if abs(y) > mp.mpf("1e-9"):
                            counts["informative"] += 1
                        if err > tol:
                            counts["mismatch"] += 1
                    except (
                        ValueError,
                        ArithmeticError,
                        TypeError,
                        OverflowError,
                        RecursionError,
                    ):
                        counts["undefined"] += 1
    status = (
        "conflict"
        if counts["mismatch"]
        else "corroborated"
        if counts["tested"] >= 6 and counts["informative"] >= 3
        else "insufficient"
    )
    return {
        "result": status,
        "observations": dict(counts),
        "max_error": mp.nstr(max_error, 8),
    }


def digest(value) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def reference(panel: str):
    """Return only pinned reference problems and independently rebuilt prompts."""
    if panel == "heldout":
        seeds = (42, 137, 2026)
        splits = [("heldout", None)]
        cap = 1600
    elif panel in ("long", "confirmation"):
        seeds = (314159, 271828, 161803) if panel == "long" else (420623, 481667, 117619)
        splits = [("circuits_test", 150), ("circuits_extrap", 90)]
        cap = 4096
    else:
        raise ValueError("Unknown panel")
    for seed in seeds:
        for task, n in splits:
            for item in load_eval_split(task, seed=seed, max_samples=n):
                payload = {
                    "messages": make_inference_messages(item),
                    "max_tokens": cap,
                    "temperature": 0,
                    "seed": seed,
                    "chat_template_kwargs": {"reasoning_effort": "medium"},
                }
                yield (
                    {
                        "seed": seed,
                        "problem": item["problem_id"],
                        "split": task
                        if task != "heldout"
                        else ("ood_integrals" if item["domain"] == "calculus" else "circuits_test"),
                        "topology": item.get("topology_hash"),
                        "triplet": item.get("triplet_id"),
                        "kind": item.get("variant", item.get("category")),
                        "prompt_hash": digest(payload),
                    },
                    item,
                )


def read_file(path: Path) -> dict:
    result = {}
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for r in map(json.loads, f):
            key = r["seed"], r["problem_id"]
            if key in result:
                raise ValueError("Duplicate prediction")
            result[key] = r
    return result


def checked(item: dict, row: dict) -> dict:
    answer = row["content"]
    score = score_single_item(item, content=answer)
    if row.get("visible_only") is True and (score["ok"], score["strict_ok"]) != (row["verified_ok"], row["strict_ok"]):
        raise ValueError("Visible live score differs from replay")
    outcome = {"n_tokens": row["gen_tokens"], "public_strict": score["strict_ok"], "public_ok": score["ok"]}
    if item["domain"] == "circuits":
        audit = proof(item, answer)
        if audit["visible_verdict_ok"] != score["ok"]:
            raise ValueError("Verdict disagreement")
        outcome.update(independent=audit["independent"], fully_consistent=audit["fully_consistent"])
    else:
        status = "unparsed"
        try:
            with _time_limit(12.0):
                box = extract_boxed(answer)
                candidate = parse_candidate_expr(box) if box else None
                if candidate is not None:
                    status = verify(arithmetic(item["integrand_str"]), candidate)["result"]
        except (ArithmeticError, ValueError, TypeError, RuntimeError, RecursionError, TimeoutError):
            status = "failed"
        outcome["numerical"] = status
    return outcome


def assess(job):
    ref, item, responses = job
    scores = {}
    for key, row in responses.items():
        if row.get("prompt_hash", ref["prompt_hash"]) != ref["prompt_hash"]:
            raise ValueError("Saved prompt does not match its reference")
        scores[key] = checked(item, row)
    return dict(ref, **scores)


def jobs(panel: str, inputs: dict):
    for ref, item in reference(panel):
        key = ref["seed"], ref["problem"]
        group = {k: records.pop(key) for k, records in inputs.items()}
        yield ref, item, group
    if any(inputs.values()):
        raise ValueError("Extra responses")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=["heldout", "long", "confirmation"], default="heldout")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    inputs = {"base": read_file(args.base), "trained": read_file(args.trained)}
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(assess, jobs(args.panel, inputs), chunksize=3))
    args.out.write_text(json.dumps(rows, sort_keys=True, separators=(",", ":")) + "\n")
    sys.stdout.write(f"{args.panel} {len(rows)} {digest(rows)}\n")


if __name__ == "__main__":
    main()
