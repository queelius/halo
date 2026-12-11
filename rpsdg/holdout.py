"""Look for repeated inputs in the released training data.

Run `python -m rpsdg.holdout --data PATH/TO/data` against the pinned Hub
snapshot. Extract the integrand directly from each user message.
Never read a training answer into the comparison. The same
questions may occur several times during preference training.

Numerical agreement proposes a candidate. An exact symbolic ratio confirms
a constant multiple. This is a diagnostic for these two generated domains,
not a proof of independence from all of pretraining.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import mpmath as mp
import numpy as np
import sympy as sp

from rpsdg.calculus import X, _math_expression, load_ood_integrals, parse_candidate_expr
from rpsdg.circuits import Circuit, Gate, compute_topology_hash, generate_circuit_split
from rpsdg.prompts import make_calculus_user_prompt, make_circuit_user_prompt

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / "artifacts" / "holdout.json"


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def parse_circuit(user: str) -> Circuit:
    """Reconstruct gates from public text before comparing topology signatures."""
    section = user.split("\n\n")[1].splitlines()
    inputs = tuple(section[0].split(": ", 1)[1].split(", "))
    outputs = tuple(section[1].split(": ", 1)[1].split(", "))
    known = set(inputs)
    gates = []
    for line in section[3:]:
        match = re.fullmatch(r"  (\w+) = ([A-Z]+)\(([^()]+)\)", line)
        if match is None:
            raise ValueError("Unknown gate representation")
        name, operation, args = match.groups()
        refs = tuple(args.split(", "))
        if not set(refs) <= known or name in known:
            raise ValueError("Non-topological graph")
        known.add(name)
        gates.append(Gate(name=name, op=operation, inputs=refs))
    if not gates or not set(outputs) <= known:
        raise ValueError("No complete circuit found")
    graph = tuple(gates)
    value = compute_topology_hash(inputs, graph, outputs)
    circuit = Circuit(inputs, graph, outputs, value)
    if circuit.render_text() != user.split("\n\n")[1]:
        raise ValueError("Circuit parse did not round trip")
    return circuit


def circuit_key(user: str) -> str:
    return parse_circuit(user).topology_hash


def arithmetic(source: str) -> sp.Expr:
    expr = _math_expression(source)
    if expr.free_symbols != {X}:
        raise ValueError("Expected an expression in x")
    return expr


def probe(expr: sp.Expr) -> np.ndarray:
    """Sample separate analytic branches with nonzero imaginary offsets.

    Normalizing in arbitrary precision removes large scalar factors before
    comparison. Tiny or huge individual values cannot defeat a ratio test.
    """
    f = sp.lambdify(X, expr, modules="mpmath", cse=True)
    with mp.workdps(48):
        values = []
        for n in range(1, 17):
            z = mp.mpc(mp.mpf(37 * n) / 113, mp.mpf(2 * n + 1) / 157)
            value = f(z)
            if not mp.isfinite(value) or not value:
                raise ValueError("Invalid sample at a fixed probe point")
            values.append(value)
        # Log-magnitudes and relative phases retain very small ratios.
        base = values[0]
        return np.array([[float(mp.log(abs(v / base))), float(mp.arg(v / base))] for v in values])


def near_matches(fingerprints: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Index the candidates, allowing for the cut in the phase at ±pi."""
    delta = fingerprints - target
    mag = np.max(np.abs(delta[:, :, 0]), axis=1)
    phase = np.max(np.abs(np.sin(delta[:, :, 1] * 0.5)), axis=1)
    return np.flatnonzero((mag < 1e-8) & (phase < 1e-8))


def proportional_pairs(train: list[str], test: list[str]) -> list[dict[str, Any]]:
    """Screen the entire cross product and independently simplify proposed pairs."""
    train_expr = [arithmetic(s) for s in train]
    test_expr = [arithmetic(s) for s in test]
    fingerprints = np.stack([probe(e) for e in train_expr])
    found = []
    for j, expr in enumerate(test_expr):
        for i in near_matches(fingerprints, probe(expr)):
            a = train_expr[i].rewrite(sp.log)
            b = expr.rewrite(sp.log)
            ratio = sp.simplify(a / b)
            if ratio.free_symbols or ratio.is_finite is not True or ratio.is_zero is not False:
                raise ValueError(f"Unresolved numerical candidate {int(i)}, {j}")
            found.append({"train": train[i], "test": test[j], "ratio": str(ratio), "index": j})
    return found


def training_questions(data: Path):
    contexts = {"sft": "sft_arm2_v3.jsonl", "grpo": "grpo_arm3c_lex3072.jsonl"}
    texts: set[str] = set()
    circuits: set[str] = set()
    formulas: set[str] = set()
    counts = Counter()
    hashes = {}
    for name, filename in contexts.items():
        path = data / filename
        raw = path.read_bytes()
        hashes[filename] = hashlib.sha256(raw).hexdigest()
        for row in map(json.loads, raw.splitlines()):
            msgs = row["messages"] if name == "sft" else row["prompt"]
            texts.update(m["content"] for m in msgs if m["role"] == "user")
            if row.get("domain") == "replay":
                counts["replay"] += 1
                continue
            if [m["role"] for m in msgs[:2]] != ["system", "user"]:
                raise ValueError("Expected a complete prompt")
            user = msgs[1]["content"]
            if user.startswith("Diagnose the"):
                circuits.add(circuit_key(user))
                counts[name + "_circuits"] += 1
            elif user.startswith("Evaluate the indefinite integral:"):
                formulas.add(user)
                counts[name + "_calculus"] += 1
            else:
                raise ValueError("Unknown training prompt")
    return texts, circuits, formulas, dict(counts), hashes


def training_expressions(formulas: set[str]) -> list[str]:
    """Parse only the public, synthetic user tasks. Preserve source order by prompt."""
    prefix, suffix = make_calculus_user_prompt("_INTEGRAND_").split("_INTEGRAND_")
    expressions = []
    for user in sorted(formulas):
        if not user.startswith(prefix) or not user.endswith(suffix):
            raise ValueError("Unknown training integral format")
        expr = parse_candidate_expr(user[len(prefix) : -len(suffix)])
        if expr is None or expr.free_symbols != {X}:
            raise ValueError("Cannot reconstruct a training integrand")
        expressions.append(str(expr))
    if len(set(expressions)) != len(formulas):
        raise ValueError("Several formulas reduce to the same polynomial or function")
    return expressions


def audit(data: Path) -> dict:
    texts, circuits, formulas, counts, hashes = training_questions(data)
    expressions = training_expressions(formulas)
    ood = load_ood_integrals()
    pairs = proportional_pairs(expressions, [r["integrand_str"] for r in ood])
    for p in pairs:
        p["problem_id"] = ood[p.pop("index")]["problem_id"]
    evaluation = set()
    topologies = set()
    for seed in (42, 137, 2026):
        for item in generate_circuit_split("test", count=150, seed=seed):
            prompt = make_circuit_user_prompt(item)
            if circuit_key(prompt) != item["topology_hash"]:
                raise ValueError("Circuit and its training representation disagree")
            topologies.add(item["topology_hash"])
            evaluation.add(prompt)
    evaluation.update(make_calculus_user_prompt(x["integrand_latex"]) for x in ood)
    return {
        "sources": hashes,
        "training_rows": counts,
        "distinct_training_integrands": len(formulas),
        "distinct_training_topologies": len(circuits),
        "evaluation_prompts": len(evaluation),
        "evaluation_topologies": len(topologies),
        "literal_overlap": len(texts & evaluation),
        "topology_overlap": len(circuits & topologies),
        "formula_pairs": len(formulas) * len(ood),
        "proportional": pairs,
    }


def heldout_integrals(items: Iterable[dict]) -> list[dict]:
    """Remove every audited proportional match, failing on dataset drift."""
    report = json.loads(AUDIT.read_text())
    excluded = {r["problem_id"]: r["test"] for r in report["proportional"]}
    out = []
    for item in items:
        if item["problem_id"] not in excluded:
            out.append(item)
        elif excluded.pop(item["problem_id"]) != item["integrand_str"]:
            raise ValueError("Changed integration task")
    if excluded:
        raise ValueError("Missing audited integration task")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.data)
    raw = json.dumps(result, sort_keys=True, indent=2) + "\n"
    if args.output:
        args.output.write_text(raw)
    elif json.loads(AUDIT.read_text()) != result:
        raise ValueError("Training snapshot or holdout report changed")
    sys.stdout.write(raw)


if __name__ == "__main__":
    main()
