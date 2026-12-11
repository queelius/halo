"""Report related examples that remain after the exact input overlap check.

The broadest circuit signature loses every operation and input identity.
It can label unrelated functions as similar, which makes it a sensitivity
check rather than a reason to drop every such item from the main panel.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import sympy as sp

from rpsdg.calculus import load_ood_integrals
from rpsdg.circuits import Circuit, generate_circuit_split
from rpsdg.holdout import (
    AUDIT,
    arithmetic,
    digest,
    heldout_integrals,
    near_matches,
    parse_circuit,
    probe,
    training_questions,
)

PATH = AUDIT.with_name("structure.json")


def signatures(circuit: Circuit) -> dict[str, str]:
    result = {"topology": circuit.topology_hash}
    for key in ("anonymous_inputs", "shape"):
        nodes = {name: "I" for name in circuit.inputs}
        for gate in circuit.gates:
            op = gate.op if key == "anonymous_inputs" else "G"
            nodes[gate.name] = digest(op + "(" + ",".join(sorted(nodes[n] for n in gate.inputs)) + ")")
        outputs = sorted(nodes[o] for o in circuit.outputs)
        result[key] = digest(json.dumps([sorted(nodes.values()), outputs]))
    return result


def aliases(items: list[dict]) -> list[dict]:
    exprs = [arithmetic(r["integrand_str"]) for r in items]
    matrix = np.stack([probe(f) for f in exprs])
    results = []
    for j, f in enumerate(exprs):
        for i in near_matches(matrix[:j], matrix[j]):
            ratio = sp.trigsimp(exprs[i] / f)
            if ratio.free_symbols:
                ratio = sp.simplify(exprs[i].rewrite(sp.exp) / f.rewrite(sp.exp))
            fixed = not ratio.free_symbols and ratio.is_finite is True and ratio.is_zero is False
            results.append(
                {
                    "left": items[i]["problem_id"],
                    "right": items[j]["problem_id"],
                    "ratio": str(ratio),
                    "confirmed": fixed,
                }
            )
    return results


def audit(data: Path) -> dict:
    texts, graphs, _, _, hashes = training_questions(data)
    if hashes != json.loads(AUDIT.read_text())["sources"]:
        raise ValueError("Wrong training source")
    train = [signatures(parse_circuit(s)) for s in sorted(texts) if s.startswith("Diagnose the")]
    if {r["topology"] for r in train} != graphs:
        raise ValueError("Incomplete circuit set")
    known = {k: {r[k] for r in train} for k in train[0]}
    hits = {k: set() for k in known}
    for seed in (42, 137, 2026):
        for task in generate_circuit_split("test", count=150, seed=seed):
            sig = signatures(Circuit.from_dict(task["circuit"]))
            for k in known:
                if sig[k] in known[k]:
                    hits[k].add(task["topology_hash"])
    controls = heldout_integrals(load_ood_integrals())
    return {"sources": hashes, "within": aliases(controls), "matches": {k: sorted(v) for k, v in hits.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = audit(args.data)
    if args.output:
        args.output.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")
    elif payload != json.loads(PATH.read_text()):
        raise ValueError("Unexpected circuit or formula relation")
    sys.stdout.write(json.dumps({k: len(v) for k, v in payload["matches"].items()}) + "\n")


if __name__ == "__main__":
    main()
