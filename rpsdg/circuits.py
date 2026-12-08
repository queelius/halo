"""Deterministic Abductive Circuit Fault Diagnosis generator, witness formatter, and exact verifier.

Pure Python stdlib only — zero external dependencies, deterministic by (split, seed),
with disjoint topology hashing across train/val/test/extrap/fresh splits.
"""

from __future__ import annotations

import hashlib
import itertools
import random
import re
from dataclasses import dataclass
from typing import Any

from .calculus import extract_boxed

NO_FAULT = "NO_FAULT"
_BINARY_OPS = ("AND", "OR", "XOR", "NAND", "NOR")

_CIRCUIT_SPLIT_SALTS: dict[str, int] = {
    "train": 500009,
    "val": 600011,
    "test": 700001,
    "extrap": 800011,
    "fresh": 950009,
}

_ELIM_LINE_RE = re.compile(
    r"ELIMINATE\s+([A-Za-z0-9_@]+)\s+VIA\s+obs\s*#?\s*(\d+)\s*:\s*predicts\s+([01]+)\s*(?:!=|≠)\s*observed\s+([01?]+)",
    re.IGNORECASE,
)


def eval_gate(op: str, vals: tuple[int, ...]) -> int:
    if op == "NOT":
        if len(vals) != 1:
            raise ValueError(f"NOT gate expects 1 input, got {len(vals)}")
        return 1 - vals[0]
    a, b = vals
    if op == "AND":
        return a & b
    if op == "OR":
        return a | b
    if op == "XOR":
        return a ^ b
    if op == "NAND":
        return 1 - (a & b)
    if op == "NOR":
        return 1 - (a | b)
    raise ValueError(f"Unsupported gate op: {op}")


@dataclass(frozen=True)
class Gate:
    name: str
    op: str
    inputs: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "op": self.op, "inputs": list(self.inputs)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Gate":
        return cls(name=d["name"], op=d["op"], inputs=tuple(d["inputs"]))


@dataclass(frozen=True)
class Observation:
    obs_id: int
    inputs: str
    outputs: str  # '?' denotes a masked/unobserved sensor bit

    def to_dict(self) -> dict[str, Any]:
        return {"obs_id": self.obs_id, "inputs": self.inputs, "outputs": self.outputs}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Observation":
        return cls(obs_id=int(d["obs_id"]), inputs=d["inputs"], outputs=d["outputs"])


@dataclass(frozen=True)
class Circuit:
    inputs: tuple[str, ...]
    gates: tuple[Gate, ...]
    outputs: tuple[str, ...]
    topology_hash: str

    def all_faults(self) -> list[str]:
        faults = [NO_FAULT]
        for g in self.gates:
            faults.append(f"{g.name}@0")
            faults.append(f"{g.name}@1")
        return faults

    def to_dict(self) -> dict[str, Any]:
        return {
            "inputs": list(self.inputs),
            "gates": [g.to_dict() for g in self.gates],
            "outputs": list(self.outputs),
            "topology_hash": self.topology_hash,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Circuit":
        return cls(
            inputs=tuple(d["inputs"]),
            gates=tuple(Gate.from_dict(g) for g in d["gates"]),
            outputs=tuple(d["outputs"]),
            topology_hash=d["topology_hash"],
        )

    def render_text(self) -> str:
        lines = [
            f"Primary inputs: {', '.join(self.inputs)}",
            f"Primary outputs (in bit order): {', '.join(self.outputs)}",
            "Gates:",
        ]
        for g in self.gates:
            if g.op == "NOT":
                lines.append(f"  {g.name} = NOT({g.inputs[0]})")
            else:
                lines.append(f"  {g.name} = {g.op}({g.inputs[0]}, {g.inputs[1]})")
        return "\n".join(lines)


@dataclass(frozen=True)
class CircuitVerifyResult:
    verdict_ok: bool
    strict_certificate_ok: bool
    all_steps_valid: bool
    parsed_verdict: list[str] | None
    true_survivors: list[str]
    n_cited_steps: int
    n_valid_steps: int
    n_invalid_steps: int
    elimination_coverage: float
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict_ok": self.verdict_ok,
            "strict_certificate_ok": self.strict_certificate_ok,
            "all_steps_valid": self.all_steps_valid,
            "parsed_verdict": self.parsed_verdict,
            "true_survivors": self.true_survivors,
            "n_cited_steps": self.n_cited_steps,
            "n_valid_steps": self.n_valid_steps,
            "n_invalid_steps": self.n_invalid_steps,
            "elimination_coverage": self.elimination_coverage,
            "reason": self.reason,
        }


def compute_topology_hash(inputs: tuple[str, ...], gates: tuple[Gate, ...], outputs: tuple[str, ...]) -> str:
    """Rename-invariant structural graph signature for strict train/eval topology separation."""
    sig: dict[str, str] = {inp: f"IN:{idx}" for idx, inp in enumerate(inputs)}
    for g in gates:
        in_sigs = [sig[x] for x in g.inputs]
        if g.op != "NOT":
            in_sigs = sorted(in_sigs)
        sig[g.name] = hashlib.sha256(f"{g.op}({','.join(in_sigs)})".encode("utf-8")).hexdigest()[:12]
    out_sigs = sorted(sig[o] for o in outputs)
    full = f"n_in={len(inputs)}|n_g={len(gates)}|outs={','.join(out_sigs)}"
    return hashlib.sha256(full.encode("utf-8")).hexdigest()[:16]


def parse_fault(fault_str: str) -> tuple[str | None, int | None]:
    f = fault_str.strip()
    if f.upper() in ("NO_FAULT", "NONE", "HEALTHY"):
        return None, None
    if "@" not in f:
        raise ValueError(f"Invalid fault format: {fault_str}")
    gate_name, val_s = f.rsplit("@", 1)
    val = int(val_s)
    if val not in (0, 1):
        raise ValueError(f"Stuck-at value must be 0 or 1: {fault_str}")
    return gate_name.strip(), val


def simulate(
    circuit: Circuit,
    fault: str,
    input_bits: str,
    *,
    return_trace: bool = False,
) -> str | tuple[str, dict[str, int]]:
    if len(input_bits) != len(circuit.inputs):
        raise ValueError(f"Expected {len(circuit.inputs)} input bits, got {len(input_bits)}")
    fault_gate, fault_val = parse_fault(fault)
    env: dict[str, int] = {name: int(ch) for name, ch in zip(circuit.inputs, input_bits)}
    for g in circuit.gates:
        if fault_gate is not None and g.name == fault_gate:
            env[g.name] = int(fault_val)  # type: ignore[arg-type]
        else:
            env[g.name] = eval_gate(g.op, tuple(env[inp] for inp in g.inputs))
    out_bits = "".join(str(env[o]) for o in circuit.outputs)
    if return_trace:
        return out_bits, env
    return out_bits


def matches_observation(pred_bits: str, obs_bits: str) -> bool:
    if len(pred_bits) != len(obs_bits):
        return False
    return all(o == "?" or p == o for p, o in zip(pred_bits, obs_bits))


def first_mismatch_index(pred_bits: str, obs_bits: str) -> int | None:
    for idx, (p, o) in enumerate(zip(pred_bits, obs_bits)):
        if o != "?" and p != o:
            return idx
    return None


def surviving_hypotheses(circuit: Circuit, observations: list[Observation]) -> list[str]:
    survivors: list[str] = []
    for h in circuit.all_faults():
        ok = True
        for obs in observations:
            pred = simulate(circuit, h, obs.inputs)
            assert isinstance(pred, str)
            if not matches_observation(pred, obs.outputs):
                ok = False
                break
        if ok:
            survivors.append(h)
    return sorted(survivors)


def compute_elimination_witness(circuit: Circuit, observations: list[Observation]) -> dict[str, Any]:
    """Compute exact surviving fault set, per-rival elimination witness, and forward causal traces."""
    survivors: list[str] = []
    eliminations: list[dict[str, Any]] = []

    for h in circuit.all_faults():
        eliminated_by: dict[str, Any] | None = None
        for obs in observations:
            pred = simulate(circuit, h, obs.inputs)
            assert isinstance(pred, str)
            m_idx = first_mismatch_index(pred, obs.outputs)
            if m_idx is not None:
                eliminated_by = {
                    "fault": h,
                    "obs_id": obs.obs_id,
                    "inputs": obs.inputs,
                    "predicted": pred,
                    "observed": obs.outputs,
                    "mismatch_bit": m_idx,
                    "mismatch_output": circuit.outputs[m_idx],
                    "pred_bit": pred[m_idx],
                    "obs_bit": obs.outputs[m_idx],
                }
                break
        if eliminated_by is None:
            survivors.append(h)
        else:
            eliminations.append(eliminated_by)

    survivors.sort()

    causal_traces: dict[str, list[dict[str, Any]]] = {}
    for h in survivors:
        traces_h = []
        for obs in observations:
            pred, env = simulate(circuit, h, obs.inputs, return_trace=True)
            traces_h.append(
                {
                    "obs_id": obs.obs_id,
                    "inputs": obs.inputs,
                    "gate_values": {g.name: env[g.name] for g in circuit.gates},
                    "predicted": pred,
                    "observed": obs.outputs,
                }
            )
        causal_traces[h] = traces_h

    min_obs_needed = len(observations)
    target_set = set(survivors)
    for r in range(1, len(observations)):
        if any(
            set(surviving_hypotheses(circuit, list(subset))) == target_set
            for subset in itertools.combinations(observations, r)
        ):
            min_obs_needed = r
            break

    return {
        "survivors": survivors,
        "is_unique": len(survivors) == 1,
        "eliminations": eliminations,
        "causal_traces": causal_traces,
        "min_obs_needed": min_obs_needed,
    }


def _random_gate_names(rng: random.Random, n_gates: int) -> list[str]:
    letters = "abcdefghjkmnpqrstuvwxyz"
    pool = [f"G_{ch}{d}" for ch in letters for d in range(1, 10)]
    return rng.sample(pool, k=n_gates)


def sample_random_circuit(
    rng: random.Random,
    *,
    n_inputs: int = 4,
    n_gates: int = 7,
    n_outputs: int = 3,
) -> Circuit:
    inputs = tuple(f"x{i}" for i in range(n_inputs))
    gate_names = _random_gate_names(rng, n_gates)
    available: list[str] = list(inputs)
    gates: list[Gate] = []

    for idx, gname in enumerate(gate_names):
        if rng.random() < 0.15 and len(available) >= 1:
            gates.append(Gate(name=gname, op="NOT", inputs=(rng.choice(available),)))
        else:
            op = rng.choice(_BINARY_OPS)
            if idx >= 2 and rng.random() < 0.75:
                a = rng.choice(gate_names[:idx])
                b = rng.choice([v for v in available if v != a])
            else:
                a, b = rng.sample(available, k=2)
            gates.append(Gate(name=gname, op=op, inputs=(a, b)))
        available.append(gname)

    last_k = gate_names[max(0, n_gates - max(n_outputs + 2, n_outputs)) :]
    outputs = tuple(rng.sample(last_k, k=n_outputs))
    topo = compute_topology_hash(inputs, tuple(gates), outputs)
    return Circuit(inputs=inputs, gates=tuple(gates), outputs=outputs, topology_hash=topo)


def _choose_informative_probes(
    rng: random.Random,
    circuit: Circuit,
    true_fault: str,
    *,
    max_obs: int = 4,
    require_unique: bool = True,
) -> list[Observation] | None:
    all_vecs = ["".join(bits) for bits in itertools.product("01", repeat=len(circuit.inputs))]
    rng.shuffle(all_vecs)
    candidates = all_vecs[: min(len(all_vecs), 16)]

    obs_list: list[Observation] = []
    alive = set(circuit.all_faults())
    for step in range(1, max_obs + 1):
        best_vec: str | None = None
        best_next_alive: set[str] | None = None
        best_score = (10**9, 0.0)
        for vec in candidates:
            if any(o.inputs == vec for o in obs_list):
                continue
            target_out = simulate(circuit, true_fault, vec)
            assert isinstance(target_out, str)
            next_alive = {h for h in alive if simulate(circuit, h, vec) == target_out}
            if len(next_alive) == len(alive):
                continue
            score = (len(next_alive), rng.random()) if require_unique else (abs(len(next_alive) - 2), rng.random())
            if score < best_score:
                best_score = score
                best_vec = vec
                best_next_alive = next_alive
        if best_vec is None or best_next_alive is None:
            break
        target_out = simulate(circuit, true_fault, best_vec)
        assert isinstance(target_out, str)
        obs_list.append(Observation(obs_id=step, inputs=best_vec, outputs=target_out))
        alive = best_next_alive
        if require_unique and len(alive) == 1:
            return obs_list
        if (not require_unique) and 2 <= len(alive) <= 3 and step >= 2:
            return obs_list

    if require_unique and len(alive) == 1 and len(obs_list) >= 2:
        return obs_list
    if (not require_unique) and 2 <= len(alive) <= 3 and len(obs_list) >= 2:
        return obs_list
    return None


def sample_diagnostic_instance(
    rng: random.Random,
    *,
    n_inputs: int = 4,
    n_gates: int = 7,
    n_outputs: int = 3,
    max_obs: int = 4,
    want_ambiguous: bool = False,
    forbidden_topos: set[str] | None = None,
    max_attempts: int = 200,
) -> dict[str, Any] | None:
    forbid = forbidden_topos or set()
    for _ in range(max_attempts):
        circuit = sample_random_circuit(rng, n_inputs=n_inputs, n_gates=n_gates, n_outputs=n_outputs)
        if circuit.topology_hash in forbid:
            continue
        fault = rng.choice(circuit.all_faults())
        obs = _choose_informative_probes(rng, circuit, fault, max_obs=max_obs, require_unique=(not want_ambiguous))
        if obs is None:
            continue
        if want_ambiguous and rng.random() < 0.4:
            o_last = obs[-1]
            bit_idx = rng.randrange(len(o_last.outputs))
            masked_out = o_last.outputs[:bit_idx] + "?" + o_last.outputs[bit_idx + 1 :]
            obs_masked = obs[:-1] + [Observation(obs_id=o_last.obs_id, inputs=o_last.inputs, outputs=masked_out)]
            surv = surviving_hypotheses(circuit, obs_masked)
            if 2 <= len(surv) <= 4:
                obs = obs_masked
        witness = compute_elimination_witness(circuit, obs)
        if want_ambiguous and witness["is_unique"]:
            continue
        if (not want_ambiguous) and (not witness["is_unique"]):
            continue
        if len(obs) < 2:
            continue
        return {
            "circuit": circuit.to_dict(),
            "observations": [o.to_dict() for o in obs],
            "n_inputs": n_inputs,
            "n_gates": n_gates,
            "n_outputs": n_outputs,
            "n_obs": len(obs),
            "topology_hash": circuit.topology_hash,
            "survivors": witness["survivors"],
            "is_unique": witness["is_unique"],
            "min_obs_needed": witness["min_obs_needed"],
            "eliminations": witness["eliminations"],
            "causal_traces": witness["causal_traces"],
        }
    return None


def sample_counterfactual_triplet(
    rng: random.Random,
    *,
    n_inputs: int = 4,
    n_gates: int = 7,
    n_outputs: int = 3,
    max_obs: int = 4,
    forbidden_topos: set[str] | None = None,
    max_attempts: int = 400,
) -> dict[str, Any] | None:
    """Sample a matched (cf_a, cf_b, ambig) counterfactual + masked-ambiguity triplet on ONE circuit."""
    forbid = forbidden_topos or set()
    for _ in range(max_attempts):
        circuit = sample_random_circuit(rng, n_inputs=n_inputs, n_gates=n_gates, n_outputs=n_outputs)
        if circuit.topology_hash in forbid:
            continue
        fault_a = rng.choice(circuit.all_faults())
        obs_a = _choose_informative_probes(rng, circuit, fault_a, max_obs=max_obs, require_unique=True)
        if obs_a is None or len(obs_a) < 2:
            continue

        candidates = [(oi, bi) for oi in range(len(obs_a)) for bi in range(n_outputs)]
        rng.shuffle(candidates)
        for oi, bi in candidates:
            orig_o = obs_a[oi]
            flipped = "1" if orig_o.outputs[bi] == "0" else "0"
            out_b = orig_o.outputs[:bi] + flipped + orig_o.outputs[bi + 1 :]
            obs_b = obs_a[:oi] + [Observation(obs_id=orig_o.obs_id, inputs=orig_o.inputs, outputs=out_b)] + obs_a[oi + 1 :]
            surv_b = surviving_hypotheses(circuit, obs_b)
            if len(surv_b) != 1 or surv_b[0] == fault_a:
                continue

            out_c = orig_o.outputs[:bi] + "?" + orig_o.outputs[bi + 1 :]
            obs_c = obs_a[:oi] + [Observation(obs_id=orig_o.obs_id, inputs=orig_o.inputs, outputs=out_c)] + obs_a[oi + 1 :]
            surv_c = surviving_hypotheses(circuit, obs_c)
            if len(surv_c) < 2 or fault_a not in surv_c or surv_b[0] not in surv_c:
                continue

            w_a = compute_elimination_witness(circuit, obs_a)
            w_b = compute_elimination_witness(circuit, obs_b)
            w_c = compute_elimination_witness(circuit, obs_c)
            return {
                "topology_hash": circuit.topology_hash,
                "circuit": circuit.to_dict(),
                "decisive_obs_id": orig_o.obs_id,
                "decisive_bit_idx": bi,
                "decisive_output_gate": circuit.outputs[bi],
                "cf_a": {
                    "observations": [o.to_dict() for o in obs_a],
                    "survivors": w_a["survivors"],
                    "is_unique": True,
                    "min_obs_needed": w_a["min_obs_needed"],
                    "eliminations": w_a["eliminations"],
                    "causal_traces": w_a["causal_traces"],
                },
                "cf_b": {
                    "observations": [o.to_dict() for o in obs_b],
                    "survivors": w_b["survivors"],
                    "is_unique": True,
                    "min_obs_needed": w_b["min_obs_needed"],
                    "eliminations": w_b["eliminations"],
                    "causal_traces": w_b["causal_traces"],
                },
                "ambig": {
                    "observations": [o.to_dict() for o in obs_c],
                    "survivors": w_c["survivors"],
                    "is_unique": False,
                    "min_obs_needed": w_c["min_obs_needed"],
                    "eliminations": w_c["eliminations"],
                    "causal_traces": w_c["causal_traces"],
                },
            }
    return None


def format_verdict_box(survivors: list[str]) -> str:
    s = sorted(survivors)
    if len(s) == 1:
        return f"\\boxed{{{s[0]}}}"
    return f"\\boxed{{AMBIGUOUS: {', '.join(s)}}}"


def render_circuit_elimination_witness(row: dict[str, Any]) -> str:
    """Compact reverse fault-injection discriminative elimination witness for Self-RPSDG."""
    verdict = format_verdict_box(row["survivors"])
    elim_lines = [
        f"  {el['fault']} contradicted by obs {el['obs_id']}: predicts {el['predicted']} != observed {el['observed']} "
        f"(bit {el['mismatch_output']}: {el['pred_bit']} vs {el['obs_bit']})"
        for el in row["eliminations"]
    ]
    return f"Verdict: {verdict}\nRival eliminations:\n" + "\n".join(elim_lines)


def build_deterministic_certificate(
    circuit: Circuit | dict[str, Any],
    observations: list[Observation] | list[dict[str, Any]],
    eliminations: list[dict[str, Any]],
    survivors: list[str],
) -> tuple[str, str]:
    """Return (reasoning_content, content) for a forward-causal circuit diagnosis certificate.

    - ``reasoning_content`` (``to=self``): genuine forward gate-by-gate Boolean simulation of
      ``NO_FAULT`` on each observation followed by active-cone single stuck-at fault propagation
      across the shrinking surviving hypothesis set (zero witness/hindsight language).
    - ``content`` (``to=user``): concise observation-grouped ``ELIMINATE`` certificate lines
      and final ``\\boxed{...}`` verdict.
    """
    c = circuit if isinstance(circuit, Circuit) else Circuit.from_dict(circuit)
    obs_list = [o if isinstance(o, Observation) else Observation.from_dict(o) for o in observations]
    sorted_survivors = sorted(survivors)

    # 1. Build genuine forward gate-by-gate simulation reasoning_content
    rc_lines: list[str] = [
        f"We test all {len(c.all_faults())} single-fault hypotheses forward across {len(obs_list)} observation(s)."
    ]
    alive: list[str] = list(c.all_faults())

    for obs in obs_list:
        nom_out, nom_env = simulate(c, NO_FAULT, obs.inputs, return_trace=True)
        assert isinstance(nom_out, str) and isinstance(nom_env, dict)
        nom_match = matches_observation(nom_out, obs.outputs)
        gate_evals: list[str] = []
        for g in c.gates:
            in_vals = ",".join(str(nom_env[inp]) for inp in g.inputs)
            gate_evals.append(f"{g.name}={g.op}({in_vals})={nom_env[g.name]}")
        rc_lines.append("")
        rc_lines.append(f"Obs {obs.obs_id} (in={obs.inputs}, obs={obs.outputs}; {len(alive)} alive):")
        rc_lines.append(
            f"  NO_FAULT: {', '.join(gate_evals)} -> out={nom_out} ({'matches' if nom_match else 'mismatch'})"
        )

        next_alive: list[str] = []
        same_as_nom_elim: list[str] = []
        same_as_nom_keep: list[str] = []
        diff_elim_lines: list[str] = []
        diff_keep_lines: list[str] = []

        for h in alive:
            if h == NO_FAULT:
                if nom_match:
                    next_alive.append(h)
                continue
            fg, fv = parse_fault(h)
            assert fg is not None and fv is not None
            if nom_env[fg] == fv:
                # Fault value equals nominal gate output -> identical downstream propagation
                if nom_match:
                    same_as_nom_keep.append(h)
                    next_alive.append(h)
                else:
                    same_as_nom_elim.append(h)
                continue
            pred_out, f_env = simulate(c, h, obs.inputs, return_trace=True)
            assert isinstance(pred_out, str) and isinstance(f_env, dict)
            changed = [f"{g.name}={f_env[g.name]}" for g in c.gates if f_env[g.name] != nom_env[g.name]]
            prop_str = ",".join(changed)
            if matches_observation(pred_out, obs.outputs):
                diff_keep_lines.append(f"  {h}: flip({prop_str}) -> out={pred_out} (keep)")
                next_alive.append(h)
            else:
                diff_elim_lines.append(f"  {h}: flip({prop_str}) -> out={pred_out} != {obs.outputs} (elim)")

        if same_as_nom_elim:
            rc_lines.append(
                f"  Same-as-NO_FAULT (out={nom_out} != {obs.outputs}, elim): {', '.join(same_as_nom_elim)}"
            )
        if same_as_nom_keep:
            rc_lines.append(f"  Same-as-NO_FAULT (out={nom_out}, keep): {', '.join(same_as_nom_keep)}")
        rc_lines.extend(diff_elim_lines)
        rc_lines.extend(diff_keep_lines)
        alive = next_alive
        rc_lines.append(f"  Remaining after obs {obs.obs_id}: {', '.join(sorted(alive))}")

    # 2. Build concise observation-grouped ELIMINATE certificate + boxed verdict for content
    content_lines: list[str] = []
    by_obs: dict[int, list[dict[str, Any]]] = {}
    for el in eliminations:
        by_obs.setdefault(int(el["obs_id"]), []).append(el)

    for obs in obs_list:
        els = by_obs.get(obs.obs_id, [])
        if not els:
            continue
        content_lines.append(
            f"Observation {obs.obs_id} (inputs={obs.inputs}, observed={obs.outputs}) eliminates {len(els)} rival(s):"
        )
        for el in sorted(els, key=lambda x: x["fault"]):
            content_lines.append(
                f"ELIMINATE {el['fault']} VIA obs {el['obs_id']}: predicts {el['predicted']} != observed {el['observed']}"
            )
        content_lines.append("")

    if len(sorted_survivors) == 1:
        summary = f"Only `{sorted_survivors[0]}` matches all {len(obs_list)} observation(s)."
    else:
        summary = (
            f"The {len(sorted_survivors)} faults {', '.join(sorted_survivors)} remain observationally "
            f"indistinguishable across all {len(obs_list)} observation(s)."
        )
    content_lines.append(summary)
    content_lines.append(format_verdict_box(sorted_survivors))

    reasoning_content = "\n".join(rc_lines).strip()
    final_content = "\n".join(content_lines).strip()
    return reasoning_content, final_content


def generate_circuit_split(
    split: str,
    count: int | None = None,
    *,
    seed: int = 42,
    forbidden_topos: set[str] | None = None,
    ambiguous_ratio: float = 0.35,
) -> list[dict[str, Any]]:
    """Generate a deterministic, topology-disjoint Abductive Circuit Diagnosis split.

    Splits:
      - ``train``: default 600 instances (n_inputs=4, n_gates=7, n_outputs=3, mixed unique/ambig)
      - ``val``: default 90 instances (4-in, 7-gate, 3-out)
      - ``test``: default 150 instances = 50 counterfactual+ambiguity triplets (3 rows/triplet)
      - ``extrap``: default 90 OOD larger/deeper circuits (n_inputs=5, n_gates=9..10, n_outputs=3..4)
      - ``fresh``: default 75 fresh unseen instances (15 triplets = 45 rows + 30 extrap rows)
    """
    if split not in _CIRCUIT_SPLIT_SALTS:
        raise ValueError(f"Unknown circuit split '{split}'; expected one of {sorted(_CIRCUIT_SPLIT_SALTS)}")

    rng_seed = int(hashlib.sha256(f"circuit:{split}:{_CIRCUIT_SPLIT_SALTS[split]}:{seed}".encode("utf-8")).hexdigest()[:12], 16)
    rng = random.Random(rng_seed)
    used_topos: set[str] = set(forbidden_topos or set())
    rows: list[dict[str, Any]] = []

    def _emit_triplet(trip_idx: int, *, n_inputs: int, n_gates: int, n_outputs: int, max_obs: int) -> list[dict[str, Any]]:
        trip = sample_counterfactual_triplet(
            rng,
            n_inputs=n_inputs,
            n_gates=n_gates,
            n_outputs=n_outputs,
            max_obs=max_obs,
            forbidden_topos=used_topos,
        )
        if trip is None:
            raise RuntimeError(f"Failed to sample counterfactual triplet {trip_idx} for split '{split}'")
        used_topos.add(trip["topology_hash"])
        tid = f"circ_{split}_s{seed}_trip{trip_idx:04d}"
        out_rows: list[dict[str, Any]] = []
        for variant in ("cf_a", "cf_b", "ambig"):
            sub = trip[variant]
            row = {
                "problem_id": f"{tid}_{variant}",
                "domain": "circuits",
                "split": split,
                "triplet_id": tid,
                "variant": variant,
                "topology_hash": trip["topology_hash"],
                "circuit": trip["circuit"],
                "observations": sub["observations"],
                "n_inputs": n_inputs,
                "n_gates": n_gates,
                "n_outputs": n_outputs,
                "n_obs": len(sub["observations"]),
                "survivors": sub["survivors"],
                "is_unique": sub["is_unique"],
                "min_obs_needed": sub["min_obs_needed"],
                "eliminations": sub["eliminations"],
                "causal_traces": sub["causal_traces"],
            }
            row["compact_witness"] = render_circuit_elimination_witness(row)
            out_rows.append(row)
        return out_rows

    if split == "test":
        n_triplets = max(1, (count // 3) if count is not None else 50)
        for ti in range(n_triplets):
            rows.extend(_emit_triplet(ti, n_inputs=4, n_gates=7, n_outputs=3, max_obs=4))
        return rows

    if split == "fresh":
        total = count if count is not None else 75
        n_triplets = max(1, (total * 3 // 5) // 3)
        for ti in range(n_triplets):
            rows.extend(_emit_triplet(ti, n_inputs=4, n_gates=7, n_outputs=3, max_obs=4))
        rem = max(0, total - len(rows))
        for ei in range(rem):
            n_g = rng.choice([9, 10])
            n_o = rng.choice([3, 4])
            want_ambig = rng.random() < ambiguous_ratio
            inst = sample_diagnostic_instance(
                rng,
                n_inputs=5,
                n_gates=n_g,
                n_outputs=n_o,
                max_obs=5,
                want_ambiguous=want_ambig,
                forbidden_topos=used_topos,
            )
            if inst is None:
                raise RuntimeError(f"Failed to sample fresh extrap circuit {ei}")
            used_topos.add(inst["topology_hash"])
            inst.update(
                {
                    "problem_id": f"circ_fresh_s{seed}_extrap_{ei:04d}",
                    "domain": "circuits",
                    "split": "fresh",
                    "variant": "extrap_ambig" if want_ambig else "extrap_unique",
                    "compact_witness": render_circuit_elimination_witness(inst),
                }
            )
            rows.append(inst)
        return rows

    if split == "extrap":
        target = count if count is not None else 90
        for i in range(target):
            n_g = rng.choice([9, 10])
            n_o = rng.choice([3, 4])
            want_ambig = rng.random() < ambiguous_ratio
            inst = sample_diagnostic_instance(
                rng,
                n_inputs=5,
                n_gates=n_g,
                n_outputs=n_o,
                max_obs=5,
                want_ambiguous=want_ambig,
                forbidden_topos=used_topos,
            )
            if inst is None:
                raise RuntimeError(f"Failed to sample extrap circuit {i}")
            used_topos.add(inst["topology_hash"])
            inst.update(
                {
                    "problem_id": f"circ_extrap_s{seed}_{i:04d}",
                    "domain": "circuits",
                    "split": "extrap",
                    "variant": "extrap_ambig" if want_ambig else "extrap_unique",
                    "compact_witness": render_circuit_elimination_witness(inst),
                }
            )
            rows.append(inst)
        return rows

    # train or val
    target = count if count is not None else (600 if split == "train" else 90)
    for i in range(target):
        want_ambig = rng.random() < ambiguous_ratio
        inst = sample_diagnostic_instance(
            rng,
            n_inputs=4,
            n_gates=7,
            n_outputs=3,
            max_obs=4,
            want_ambiguous=want_ambig,
            forbidden_topos=used_topos,
        )
        if inst is None:
            raise RuntimeError(f"Failed to sample {split} circuit {i}")
        used_topos.add(inst["topology_hash"])
        inst.update(
            {
                "problem_id": f"circ_{split}_s{seed}_{i:04d}",
                "domain": "circuits",
                "split": split,
                "variant": "ambig" if want_ambig else "unique",
                "compact_witness": render_circuit_elimination_witness(inst),
            }
        )
        rows.append(inst)
    return rows


# ---------------------------------------------------------------------------
# Exact verdict + elimination-certificate verifier
# ---------------------------------------------------------------------------


def _canon_fault(tok: str, valid_faults: set[str]) -> str | None:
    s = tok.strip().strip("`*$()[].,;")
    if not s:
        return None
    if s.upper() in ("NO_FAULT", "NONE", "HEALTHY"):
        return NO_FAULT
    if s in valid_faults:
        return s
    lower_map = {vf.lower(): vf for vf in valid_faults}
    return lower_map.get(s.lower())


def parse_verdict_box(boxed: str | None, valid_faults: set[str]) -> list[str] | None:
    """Parse \\boxed{G_a7@0} or \\boxed{AMBIGUOUS: G_a7@0, G_m2@1} into a sorted fault list."""
    if not boxed:
        return None
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", boxed.strip())
    s = s.replace(r"\_", "_").strip()

    is_ambig = bool(re.match(r"^AMBIGUOUS\s*:", s, re.IGNORECASE))
    if is_ambig:
        body = re.sub(r"^AMBIGUOUS\s*:\s*", "", s, flags=re.IGNORECASE).strip()
        parts = [p.strip() for p in re.split(r"[,;]+|\band\b", body) if p.strip()]
    else:
        parts = [p.strip() for p in re.split(r"[,;]+", s) if p.strip()]
    if not parts:
        return None

    parsed: list[str] = []
    for p in parts:
        cf = _canon_fault(p, valid_faults)
        if cf is None:
            return None
        parsed.append(cf)
    unique_sorted = sorted(set(parsed))
    if len(unique_sorted) > 1 and not is_ambig:
        return None
    if len(unique_sorted) == 1 and is_ambig:
        return None
    return unique_sorted


def verify_circuit_response(
    circuit: Circuit | dict[str, Any],
    observations: list[Observation] | list[dict[str, Any]],
    response_text: str,
    *,
    reasoning_text: str = "",
    true_survivors: list[str] | None = None,
) -> CircuitVerifyResult:
    """Verify final boxed verdict AND every ELIMINATE certificate line via exact simulation."""
    c = circuit if isinstance(circuit, Circuit) else Circuit.from_dict(circuit)
    obs_list = [o if isinstance(o, Observation) else Observation.from_dict(o) for o in observations]
    valid_faults = set(c.all_faults())
    truth = sorted(true_survivors) if true_survivors is not None else surviving_hypotheses(c, obs_list)
    truth_set = set(truth)
    rivals_set = valid_faults - truth_set

    boxed = extract_boxed(response_text)
    if boxed is None and reasoning_text:
        boxed = extract_boxed(reasoning_text)
    parsed = parse_verdict_box(boxed, valid_faults)
    verdict_ok = (parsed is not None) and (parsed == truth)

    # Scan ELIMINATE certificate steps across both reasoning_content and final content
    combined = f"{reasoning_text}\n{response_text}" if reasoning_text else response_text
    obs_by_id = {obs.obs_id: obs for obs in obs_list}

    n_cited = 0
    n_valid = 0
    n_invalid = 0
    validly_eliminated: set[str] = set()
    invalid_reasons: list[str] = []

    for m in _ELIM_LINE_RE.finditer(combined):
        n_cited += 1
        raw_fault, obs_id_s, pred_bits, cited_obs_bits = m.groups()
        cf = _canon_fault(raw_fault, valid_faults)
        obs = obs_by_id.get(int(obs_id_s))
        if cf is None:
            n_invalid += 1
            invalid_reasons.append(f"unknown fault '{raw_fault}'")
            continue
        if obs is None:
            n_invalid += 1
            invalid_reasons.append(f"unknown obs {obs_id_s}")
            continue
        if cited_obs_bits != obs.outputs:
            n_invalid += 1
            invalid_reasons.append(f"misquoted obs {obs.obs_id}: {cited_obs_bits} != {obs.outputs}")
            continue
        actual_pred = simulate(c, cf, obs.inputs)
        assert isinstance(actual_pred, str)
        if pred_bits != actual_pred:
            n_invalid += 1
            invalid_reasons.append(f"wrong sim for {cf} on obs {obs.obs_id}: claimed {pred_bits}, actual {actual_pred}")
            continue
        if matches_observation(actual_pred, obs.outputs):
            n_invalid += 1
            invalid_reasons.append(f"false elimination of {cf} on obs {obs.obs_id}")
            continue
        if cf in truth_set:
            n_invalid += 1
            invalid_reasons.append(f"eliminated true survivor {cf}")
            continue
        n_valid += 1
        validly_eliminated.add(cf)

    coverage = (len(validly_eliminated) / len(rivals_set)) if rivals_set else 1.0
    all_steps_valid = n_invalid == 0
    strict_ok = bool(verdict_ok and all_steps_valid and (coverage >= 1.0 - 1e-9))

    reason = ""
    if not verdict_ok:
        reason = f"verdict_mismatch (parsed={parsed}, true={truth})"
    elif not all_steps_valid:
        reason = "; ".join(invalid_reasons[:3])
    elif coverage < 1.0:
        reason = f"incomplete elimination coverage ({len(validly_eliminated)}/{len(rivals_set)})"

    return CircuitVerifyResult(
        verdict_ok=verdict_ok,
        strict_certificate_ok=strict_ok,
        all_steps_valid=all_steps_valid,
        parsed_verdict=parsed,
        true_survivors=truth,
        n_cited_steps=n_cited,
        n_valid_steps=n_valid,
        n_invalid_steps=n_invalid,
        elimination_coverage=round(coverage, 4),
        reason=reason,
    )


def score_circuit_prediction(
    row: dict[str, Any],
    content: str,
    *,
    reasoning_content: str = "",
) -> CircuitVerifyResult:
    """Convenience verifier accepting a generated circuit row dict directly."""
    return verify_circuit_response(
        row["circuit"],
        row["observations"],
        content,
        reasoning_text=reasoning_content,
        true_survivors=row.get("survivors"),
    )
