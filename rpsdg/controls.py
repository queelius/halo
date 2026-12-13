"""Replay the paired effort, instruction, order and calculus controls on CPU.

Every score uses the visible response. Prompt hashes include decoding settings.
The saved flags suffice for recomputing the comparisons, not for regrading text.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from collections import Counter
from typing import Any

from rpsdg.audit_answers import digest, reference
from rpsdg.paired import Trial, compare
from rpsdg.prompts import make_inference_messages
from rpsdg.replication import DATA, MODELS, contrast, verified

Row = dict[str, Any]
SHA256 = "fc4e72f10f234ee81737d1e5b903b582f7cdaae197c84c7331649072157c127b"
PANELS = ("low", "protocol", "reverse")
COORDS = {487163: ("2", "1"), 145129: ("-2", "3"), 690741: ("1/2", "-2")}
TIERS = (2, 3, 4, 5)

STEPS = (
    "\n\nWork systematically. For each candidate, start with the first observation. "
    "Recompute gates in the given order, replacing the selected output by its stuck value "
    "before propagating downstream. At the first disagreement on a known output bit, "
    "record one ELIMINATE line and move on."
)
RECORD = (
    "\n\nUse the entire predicted bit string and copy "
    "the entire observed string including question marks. Put all ELIMINATE lines in the "
    "visible answer. Check that the number of lines plus survivors equals the number of "
    "candidates. Finish with the requested boxed survivor set."
)
GUIDE = STEPS + " " + RECORD.removeprefix("\n\n")


def reversed_view(original: Row) -> Row:
    """A semantics-preserving change of output coordinates and observation order."""
    row = dict(original)
    obs = original["observations"]
    row["observations"] = [
        dict(prev, obs_id=obs[i]["obs_id"], outputs=prev["outputs"][::-1]) for i, prev in enumerate(reversed(obs))
    ]
    circuit = original["circuit"]
    row["circuit"] = dict(circuit, outputs=circuit["outputs"][::-1])
    # Witnesses in the original coordinates must never enter the new view.
    for key in ("eliminations", "causal_traces", "compact_witness"):
        row.pop(key, None)
    return row


def load() -> Row:
    """Check the uncompressed file so gzip metadata is immaterial."""
    body = gzip.decompress((DATA / "controls.json.gz").read_bytes())
    if hashlib.sha256(body).hexdigest() != SHA256:
        raise ValueError("Control checksum mismatch")
    data = json.loads(body)
    template = DATA.parents[1] / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
    if hashlib.sha256(template.read_bytes()).hexdigest() != data["template"]:
        raise ValueError("Wrong template")
    return data


def check_request(row: Row, item: Row, panel: str) -> None:
    """Independently reassemble the exact request and check score consistency."""
    calculus = panel == "calculus"
    limit = 1600 if calculus else 4096
    view = reversed_view(item) if panel == "reverse" else item
    messages = make_inference_messages(view)
    if panel == "protocol":
        messages[0]["content"] += GUIDE
    payload = {
        "messages": messages,
        "max_tokens": limit,
        "temperature": 0,
        "seed": row["seed"],
        "chat_template_kwargs": {"reasoning_effort": "low" if panel == "low" else "medium"},
    }
    if digest(payload) != row["prompt_hash"]:
        raise ValueError("Mismatched prompt or decoding settings")
    for name in MODELS:
        side = row[name]
        if type(side["n_tokens"]) is not int or not 0 <= side["n_tokens"] <= limit:
            raise ValueError("Invalid output length")
        fields = ["public_strict"] if calculus else ["public_strict", "public_ok", "independent", "fully_consistent"]
        if any(type(side[k]) is not bool for k in fields):
            raise ValueError("Non-Boolean score")
        if calculus:
            allowed = (
                {"corroborated", "insufficient", "conflict", "unparsed", "failed"}
                if side["public_strict"]
                else {"rejected"}
            )
            if side["numerical"] not in allowed:
                raise ValueError("Inconsistent derivative audit")
        elif ((side["public_strict"] or side["independent"]) and not side["public_ok"]) or (
            side["fully_consistent"] and not side["independent"]
        ):
            raise ValueError("Inconsistent proof")


def circuit_rows(data: Row) -> dict[str, list[Row]]:
    """Attach original topologies only after checking one-to-one alignment."""
    ref = {
        (r["seed"], r["problem"]): (r, problem) for r, problem in reference("long") if r["split"] == "circuits_test"
    }
    if len(ref) != 450:
        raise ValueError("Wrong circuit set")
    out = {"original": [r for r in verified("long") if r["split"] == "circuits_test"]}
    for panel in PANELS:
        pending = dict(ref)
        rows = []
        for row in data[panel]:
            key = row["seed"], row["problem"]
            if key not in pending or row["split"] != "circuits_test":
                raise ValueError("Unknown or repeated circuit")
            metadata, item = pending.pop(key)
            check_request(row, item, panel)
            rows.append({**metadata, **row})
        if pending:
            raise ValueError("Missing circuits")
        out[panel] = rows
    return out


def math_rows(data: Row) -> dict[str, list[Row]]:
    """Match all edits to their seed and source including the three omissions."""
    originals = {r["problem"]: q for r, q in reference("heldout") if r["split"] == "ood_integrals"}
    expected = {f"edit_s{s}_{source}" for s in COORDS for source in originals}
    withheld = {f"edit_s487163_ood_{i:04d}" for i in (83, 114, 119)}
    if len(originals) != 140 or sorted(data["excluded"]) != sorted(withheld):
        raise ValueError("Wrong exclusion set")
    expected -= withheld
    pending = {(s, source) for s in COORDS for source in originals}
    fresh: set[str] = set()
    counts: Counter[tuple[int, int]] = Counter()
    out: dict[str, list[Row]] = {"new": [], "unchanged": [], "affine": []}
    for row in data["calculus"]:
        seed, split, problem, q = (row[k] for k in ("seed", "split", "problem", "question"))
        if seed not in COORDS or split not in out or q["reference_pass"] is not True:
            raise ValueError("Invalid calculus record")
        if split == "new":
            if problem in fresh or not problem.startswith(f"calc_fresh_s{seed}_t{q['tier']}_"):
                raise ValueError("Invalid fresh ID")
            fresh.add(problem)
            counts[seed, q["tier"]] += 1
        elif split == "unchanged":
            if (
                (seed, problem) not in pending
                or q["source_id"] != problem
                or any(
                    q[k] != originals[problem][k] for k in ("integrand_str", "antiderivative_str", "integrand_latex")
                )
            ):
                raise ValueError("Invalid original")
            pending.remove((seed, problem))
        else:
            if (
                problem not in expected
                or problem != f"edit_s{seed}_{q['source_id']}"
                or (q["a"], q["b"]) != COORDS[seed]
            ):
                raise ValueError("Invalid edit")
            expected.remove(problem)
        check_request(row, {"domain": "calculus", **q}, "calculus")
        out[split].append(row)
    if pending or expected or counts != {(s, t): 40 for s in COORDS for t in TIERS}:
        raise ValueError("Incomplete calculus panel")
    return out


def tokens(rows: list[Row], cap: int) -> Row:
    return {
        name: {
            "total": sum(r[name]["n_tokens"] for r in rows),
            "at_cap": sum(r[name]["n_tokens"] == cap for r in rows),
        }
        for name in MODELS
    }


def length_breakdown(rows: list[Row]) -> Row:
    """Account for every gain by length. Conditioning on completion is descriptive."""
    out = {}
    for a, b in ((False, False), (True, False), (False, True), (True, True)):
        group = [r for r in rows if (r["base"]["n_tokens"] == 1600, r["trained"]["n_tokens"] == 1600) == (a, b)]
        key = {(False, False): "neither", (True, False): "base", (False, True): "trained", (True, True): "both"}[a, b]
        out[key] = {"n": len(group), **{name: sum(r[name]["public_strict"] for r in group) for name in MODELS}}
    return out


def arithmetic(rows: list[Row], aliases: dict[str, str], draws: int, *, checked: bool = False) -> Row:
    trials = []
    for row in rows:
        q = row["question"]
        fresh = row["split"] == "new"
        unit = row["problem"] if fresh else q["source_id"]
        unit = aliases.get(unit, unit)
        stratum = (row["seed"], q["tier"]) if fresh else None
        a, b = (row[name]["numerical"] == "corroborated" if checked else row[name]["public_strict"] for name in MODELS)
        trials.append(Trial(unit, a, b, stratum))
    return compare(trials, draws=draws)


def matching(groups: dict[str, list[Row]], aliases: dict[str, str], draws: int) -> Row:
    originals = {(r["seed"], r["problem"]): r for r in groups["unchanged"]}
    changes: dict[str, list[Trial]] = {name: [] for name in MODELS}
    both = []
    for row in groups["affine"]:
        source = row["question"]["source_id"]
        unit = aliases.get(source, source)
        original = originals[row["seed"], source]
        for name in MODELS:
            changes[name].append(Trial(unit, original[name]["public_strict"], row[name]["public_strict"]))
        both.append(Trial(unit, *(changes[n][-1].control and changes[n][-1].treatment for n in MODELS)))
    return {"both": compare(both, draws=draws), **{name: compare(changes[name], draws=draws) for name in MODELS}}


def analyze(data: Row, draws: int = 50000) -> Row:
    circuits = circuit_rows(data)
    math = math_rows(data)
    aliases = {p["right"]: p["left"] for p in data["ties"] if p["confirmed"]}
    all_pairs = {p["right"]: p["left"] for p in data["ties"]}
    return {
        "models": data["models"],
        "circuits": {
            panel: {
                **{k: contrast(rows, k, draws=draws) for k in ("verdict", "strict", "checked")},
                "whole": contrast(rows, "strict", whole=True, draws=draws),
                "tokens": tokens(rows, 4096),
            }
            for panel, rows in circuits.items()
        },
        "calculus": {
            k: {
                "strict": arithmetic(rows, aliases, draws),
                "checked": arithmetic(rows, aliases, draws, checked=True),
                "tokens": tokens(rows, 1600),
                "at_limit": length_breakdown(rows),
                "audit": {n: dict(Counter(r[n]["numerical"] for r in rows)) for n in MODELS},
            }
            for k, rows in math.items()
        },
        "tiers": {t: arithmetic([r for r in math["new"] if r["question"]["tier"] == t], {}, draws) for t in TIERS},
        "matched": matching(math, aliases, draws),
        "sensitivity": {
            "exclude_flagged_edits": arithmetic(
                [r for r in math["affine"] if not r["question"]["collision"]], aliases, draws
            ),
            "pool_four_pairs": {k: arithmetic(math[k], all_pairs, draws) for k in ("unchanged", "affine")},
            "both_pool_four": matching(math, all_pairs, draws)["both"],
        },
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(analyze(load()), indent=2, sort_keys=True) + "\n")
