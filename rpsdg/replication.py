"""Recompute effect sizes, comparisons and sensitivity checks on the saved outcomes.

The independent resampling units are integral identities (three repeats),
triplets of circuit variants, or individual larger circuits. Keep successes
and failures paired. These intervals do not reflect training-seed variance.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from rpsdg.audit_answers import reference
from rpsdg.paired import Trial, compare

DATA = Path(__file__).with_name("artifacts")
MODELS = ("base", "trained")


def validate(panel: str, rows: list[dict]) -> None:
    cap = 1600 if panel == "heldout" else 4096
    for row, (ref, _) in zip(rows, reference(panel), strict=True):
        if set(row) != set(ref).union(MODELS) or any(row[k] != v for k, v in ref.items()):
            raise ValueError("Wrong reference or prompt")
        for name in MODELS:
            item = row[name]
            fields = {"public_ok", "public_strict"}
            other = {"n_tokens"}
            if row["topology"]:
                fields.update(["independent", "fully_consistent"])
                if item["fully_consistent"] and not item["independent"]:
                    raise ValueError("Heading check cannot rescue an invalid proof")
                if item["independent"] and not item["public_ok"]:
                    raise ValueError("Wrong verdict")
            else:
                other.add("numerical")
                if item["public_ok"] != item["public_strict"] or item["numerical"] not in {
                    "corroborated",
                    "conflict",
                    "unparsed",
                    "failed",
                    "insufficient",
                }:
                    raise ValueError("Unrecognized integral score")
            if set(item) != fields | other or any(type(item[k]) is not bool for k in fields):
                raise ValueError("Invalid binary scores")
            if item["public_strict"] and not item["public_ok"]:
                raise ValueError("Strict pass with incorrect answer")
            if type(item["n_tokens"]) is not int or not 0 <= item["n_tokens"] <= cap:
                raise ValueError("Invalid token count")


def verified(panel: str) -> list[dict]:
    if panel not in {"heldout", "long"}:
        raise ValueError("No release record")
    content = (DATA / (panel + ".json")).read_bytes()
    expected = json.loads((DATA / "replication.json").read_text())["rows"][panel]
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError("Evidence checksum mismatch")
    rows = json.loads(content)
    validate(panel, rows)
    return rows


def flags(data: dict) -> dict:
    return {
        "verdict": data["public_ok"],
        "strict": data["public_strict"],
        # Positive sensitivity test. Do not promote rejected candidates
        # that happen to succeed at finitely many test points.
        "checked": data.get("independent", data["public_strict"] and data.get("numerical") == "corroborated"),
    }


def contrast(rows: list[dict], key: str, aliases: dict | None = None, whole=False, draws=50000) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        item = row["problem"]
        if row["topology"]:
            group = row["topology"]
            stratum = row["seed"]
        elif aliases is not None:
            group = aliases.get(item, item)
            stratum = "calculus"
        else:
            group = item
            stratum = row["kind"]
        unit = (row["split"], group)
        grouped[unit].append((stratum, *(flags(row[name])[key] for name in MODELS)))
    trials = []
    for unit, block in sorted(grouped.items()):
        if whole:
            if len(block) != 3 or len({r[0] for r in block}) != 1:
                raise ValueError("Not a matched triplet")
            trials.append(Trial(unit, all(x[1] for x in block), all(x[2] for x in block), (unit[0], block[0][0])))
        else:
            trials.extend(Trial(unit, a, b, (unit[0], stratum)) for stratum, a, b in block)
    return compare(trials, draws=draws)


def analyze(rows, cap, draws=50000):
    def summary(block: list[dict]):
        counts = {key: contrast(block, key, draws=draws) for key in ("strict", "verdict", "checked")}
        counts["budget"] = {}
        for name in MODELS:
            n = [r[name]["n_tokens"] for r in block]
            counts["budget"][name] = {"tokens": sum(n), "reached_cap": n.count(cap)}
        if all(x["triplet"] is not None for x in block):
            for key in ("strict", "verdict"):
                counts["whole_" + key] = contrast(block, key, whole=True, draws=draws)
        if all(x["topology"] for x in block):
            counts["consistent"] = {a: sum(r[a]["fully_consistent"] for r in block) for a in MODELS}
        return counts

    report = {}
    for split in sorted({x["split"] for x in rows}):
        report[split] = summary([r for r in rows if r["split"] == split])
    if cap == 1600:
        report["headline"] = summary(rows)
        structure = json.loads((DATA / "structure.json").read_text())
        confirmed = {r["right"]: r["left"] for r in structure["within"] if r["confirmed"]}
        ignored = set(structure["matches"]["shape"])
        clean = [x for x in rows if x["topology"] not in ignored]
        report["merge_proportional"] = contrast(rows, "strict", aliases=confirmed, draws=draws)
        report["drop_later_alias"] = contrast(
            [x for x in rows if x["problem"] not in confirmed], "strict", draws=draws
        )
        report["unseen_shapes"] = contrast([x for x in clean if x["topology"]], "strict", draws=draws)
        report["combined_sensitivity"] = contrast(
            [x for x in clean if x["problem"] not in confirmed], "checked", draws=draws
        )
        report["accepted_integrals"] = {
            a: dict(Counter(x[a]["numerical"] for x in rows if not x["topology"] and x[a]["public_strict"]))
            for a in MODELS
        }
    report["per_seed"] = {
        s: {name: sum(x[name]["public_strict"] for x in rows if x["seed"] == s) for name in MODELS}
        for s in sorted({x["seed"] for x in rows})
    }
    return report


def main():
    results = {p: analyze(verified(p), cap) for p, cap in [("heldout", 1600), ("long", 4096)]}
    sys.stdout.write(json.dumps(results, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
