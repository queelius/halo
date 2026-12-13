"""Passage and claim pairs, pinned reader metadata and validated probabilities."""

from __future__ import annotations

import hashlib
import json
from math import isfinite
from pathlib import Path

from groundcheck.references import passages


def stamp(text: str, claim: str) -> str:
    blob = json.dumps([text, claim], ensure_ascii=False).encode()
    return hashlib.sha256(blob).hexdigest()


def pairs(tasks: dict) -> dict[str, tuple[str, str]]:
    payload = {}
    for panel in tasks.values():
        for x in panel:
            for premise in [""] + [p.quote for p in passages(x.docs)]:
                key = stamp(premise, x.claim)
                if payload.setdefault(key, (premise, x.claim)) != (premise, x.claim):
                    raise ValueError("Pair collision")
    return payload


LABELS = {
    "entailment": "SUPPORTED",
    "contradiction": "CONTRADICTED",
    "neutral": "UNVERIFIABLE",
}
NAMES = tuple(LABELS.values())
SCORES = dict[str, float]
TABLE = dict[str, SCORES]


def encoder_outputs(root: Path, datasets: dict) -> dict[str, TABLE]:
    specs = json.loads(Path(__file__).with_name("nli_refs.json").read_text())
    payload = pairs(datasets)
    data = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    expected = hashlib.sha256(data).hexdigest()
    if (root / "pairs.json").read_bytes() != data:
        raise ValueError("Different raw reader prompts")
    found = {}
    hardware = None
    for tag, spec in specs.items():
        obj = json.loads((root / "readers" / (tag + ".json")).read_text())
        output = obj["outputs"]
        if hardware is None:
            hardware = obj["meta"]
        if (
            hardware != obj["meta"]
            or hardware["sha256"] != expected
            or obj["reference"] != spec
            or payload.keys() != output.keys()
            or not 0 < obj["max_length"] <= 512
        ):
            raise ValueError("Reader identity or coverage mismatch")
        if any(
            row.keys() != LABELS.keys()
            or abs(sum(row.values()) - 1) > 1e-5
            or any(not (isfinite(x) and 0 <= x <= 1) for x in row.values())
            for row in output.values()
        ):
            raise ValueError("Invalid probabilities")
        found[tag] = {k: {LABELS[x]: v for x, v in row.items()} for k, row in output.items()}
    return found
