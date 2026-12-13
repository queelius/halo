"""Recover a customer's edit scope from three independent records in a public dialogue.

Inputs precede the re-confirmation. Later evidence checks the labels only.
SGD and SGD-X are CC BY-SA 4.0. See the data notes for credits and changes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import tarfile
import urllib.request
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

from lastcall.task import Case, Field, fingerprint, normalize, save

PIN = "e852981ae34990f4358979625854259302feaa78"
RAW = "https://raw.githubusercontent.com/google-research-datasets/dstc8-schema-guided-dialogue/" + PIN + "/"
PINS = json.loads(Path(__file__).with_name("sgd.json").read_bytes())
SPLITS = ("train", "dev", "test")
Schema = dict[str, dict[str, tuple[str, str, str]]]
Json = dict[str, Any]


def check_blob(name: str, raw: bytes) -> None:
    if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != PINS[name]:
        raise ValueError(f"Wrong upstream revision for {name}")


def source(folder: Path, archives: list[Path], variant: int) -> Iterator[tuple[str, bytes]]:
    wanted = {p for p in PINS if not p.startswith("sgd_x/") or p.startswith(f"sgd_x/data/v{variant}/")}
    for file in archives:
        with tarfile.open(file, "r|*") as ar:
            for part in ar:
                if part.name not in wanted:
                    continue
                handle = ar.extractfile(part)
                if handle is None:
                    raise ValueError("Missing blob")
                raw = handle.read()
                check_blob(part.name, raw)
                wanted.remove(part.name)
                yield part.name, raw
    for name in sorted(wanted):
        file = folder / name
        if file.is_file():
            raw = file.read_bytes()
        else:
            with urllib.request.urlopen(RAW + name, timeout=90) as response:
                raw = response.read()
            check_blob(name, raw)
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(raw)
        check_blob(name, raw)
        yield name, raw


def schema_fields(original: list[Json], alternative: list[Json], variant: int) -> Schema:
    # SGD-X keeps the same service and field ordering as the canonical schema.
    schemas = {}
    for service, alt in zip(original, alternative, strict=True):
        label = service["service_name"]
        if label + str(variant) != alt["service_name"]:
            raise ValueError("Mismatched service order")
        schemas[label] = {
            slot["name"]: (slot["description"], other["name"], other["description"])
            for slot, other in zip(service["slots"], alt["slots"], strict=True)
        }
    return schemas


def frame(turn: Json, svc: str) -> Json | None:
    options = [f for f in turn["frames"] if f["service"] == svc]
    return options[0] if len(options) == 1 else None


def values(record: Json, action: str) -> dict[str, str]:
    entries = [a for a in record["actions"] if a["act"] == action]
    out = {a["slot"]: a["values"][0] for a in entries if len(a["values"]) == 1}
    if len(entries) != len(out):
        return {}
    return out


def polarity(record: Json) -> str:
    labels = {a["act"] for a in record["actions"]} & {"AFFIRM", "NEGATE"}
    return next(iter(labels)) if len(labels) == 1 else ""


def change(before: dict[str, list[str]], after: dict[str, list[str]]) -> set[str]:
    return {key for key, old in before.items() if key in after and set(old).isdisjoint(after[key])}


def extract(dialogue: Json, split: str, stats: Counter) -> Iterator[Json]:
    q = dialogue["turns"]
    for i in range(2, len(q), 2):
        user = q[i]
        if (q[i - 2]["speaker"], q[i - 1]["speaker"], user["speaker"]) != ("USER", "SYSTEM", "USER"):
            raise ValueError("Expected alternating turns")
        for proposal in q[i - 1]["frames"]:
            record = values(proposal, "CONFIRM")
            if len(record) < 2:
                continue
            svc = proposal["service"]
            prev = frame(q[i - 2], svc)
            reply = frame(user, svc)
            if not prev or not reply:
                continue
            decision = polarity(reply)
            if not decision:
                continue
            stats[decision] += 1
            prior = prev["state"]["slot_values"]
            current = reply["state"]["slot_values"]
            keys = set(record)
            changed = change(prior, current)
            complete = keys <= prior.keys() and keys <= current.keys()
            informed = set(values(reply, "INFORM"))
            if decision == "NEGATE":
                if i + 2 >= len(q):
                    continue
                again = frame(q[i + 1], svc)
                acceptance = frame(q[i + 2], svc)
                if not again or not acceptance or polarity(acceptance) != "AFFIRM":
                    continue
                new = values(again, "CONFIRM")
                reconfirmed = {k for k, v in new.items() if record.get(k) != v}
                if not informed or not informed < keys or informed != reconfirmed:
                    continue
                stats["explicit"] += 1
                if not complete or informed != changed:
                    continue
            else:
                if informed or any(a["act"] == "INFORM" for a in reply["actions"]):
                    continue
                if not complete or changed or set(prior) != set(current):
                    continue
            stats["edit" if changed else "approval"] += 1
            yield {
                "uid": f"{split}/{dialogue['dialogue_id']}/{i}",
                "service": svc,
                "reply": user["utterance"],
                "record": record,
                "changed": tuple(sorted(changed)),
            }


def make_case(row: Json, schemas: Schema, source: str = "sgd") -> Case:
    service = row["service"]
    record = row["record"]
    # Key order must be independent of the act list and the changed fields.
    keys = sorted(record, key=lambda key: fingerprint([337, row["uid"], key]))
    fields = tuple(Field(k, record[k], *schemas[service][k]) for k in keys)
    item = Case(row["uid"], service, row["reply"], fields, row["changed"], source)
    item.check()
    return item


def gather(folder: Path, archives: list[Path], variant: int = 5) -> tuple[dict[str, list[Case]], dict]:
    if variant not in range(1, 6):
        raise ValueError("Choose SGD-X v1 through v5")
    schemas = {}
    rows: dict[str, list[dict]] = {k: [] for k in SPLITS}
    stats = {k: Counter() for k in SPLITS}
    for name, raw in source(folder, archives, variant):
        if name.endswith("schema.json"):
            schemas[name] = json.loads(raw)
        else:
            split = name.split("/")[0]
            for d in json.loads(raw):
                rows[split].extend(extract(d, split, stats[split]))
    result = {}
    for split in SPLITS:
        fields = schema_fields(
            schemas[f"{split}/schema.json"], schemas[f"sgd_x/data/v{variant}/{split}/schema.json"], variant
        )
        result[split] = sorted((make_case(r, fields) for r in rows[split]), key=lambda item: item.uid)
        if len({r.uid for r in result[split]}) != len(result[split]):
            raise ValueError("Duplicate turn")
    return result, stats


def scrub(cases: list[Case], blocked: set[str]) -> list[Case]:
    # The public split has many repeated acknowledgments. Give every normalized
    # reply to one partition only. Keep a single training example per duplicate.
    seen = set(blocked)
    result = []
    for case in cases:
        key = normalize(case.reply)
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(case)
    return result


def partition(corpus: dict[str, list[Case]]) -> dict[str, list[Case]]:
    result = {}
    blocked: set[str] = set()
    for split in reversed(SPLITS):
        items = corpus[split]
        edits = scrub([r for r in items if r.changed], blocked)
        approvals = scrub([r for r in items if not r.changed], blocked | {normalize(r.reply) for r in edits})
        approvals.sort(key=lambda c: fingerprint([891, c.uid]))
        # Limit no-edit controls at training time to avoid an all-keep optimum.
        cap = (len(edits) + 3) // 4 if split == "train" else len(edits)
        result[split] = edits + approvals[:cap]
        blocked.update(normalize(r.reply) for r in result[split])
    return result


def train_rows(cases: list[Case], seed: int = 24211) -> list[dict]:
    rows = [c.train(k) for c in cases for k in c.keys]
    random.Random(seed).shuffle(rows)
    return rows


def run(output: Path, cache: Path, archives: list[Path], variant: int = 5) -> dict:
    corpus, stats = gather(cache, archives, variant)
    dataset = partition(corpus)
    info = {}
    for split in SPLITS:
        cases = dataset[split]
        info[split] = {
            "eligibility": stats[split],
            "total": len(cases),
            "edits": sum(bool(c.changed) for c in cases),
            "fields": sum(len(c.fields) for c in cases),
            "changed": sum(len(c.changed) for c in cases),
            "sha256": save((asdict(c) for c in cases), output / (split + ".jsonl")),
        }
    rows = train_rows(dataset["train"])
    info["sft"] = {"n": len(rows), "sha256": save(rows, output / "sft.jsonl")}
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("/tmp/lastcall/source"))
    parser.add_argument("--archive", type=Path, nargs="*", default=[])
    parser.add_argument("--variant", type=int, default=5)
    a = parser.parse_args()
    sys.stdout.write(json.dumps(run(a.out, a.cache, a.archive, a.variant), indent=2) + "\n")


if __name__ == "__main__":
    main()
