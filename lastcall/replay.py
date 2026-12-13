"""Change only the prior value of a field, leaving the customer's request intact."""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict, replace
from pathlib import Path

from lastcall.corpus import frame, source, values
from lastcall.task import Case, fingerprint, load, normalize, save


def evidence(folder: Path, archives: list[Path], cases: list[Case]) -> dict[str, dict[str, str]]:
    needed = {c.uid: c for c in cases if c.changed}
    result = {}
    for name, raw in source(folder, archives, 5):
        if "/dialogues_" not in name:
            continue
        split = name.split("/")[0]
        for dialogue in json.loads(raw):
            for i, turn in enumerate(dialogue["turns"]):
                key = f"{split}/{dialogue['dialogue_id']}/{i}"
                item = needed.get(key)
                if item is None:
                    continue
                record = frame(turn, item.service)
                if record is None or item.reply != turn["utterance"]:
                    raise ValueError("Bad reference")
                update = values(record, "INFORM")
                if tuple(sorted(update)) != item.changed:
                    raise ValueError("Not the observed correction")
                result[key] = update
    if set(result) != needed.keys():
        raise ValueError("Missing user turn")
    return result


def appears(text: str, value: str) -> bool:
    target = normalize(value)
    return bool(target) and f" {target} " in f" {normalize(text)} "


def contrasts(case: Case, update: dict[str, str]) -> list[tuple[str, Case]]:
    if set(update) != set(case.changed):
        raise ValueError("Intervention must address only the indicated fields")
    result = []
    for i, f in enumerate(case.fields):
        if f.key not in update:
            continue
        value = update[f.key]
        if not appears(case.reply, value) or appears(case.reply, f.value):
            continue
        # Keep the two inputs distinct. Avoid collisions with another prior field.
        if any(normalize(x.value) == normalize(value) for x in case.fields):
            continue
        if normalize(value) in {"true", "false", "none", "dontcare"}:
            continue
        fields = list(case.fields)
        fields[i] = replace(f, value=value)
        after = replace(
            case,
            uid=case.uid + "~" + f.key,
            fields=tuple(fields),
            changed=tuple(k for k in case.changed if k != f.key),
        )
        after.check()
        result.append((f.key, after))
    return result


def matched_train(cases: list[Case], updates: dict[str, dict[str, str]], seed: int = 24211) -> tuple[list[dict], dict]:
    original = [(item, key) for item in cases for key in item.keys]
    pairs = [(v, k) for item in cases if item.changed for k, v in contrasts(item, updates[item.uid])]
    # Keep every positive and approval. Keep at least one negative in every
    # original edit that has an unchanged field. Swap the other negative rows.
    optional = []
    for case in cases:
        if not case.changed:
            continue
        eligible = [k for k in case.keys if k not in case.changed]
        eligible.sort(key=lambda k: fingerprint([297, case.uid, k]))
        optional.extend((case.uid, k) for k in eligible[1:])
    if len(optional) < len(pairs):
        raise ValueError("Too few replaceable training negatives")
    random.Random(seed + 1).shuffle(optional)
    removed = set(optional[: len(pairs)])
    kept = [(c, k) for c, k in original if (c.uid, k) not in removed]
    rows = [c.train(k) for c, k in kept + pairs]
    random.Random(seed).shuffle(rows)
    if len(rows) != len(original) or len(set(map(fingerprint, rows))) != len(rows):
        raise ValueError("Budget or uniqueness violation")
    return rows, {
        "pairs": len(pairs),
        "retained": len(kept),
        "original": len(original),
        "yes": sum(len(c.changed) for c in cases),
        "replacement_digest": fingerprint(sorted(removed)),
    }


def challenge(cases: list[Case], updates: dict[str, dict[str, str]]) -> list[Case]:
    items = []
    for c in cases:
        if not c.changed:
            continue
        opts = contrasts(c, updates[c.uid])
        if not opts:
            continue
        _, contrast = min(opts, key=lambda x: fingerprint([421, x[1].uid]))
        items.extend((c, contrast))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sets", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("/tmp/lastcall/source"))
    parser.add_argument("--archive", type=Path, nargs="*", default=[])
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    train = load(args.sets / "train.jsonl")
    test = [] if args.train_only else load(args.sets / "test.jsonl")
    updates = evidence(args.cache, args.archive, train + test)
    rows, report = matched_train(train, updates)
    report["sha256"] = save(rows, args.sets / "matched.jsonl")
    if test:
        challenge_items = challenge(test, updates)
        report["eval_pairs"] = len(challenge_items) // 2
        report["eval_sha256"] = save((asdict(c) for c in challenge_items), args.sets / "contrast.jsonl")
    sys.stdout.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
