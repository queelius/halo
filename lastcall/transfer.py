"""Independent transfer panel. MultiWOZ 2.2 transitions, without the SGD confirmation filter."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from lastcall.corpus import change, make_case, scrub
from lastcall.task import Case, load, normalize, save

REVISION = "fe0c8e65cfcd8462bd33c86e35f21addc84ca82b"
URL = f"https://raw.githubusercontent.com/budzianowski/multiwoz/{REVISION}/data/MultiWOZ_2.2/"
FILES = {
    "dev/dialogues_001.json": "e7ddb563e4da5766ea820cc826dead77e7ca219c19b761e218d62d9c999a252e",
    "dev/dialogues_002.json": "ede6a2c17fd6c5846214b8cabc1ef8f7cc8be01cfbacaa162bcafec9e87724e9",
    "schema.json": "ae9e2390f38fb967af64623c2f4f7e0c636fb377ad523b582a03161d3ddbdf68",
    "test/dialogues_001.json": "d6f43876cf130fdb2dfa8f96bc056b0995354137f02122e004925d01264ed386",
    "test/dialogues_002.json": "89af95d8f596a448e733d59b31be78f1dd1632eddd99d5cb298a3fcb1ac9d185",
}


def get(folder: Path, key: str) -> list[dict]:
    path = folder / Path(key).name
    if path.is_file():
        raw = path.read_bytes()
    else:
        with urllib.request.urlopen(URL + key, timeout=65) as stream:
            raw = stream.read()
    if hashlib.sha256(raw).hexdigest() != FILES[key]:
        raise ValueError("Wrong MultiWOZ file")
    folder.mkdir(exist_ok=True, parents=True)
    if not path.is_file():
        path.write_bytes(raw)
    return json.loads(raw)


def extract(dialogue: dict) -> list[dict]:
    q = dialogue["turns"]
    result = []
    for i in range(2, len(q), 2):
        if q[i]["speaker"] != "USER" or q[i - 2]["speaker"] != "USER":
            raise ValueError("Expected alternating roles")
        previous = {f["service"]: f["state"]["slot_values"] for f in q[i - 2]["frames"]}
        for f in q[i]["frames"]:
            service = f["service"]
            old = previous.get(service, {})
            post = f["state"]["slot_values"]
            if len(old) < 2 or set(old) != set(post):
                continue
            edits = change(old, post)
            if not edits or not edits < old.keys():
                continue
            # The previous state may list aliases. Only expose its first value.
            result.append(
                {
                    "uid": f"mw/{dialogue['dialogue_id']}/{i}-{service}",
                    "service": service,
                    "reply": q[i]["utterance"],
                    "record": {k: v[0] for k, v in old.items()},
                    "changed": tuple(sorted(edits)),
                }
            )
    return result


def build(folder: Path, train: list[Case], *, split: str = "test") -> list[Case]:
    if split not in ("dev", "test"):
        raise ValueError("Unexpected split")
    schema = {
        s["service_name"]: {f["name"]: (f["description"], f["name"], f["description"]) for f in s["slots"]}
        for s in get(folder, "schema.json")
    }
    cases = [
        make_case(r, schema, "multiwoz")
        for k in FILES
        if k.startswith(split + "/")
        for dialogue in get(folder, k)
        for r in extract(dialogue)
    ]
    if split == "dev":
        cases = [replace(c, uid="mw-dev/" + c.uid.split("/", 1)[1]) for c in cases]
    return scrub(cases, {normalize(c.reply) for c in train})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("/tmp/lastcall/mw"))
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--exclude", type=Path)
    args = parser.parse_args()
    blocked = load(args.train)
    if args.split == "dev":
        if not args.exclude:
            parser.error("Provide --exclude with the earlier transfer file")
        blocked += load(args.exclude)
    cases = build(args.cache / args.split, blocked, split=args.split)
    info = {
        "n": len(cases),
        "fields": sum(len(c.keys) for c in cases),
        "services": Counter(c.service for c in cases),
        "sha256": save((asdict(c) for c in cases), args.out),
    }
    sys.stdout.write(json.dumps(info) + "\n")


if __name__ == "__main__":
    main()
