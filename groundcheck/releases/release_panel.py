"""Construct matched probes on actual signature edits. No model code needed."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

from groundcheck import SYSTEM_SOLVER, GroundCheckItem, load_jsonl, verify_prediction
from groundcheck.references import passages
from groundcheck.schema import save_jsonl
from groundcheck.scripts.overlap import nearest, training_claim

from .readers import pairs


def digest(*obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@dataclass(frozen=True)
class Fact:
    module: str
    name: str
    arg: str
    a: str
    b: str

    @property
    def target(self) -> str:
        return self.module + "." + self.name

    @property
    def changed(self) -> bool:
        if self.a == self.b:
            return False
        try:
            return Decimal(self.a) != Decimal(self.b)
        except InvalidOperation:
            return True

    @classmethod
    def read(cls, row: dict) -> Fact:
        module = row["file"].removeprefix("lib/").removesuffix(".py").replace("/", ".")
        return cls(
            module,
            row["qualname"],
            row["argument"],
            row["a"]["value"],
            row["b"]["value"],
        )


@dataclass(frozen=True)
class Source:
    project: str
    releases: tuple[str, str]
    style: int

    def line(self, f: Fact, current: bool, index: int) -> str:
        role = "active" if current else "archived"
        release = self.releases[index]
        v = (f.a, f.b)[index]
        tag = f"{self.project} {release}"
        return (
            f"The {role} build of {tag} declares the default for parameter {f.arg} in {f.target} as {v}",
            f"In the {role} release ({tag}), {f.target} gives argument {f.arg} a default of {v}",
            f"Under the {role} configuration, {tag} lists {f.arg} in {f.target} with default value {v}",
        )[self.style]

    def sentence(self, f: Fact, current: bool, index: int) -> str:
        main = self.line(f, current, index)
        tail = (
            " according to the Python function declaration.",
            " in the source distribution.",
            " in the Python signature.",
        )[self.style]
        if len(self.line(f, True, index) + tail) < 161:
            tail = " in the Python declaration recorded in this source distribution."
        if len(self.line(f, True, index) + tail) < 161:
            tail = " in the Python declaration recorded in the source distribution for this release of the package."
        if len(self.line(f, False, index) + tail) > 255:
            tail = " in the source."
        out = main + tail
        if not 161 <= len(out) <= 255 or ". " in out:
            raise ValueError(f"Cannot isolate statement {len(out)} {main}")
        return out

    def claim(self, f: Fact, index: int) -> str:
        v = (f.a, f.b)[index]
        return (
            f"In the active build of {self.project}, parameter {f.arg} of {f.target} has a declared default of {v}.",
            f"The signature for {f.target} in the active {self.project} release sets {f.arg} to {v} by default.",
            f"For the active {self.project} configuration, {v} is the declared default for {f.target}'s argument {f.arg}.",
        )[self.style]


@dataclass(frozen=True)
class Case:
    family: str
    archive: str
    source: Source
    target: Fact
    claimed_index: int
    active_index: int
    item: GroundCheckItem

    def overview(self) -> dict:
        ans = asdict(self)
        ans["id"] = ans.pop("item")["problem_id"]
        return ans


def can_use(source: Source, fact: Fact) -> bool:
    try:
        for index in range(2):
            for current in (True, False):
                source.sentence(fact, current, index)
    except ValueError:
        return False
    return True


def make(source: Source, facts: list[Fact], f: Fact, claimed: int, omitted: int, first: int) -> list[Case]:
    family = digest("release-22", source.project, f.target)[:20]
    candidates = (g for g in facts if g.target != f.target and f.target not in g.target and g.target not in f.target)

    def near(g: Fact) -> tuple:
        score = 2 * (g.arg == f.arg) + (g.module == f.module)
        return -score, digest(family, g.target, g.arg)

    distractors = []
    seen = set()
    for g in sorted(candidates, key=near):
        if g.target not in seen and can_use(source, g):
            distractors.append(g)
            seen.add(g.target)
            if len(distractors) == 6:
                break
    if len(distractors) != 6:
        raise ValueError("Need six distinct distractors")
    claim = source.claim(f, claimed)
    order = (first, 1 - first)
    result = []
    for archive in ("competing", "control"):
        for label, active in [
            ("SUPPORTED", claimed),
            ("CONTRADICTED", 1 - claimed),
            ("UNVERIFIABLE", omitted),
        ]:
            skip = label == "UNVERIFIABLE"
            docs = {}
            for doc, idx in enumerate(order, 1):
                rows = distractors[3 * idx : 3 * idx + 3]
                include = (not skip) if idx == active else (archive == "competing")
                if include:
                    rows[0] = f
                permutation = sorted(range(3), key=lambda i: digest("order", family, idx, i))
                docs[f"DOC {doc}"] = "\n".join(source.sentence(rows[i], idx == active, idx) for i in permutation)
            active_doc = f"DOC {order.index(active) + 1}"
            quote = "" if skip else source.line(f, True, active)
            key = digest("question", docs, claim)[:26]
            actual = (f.a, f.b)[active]
            item = GroundCheckItem(
                problem_id=key,
                host=source.project,
                url="",
                split="release_" + archive,
                claim=claim,
                docs=docs,
                verdict=label,
                regime="adversarial_unverifiable" if skip else "multi_doc_temporal_supersede",
                gold_doc_id="" if skip else active_doc,
                gold_quote=quote,
                gold_anchors=[] if skip else [f.target, f.arg, actual],
                claimed_value=(f.a, f.b)[claimed] if label == "CONTRADICTED" else "",
                doc_value=actual if label == "CONTRADICTED" else "",
                unverifiable_target=f.target + " " + f.arg if skip else "",
            )
            result.append(Case(family, archive, source, f, claimed, active, item))
    return result


def check(cases: list[Case]) -> None:
    """Derive labels from displayed roles and literals, with no row-position assumptions."""
    ids = set()
    by_family = defaultdict(list)
    for c in cases:
        x = c.item
        if x.problem_id in ids or x.host != c.source.project or len(x.docs) != 2:
            raise ValueError("Duplicate or invalid case")
        by_family[c.family].append(c)
        ids.add(x.problem_id)
        options = passages(x.docs)
        if len(options) != 6:
            raise ValueError("Inconsistent segmentation")
        found = {}
        for did, doc in x.docs.items():
            rows = doc.splitlines()
            if len(rows) != 3 or [p.quote for p in options if p.doc_id == did] != rows:
                raise ValueError("Inconsistent source")
            roles = {re.search(r"\b(active|archived)\b", s)[1] for s in rows}
            if len(roles) != 1:
                raise ValueError("Mixed build status")
            role = roles.pop()
            target = [row for row in rows if c.target.target in row]
            if len(target) > 1 or role in found:
                raise ValueError("Ambiguous record")
            found[role] = None
            if target:
                row = target[0]
                matched = re.search(
                    r"(?: as | a default of | default value )('[^']+'|\S+?) (?:in |according to )",
                    row,
                )
                v = matched[1]
                if c.target.arg not in row or v not in (c.target.a, c.target.b):
                    raise ValueError("Unknown source value")
                is_b = int(v == c.target.b)
                if " " + c.source.releases[is_b] not in row:
                    raise ValueError("Value inconsistent with version")
                found[role] = v
                if role == "active" and (
                    did != x.gold_doc_id or not row.startswith(x.gold_quote) or not x.gold_quote.endswith(" " + v)
                ):
                    raise ValueError("Incorrect evidence key")
        value = found["active"]
        if (found["archived"] is None) != (c.archive == "control"):
            raise ValueError("Missing archive intervention")
        if value is not None and value == found["archived"]:
            raise ValueError("Trivial contrast")
        wanted = (c.target.a, c.target.b)[c.claimed_index]
        label = "UNVERIFIABLE" if value is None else ("SUPPORTED" if value == wanted else "CONTRADICTED")
        if x.verdict != label or x.claim != c.source.claim(c.target, c.claimed_index):
            raise ValueError("Label disagreement")
        ideal = json.dumps(
            {
                "verdict": label,
                "answer": "ok",
                "conflict_detail": x.doc_value,
                "evidence": [] if value is None else [{"doc_id": x.gold_doc_id, "quote": x.gold_quote}],
            }
        )
        if not verify_prediction(ideal, x).strict_grounded_ok:
            raise ValueError("Gold cannot pass verifier")
    for group in by_family.values():
        if len({c.item.claim for c in group}) != 1 or len(group) != 6:
            raise ValueError("Expected one claim for six unique views")
        for arm in ("competing", "control"):
            triples = {c.item.verdict: c.item for c in group if c.archive == arm}
            a, b, u = (triples[t] for t in ("SUPPORTED", "CONTRADICTED", "UNVERIFIABLE"))

            def mask(doc: str) -> str:
                return re.sub(r"\b(active|archived)\b", "BUILD", doc)

            edits = [
                sum(mask(s) != mask(t) for s, t in zip(a.docs[k].splitlines(), b.docs[k].splitlines(), strict=True))
                for k in a.docs
            ]
            expected = 0 if arm == "competing" else 1
            if a.gold_doc_id == b.gold_doc_id or edits != [expected, expected]:
                raise ValueError("Reversal changed other details")

            def diff(x: GroundCheckItem, y: GroundCheckItem) -> int:
                return sum(
                    i != j
                    for doc in x.docs
                    for i, j in zip(x.docs[doc].splitlines(), y.docs[doc].splitlines(), strict=True)
                )

            if min(diff(a, u), diff(b, u)) != 1:
                raise ValueError("Missing probe differs outside decisive row")
        for label in ("SUPPORTED", "CONTRADICTED", "UNVERIFIABLE"):
            views = [c.item for c in group if c.item.verdict == label]
            if len(views) != 2 or diff(*views) != 1:
                raise ValueError("Archive contrast changed multiple rows")


def build(data: list[dict]) -> list[Case]:
    outputs = []
    for project in data:
        p = project["project"]
        releases = tuple(r["release"] for r in project["releases"])
        if len(releases) != 2 or len(set(releases)) != 2:
            raise ValueError("Expected a pair")
        facts = list(map(Fact.read, project["facts"]))
        changes = defaultdict(list)
        for f in facts:
            if f.changed:
                changes[f.target].append(f)
        by_target = sorted(changes, key=lambda x: digest("sample", x))
        first = set(sorted(by_target, key=lambda x: digest("doc", x))[: len(by_target) // 2])
        omitted = set(sorted(by_target, key=lambda x: digest("omit", x))[: len(by_target) // 2])
        styles = sorted(by_target, key=lambda x: digest("style", x))
        for i, name in enumerate(by_target):
            source = Source(p, releases, styles.index(name) % 3)
            f = min(changes[name], key=lambda x: digest("param", x.arg))
            outputs.extend(make(source, facts, f, i % 2, int(name in omitted), int(name in first)))
    check(outputs)
    return sorted(outputs, key=lambda c: c.item.problem_id)


def blank(c: Case) -> dict:
    return {"id": c.item.problem_id, "claim": c.item.claim, "docs": c.item.docs}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--data", type=Path, required=True)
    args = ap.parse_args()
    root = args.root
    tasks = build(json.loads((root / "defaults.json").read_text()))
    rows = [c.item for c in tasks]
    train = [
        training_claim(row["messages"][1]["content"])
        for row in load_jsonl(args.data / "sft_groundcheck_arm1_thinktag.jsonl")
        if row["messages"][0]["content"] == SYSTEM_SOLVER
    ]
    if len(train) != 656:
        raise ValueError("Changed training subset")
    prompts = [blank(c) for c in tasks]
    inputs = json.dumps(prompts, ensure_ascii=False).encode()
    readings = pairs({"release": rows})
    payload = json.dumps(readings, sort_keys=True, ensure_ascii=False).encode()
    report = {
        "projects": Counter(
            c.source.project for c in tasks if c.archive == "control" and c.item.verdict == "SUPPORTED"
        ),
        "modules": len({c.target.module for c in tasks}),
        "n": len(tasks),
        "families": len({c.family for c in tasks}),
        "styles": Counter(c.source.style for c in tasks),
        "overlap": {
            "claims": nearest([x[0] for x in train], sorted({x.claim for x in rows}), 5),
            "docs": nearest(
                [d for x in train for d in x[1].values()],
                sorted({d for x in rows for d in x.docs.values()}),
                10,
            ),
        },
        "sha256": hashlib.sha256(inputs).hexdigest(),
        "pairs_sha256": hashlib.sha256(payload).hexdigest(),
        "pairs": len(readings),
    }
    if any(o["all_ngrams_reused"] for o in report["overlap"].values()):
        raise ValueError("Reused training text")
    print(json.dumps(report))  # noqa: T201
    files = {
        "prompts.json": inputs,
        "pairs.json": payload,
        "panel.json": (json.dumps(report, indent=2) + "\n").encode(),
    }
    for name, raw in files.items():
        dst = root / name
        if dst.exists() and dst.read_bytes() != raw:
            raise ValueError("Panel changed")
        dst.write_bytes(raw)
    save_jsonl(root / "metadata.jsonl", [c.overview() for c in tasks])
    save_jsonl(root / "answers.jsonl", [asdict(x) for x in rows])


if __name__ == "__main__":
    main()
