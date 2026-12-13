"""Paired analysis for the held-out signature panel. Inference is label blind."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from groundcheck import (
    VERDICTS,
    GroundCheckItem,
    load_jsonl,
    parse_json_obj,
    verify_prediction,
)
from groundcheck.cascade import repair, valid_citations
from groundcheck.references import passages, render
from groundcheck.routing import route
from groundcheck.schema import normalize_ws
from groundcheck.scripts.paired import Trial, compare

from .readers import TABLE, encoder_outputs, stamp
from .release_panel import Case, blank, build
from .release_run import EXPECTED, references

MODES = ("direct", "id_only", "local", "selector", "routed")
MODELS = ("base", "trained")


@dataclass(frozen=True)
class Reply:
    content: str
    calls: int
    extra: bool
    tokens: int
    compared: int
    changed: bool


@dataclass(frozen=True)
class Grade:
    verdict: bool
    verbatim: bool
    sufficient: bool
    loose: bool
    strict: bool
    explicit: bool
    invented: bool
    predicts: str
    changed: bool
    extra: bool
    calls: int
    tokens: int
    compared: int


@dataclass(frozen=True)
class Scored:
    cluster: str
    module: str
    family: str
    style: int
    archive: str
    truth: str
    scores: dict[str, dict[str, Grade]]


def policy(
    claim: str,
    docs: dict[str, str],
    direct: dict,
    ids: dict,
    readers: dict[str, TABLE],
) -> dict[str, Reply]:
    raw = direct["content"]
    other = ids["content"]
    options = passages(docs)
    if (render(ids["raw_content"], options) or "") != other:
        raise ValueError("ID resolution mismatch")
    first = direct["completion_tokens"]
    second = ids["completion_tokens"]
    asks: list[bool] = []
    votes: list[bool] = []
    used: list[bool] = []

    def request() -> str:
        asks.append(True)
        return other

    def consult(quote: str, sentence: str, target: str) -> tuple[float, float]:
        votes.append(True)
        if len(readers) != 2:
            raise ValueError("Routing requires two readers")
        a, b = [table[stamp(quote, sentence)][target] for table in readers.values()]
        return a, b

    def call() -> str:
        used.append(True)
        return other

    composed = repair(raw, docs, request)
    local = route(raw, claim, docs, lambda *_: (1.0, 1.0), lambda: "{}")
    routed = route(raw, claim, docs, consult, call)
    if len(asks) != len(votes):
        raise ValueError("Unexpected passage request")
    extra = bool(used)
    return {
        "direct": Reply(raw, 1, False, first, 0, False),
        "id_only": Reply(other, 1, False, second, 0, False),
        "local": Reply(local, 1, False, first, 0, raw != local),
        "selector": Reply(
            composed,
            1 + len(asks),
            bool(asks),
            first + len(asks) * second,
            0,
            raw != composed,
        ),
        "routed": Reply(
            routed,
            1 + int(extra),
            extra,
            first + int(extra) * second,
            2 * len(votes),
            raw != routed,
        ),
    }


def grade(x: GroundCheckItem, reply: Reply) -> Grade:
    score = verify_prediction(reply.content, x)
    obj = parse_json_obj(reply.content) or {}
    cited = obj.get("evidence")
    valid = isinstance(cited, list) and valid_citations(cited, x.docs)
    if x.verdict == "UNVERIFIABLE":
        complete = loose = score.verdict_ok and score.abstention_ok
        explicit = False
    else:
        explicit = valid and any(
            row["doc_id"].strip() == x.gold_doc_id and normalize_ws(x.gold_quote) in normalize_ws(row["quote"])
            for row in cited
        )
        complete = score.verdict_ok and explicit
        loose = score.verdict_ok and valid and score.anchor_hit_ok and score.required_docs_ok
    return Grade(
        score.verdict_ok,
        score.quote_verbatim_ok,
        complete,
        loose,
        score.strict_grounded_ok,
        explicit,
        score.fabricated_quote,
        score.pred_verdict or "invalid",
        reply.changed,
        reply.extra,
        reply.calls,
        reply.tokens,
        reply.compared,
    )


def outcomes(tasks: list[Case], root: Path) -> list[Scored]:
    questions = [c.item for c in tasks]
    readers = encoder_outputs(root, {"release": questions})
    source = root / "results"
    meta = json.loads((source / "meta.json").read_text())
    models = references()
    if meta["prompt_sha256"] != EXPECTED or meta["workers"] != 16 or not meta["token_hash"]:
        raise ValueError("Missing settings")
    raw = {}
    for side in MODELS:
        info = meta["models"][side]
        if info["model"] != models[side]["repo"] or info["info"]["rev"] != models[side]["revision"]:
            raise ValueError("Changed frozen model")
        for kind in ("direct", "references"):
            path = source / f"{side}_{kind}.jsonl"
            if sha256(path.read_bytes()).hexdigest() != info[kind]["sha256"]:
                raise ValueError("Changed responses")
            rows = load_jsonl(path)
            if [r["id"] for r in rows] != [x.problem_id for x in questions] or any(
                r["finish_reason"] not in ("stop", "length") or not 0 < r["completion_tokens"] <= 1024 for r in rows
            ):
                raise ValueError("Unmatched responses")
            raw[side, kind] = rows
    out = []
    for i, c in enumerate(tasks):
        x = c.item
        scores = {}
        for side in MODELS:
            replies = policy(
                x.claim,
                x.docs,
                raw[side, "direct"][i],
                raw[side, "references"][i],
                readers,
            )
            scores[side] = {name: grade(x, reply) for name, reply in replies.items()}
            original = scores[side]["direct"]
            for mode in ("local", "selector", "routed"):
                trial = scores[side][mode]
                if (trial.verdict, trial.predicts) != (
                    original.verdict,
                    original.predicts,
                ):
                    raise ValueError("Repair changed verdict")
        out.append(
            Scored(
                x.host,
                c.target.module,
                c.family,
                c.source.style,
                c.archive,
                x.verdict,
                scores,
            )
        )
    return out


def select_cases(data: list[Scored], archive: str, decisive: bool = False) -> list[Scored]:
    return [r for r in data if r.archive == archive and (not decisive or r.truth != "UNVERIFIABLE")]


def totals(data: list[Scored], side: str, method: str) -> dict:
    grouped = defaultdict(dict)
    vals = []
    counts = Counter()
    for r in data:
        if r.truth in grouped[r.family]:
            raise ValueError("Repeated assignment")
        v = r.scores[side][method]
        grouped[r.family][r.truth] = v
        vals.append(v)
        counts[r.truth + " -> " + v.predicts] += 1
    if any(set(vs) != set(VERDICTS) for vs in grouped.values()):
        raise ValueError("Incomplete triple")

    def all_pass(field: str, decisive: bool) -> int:
        return sum(
            all(getattr(g, field) for k, g in vs.items() if not decisive or k != "UNVERIFIABLE")
            for vs in grouped.values()
        )

    return dict(
        items=len(data),
        families=len(grouped),
        confusion=dict(counts),
        **{
            name: sum(getattr(v, name) for v in vals)
            for name in (
                "verdict",
                "strict",
                "sufficient",
                "verbatim",
                "explicit",
                "invented",
                "changed",
                "extra",
                "calls",
                "tokens",
                "compared",
            )
        },
        decisive={
            name: sum(getattr(v, name) for k, v in zip(data, vals, strict=True) if k.truth != "UNVERIFIABLE")
            for name in (
                "verdict",
                "strict",
                "sufficient",
                "explicit",
                "loose",
                "invented",
            )
        },
        both_directions={name: all_pass(name, True) for name in ("verdict", "strict", "sufficient")},
        triples={name: all_pass(name, False) for name in ("verdict", "strict", "sufficient")},
        abstention=sum(v.sufficient for r, v in zip(data, vals, strict=True) if r.truth == "UNVERIFIABLE"),
    )


def contrast(
    data: list[Scored],
    left: tuple[str, str, str],
    right: tuple[str, str, str],
    field: str,
    decisive: bool,
    draws: int = 50_000,
) -> dict:
    def indexed(arm):
        side, mode, archive = arm
        rows = select_cases(data, archive, decisive)
        table = {(r.family, r.truth): (getattr(r.scores[side][mode], field), r) for r in rows}
        if not table or len(table) != len(rows):
            raise ValueError("Ambiguous alignment")
        return table

    a, b = indexed(left), indexed(right)
    if a.keys() != b.keys():
        raise ValueError("Unmatched trials")

    def run(module: bool):
        trials = []
        for k in sorted(a):
            x, r = a[k]
            y, s = b[k]
            if (r.cluster, r.module) != (s.cluster, s.module):
                raise ValueError("Unmatched strata")
            trials.append(
                Trial(
                    r.module if module else r.cluster,
                    x,
                    y,
                    r.cluster if module else None,
                )
            )
        return compare(trials, draws=draws)

    return {
        "left": left,
        "right": right,
        "field": field,
        "only_decisive": decisive,
        "by_project": run(False),
        "fixed_projects": run(True),
    }


def report(rows: list[Scored], *, draws: int = 50000) -> dict:
    primary = {}
    for field in ("sufficient", "extra", "loose", "strict"):
        primary[field] = contrast(
            rows,
            ("trained", "selector", "competing"),
            ("trained", "routed", "competing"),
            field,
            True,
            draws,
        )
    summaries = {}
    for archive in ("competing", "control"):
        data = select_cases(rows, archive)
        by = defaultdict(list)
        for r in data:
            by["project_" + r.cluster].append(r)
            by["style_" + str(r.style)].append(r)

        def block(values):
            return {side: {m: totals(values, side, m) for m in MODES} for side in MODELS}

        summaries[archive] = {"overall": block(data), "strata": {k: block(v) for k, v in sorted(by.items())}}
    secondary = {}
    for side in MODELS:
        for field in ("sufficient", "verdict", "strict"):
            secondary[f"{side}_direct_archive_{field}"] = contrast(
                rows,
                (side, "direct", "control"),
                (side, "direct", "competing"),
                field,
                False,
                draws,
            )
        for method in ("local", "selector", "routed", "id_only"):
            secondary[side + "_" + method] = contrast(
                rows,
                (side, "direct", "competing"),
                (side, method, "competing"),
                "sufficient",
                True,
                draws,
            )
    for method in ("direct", "id_only", "selector", "routed"):
        for field in ("verdict", "sufficient", "strict"):
            secondary[method + "_" + field] = contrast(
                rows,
                ("base", method, "competing"),
                ("trained", method, "competing"),
                field,
                False,
                draws,
            )
    return {"primary": primary, "secondary": secondary, "summaries": summaries}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    tasks = build(json.loads((root / "defaults.json").read_text()))
    prompts = json.dumps([blank(c) for c in tasks], ensure_ascii=False).encode()
    if sha256(prompts).hexdigest() != EXPECTED or prompts != (root / "prompts.json").read_bytes():
        raise ValueError("Stale panel")
    if [asdict(c.item) for c in tasks] != load_jsonl(root / "answers.jsonl"):
        raise ValueError("Answer key changed")
    rows = outcomes(tasks, root)
    summary = report(rows)
    (root / "report.json").write_text(json.dumps(summary, indent=2) + "\n")
    (root / "outcomes.json").write_text(json.dumps([asdict(r) for r in rows]) + "\n")
    print(json.dumps(summary["primary"]["sufficient"]))  # noqa: T201
    for archive, table in summary["summaries"].items():
        for side, block in table["overall"].items():
            print(  # noqa: T201
                archive,
                side,
                {
                    mode: (
                        s["verdict"],
                        s["strict"],
                        s["decisive"]["sufficient"],
                        s["extra"],
                        s["triples"]["verdict"],
                    )
                    for mode, s in block.items()
                },
            )


if __name__ == "__main__":
    main()
