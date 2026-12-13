"""Validate and summarize text-free outcomes of the two-checkpoint release study."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from dataclasses import fields
from hashlib import sha256
from pathlib import Path
from typing import Any

from groundcheck import VERDICTS
from groundcheck.scripts.paired import Trial, compare

from .release_run import EXPECTED, references
from .release_stats import MODELS, MODES, Grade, Scored, contrast, report, select_cases

ARCHIVE = Path(__file__).resolve().parents[1] / "artifacts" / "release_checks.json.gz"
DIGEST = "dee56eb9872c0b224bc32284e2da6bbc43d4d5b718754a129e38b8ab75e18387"


def validate(g: Grade, truth: str, mode: str) -> None:
    expected_flags = {f.name for f in fields(g)} - {"compared", "calls", "tokens", "predicts"}
    if any(type(getattr(g, k)) is not bool for k in expected_flags):
        raise ValueError("Non-binary outcomes")
    # verify_prediction retains the proposed label on malformed replies.
    # A missing answer or evidence array fails even with a matching label.
    if g.predicts not in (*VERDICTS, "invalid") or (g.verdict and g.predicts != truth):
        raise ValueError("Verdict mismatch")
    if g.predicts == truth and not g.verdict and (g.verbatim or g.invented):
        raise ValueError("Malformed response has citation grades")
    if (
        any(type(x) is not int for x in (g.calls, g.tokens, g.compared))
        or g.calls != 1 + int(g.extra)
        or not g.calls <= g.tokens <= 1024 * g.calls
    ):
        raise ValueError("Invalid token accounting")
    if g.compared not in (0, 2) or (mode != "routed" and g.compared != 0):
        raise ValueError("Reader count mismatch")
    if g.extra and mode not in ("selector", "routed"):
        raise ValueError("Unexpected extra call")
    if not g.verdict and (g.strict or g.sufficient or g.loose):
        raise ValueError("Pass with wrong verdict")
    if truth != "UNVERIFIABLE" and g.sufficient != (g.verdict and g.explicit):
        raise ValueError("Complete-evidence mismatch")


def unpack(obj: dict[str, Any]) -> list[Scored]:
    if (
        obj["model_pins"] != references()
        or obj["prompt_sha256"] != EXPECTED
        or obj["columns"] != [f.name for f in fields(Grade)]
    ):
        raise ValueError("Changed study")
    output = []
    for row in obj["cases"]:
        cluster, module, family, style, archive, truth, *values = row
        if (
            truth not in VERDICTS
            or archive not in ("competing", "control")
            or style not in range(3)
            or len(values) != len(MODES) * len(MODELS)
        ):
            raise ValueError("Invalid release case")
        scores = {}
        it = iter(values)
        for model in MODELS:
            group = {method: Grade(*next(it)) for method in MODES}
            for name, g in group.items():
                validate(g, truth, name)
                if name in ("routed", "local", "selector") and (g.predicts, g.verdict) != (
                    group["direct"].predicts,
                    group["direct"].verdict,
                ):
                    raise ValueError("Verdict edit")
            if group["routed"].compared != 2 * int(group["selector"].extra):
                raise ValueError("Unexpected reader budget")
            for name in ("routed", "local", "selector"):
                g = group[name]
                if g.tokens != group["direct"].tokens + int(g.extra) * group["id_only"].tokens:
                    raise ValueError("Replayed token mismatch")
            scores[model] = group
        output.append(Scored(cluster, module, family, style, archive, truth, scores))
    return output


def load(path: Path = ARCHIVE) -> list[Scored]:
    raw = gzip.decompress(path.read_bytes())
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Wrong outcome archive")
    rows = unpack(json.loads(raw))
    if len(rows) != 1128 or len({x.cluster for x in rows}) != 11 or len({x.family for x in rows}) != 188:
        raise ValueError("Incomplete study")
    return rows


def direct_changes(rows: list[Scored], archive: str, draws: int) -> dict:
    """Break down direct changes. A complete triple needs both polarities and an abstention."""
    grouped: dict[str, dict[str, Scored]] = defaultdict(dict)
    edits: Counter[str] = Counter()
    results: dict[str, list[Trial]] = defaultdict(list)
    for t in select_cases(rows, archive):
        if t.truth in grouped[t.family]:
            raise ValueError("Duplicate assignment")
        grouped[t.family][t.truth] = t
        a, b = (t.scores[name]["direct"] for name in MODELS)
        results[t.truth].append(Trial(t.cluster, a.sufficient, b.sufficient))
        if t.truth == "UNVERIFIABLE" or a.sufficient == b.sufficient:
            continue
        direction = "gain" if b.sufficient else "loss"
        reason = (
            "both"
            if a.verdict != b.verdict and a.explicit != b.explicit
            else "verdict"
            if a.verdict != b.verdict
            else "quote"
        )
        edits[direction + "_" + reason] += 1
    for cases in grouped.values():
        if set(cases) != set(VERDICTS) or len({s.cluster for s in cases.values()}) != 1:
            raise ValueError("Incomplete or mixed family")
        for key, subset in (("directions", ("SUPPORTED", "CONTRADICTED")), ("triple", VERDICTS)):
            passes = [all(cases[y].scores[side]["direct"].sufficient for y in subset) for side in MODELS]
            results[key].append(Trial(cases["SUPPORTED"].cluster, passes[0], passes[1]))
    return {
        "evidence_changes": dict(edits),
        "by_project": {name: compare(r, draws=draws) for name, r in results.items()},
    }


def summary(rows: list[Scored], draws: int = 50_000) -> dict:
    table = report(rows, draws=draws)
    targeted = select_cases(rows, "competing", True)
    table["direct_changes"] = {archive: direct_changes(rows, archive, draws) for archive in ("competing", "control")}
    table["decisive_costs"] = {
        name: {
            method: {
                key: sum(getattr(t.scores[name][method], key) for t in targeted)
                for key in ("extra", "tokens", "compared")
            }
            for method in MODES
        }
        for name in MODELS
    }
    table["decisive_transfer"] = {
        method: {
            key: contrast(rows, ("base", method, "competing"), ("trained", method, "competing"), key, True, draws)
            for key in ("sufficient", "verdict", "strict")
        }
        for method in MODES
    }
    return table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--file", type=Path, default=ARCHIVE)
    args = ap.parse_args()
    print(json.dumps(summary(load(args.file)), indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
