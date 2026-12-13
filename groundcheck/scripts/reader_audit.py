"""Combine blind votes with archived outcomes. A missing vote never counts as agreement."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from groundcheck import GroundCheckItem, load_jsonl
from groundcheck.routing import use_local
from groundcheck.scripts.matched import ARMS, SEEDS, fingerprint
from groundcheck.scripts.paired import Trial, compare
from groundcheck.scripts.policy_stability import web_runs
from groundcheck.scripts.quote_panel import SPLITS

ARCHIVE = Path(__file__).resolve().parents[1] / "artifacts"
SHA = "d931696542180bfbbb59784b36c582564628a8eb889451ab900f7f39b7dc5524"
THRESHOLDS = (0.34, 0.50, 0.70, 0.90, 0.99)
POLICIES = ("direct", "lexical", "selector", "routed")


@dataclass(frozen=True)
class Result:
    strict: bool
    votes: int
    extra: bool
    comparisons: int
    tokens: int

    @property
    def useful(self) -> bool:
        return self.votes == 3

    @property
    def both(self) -> bool:
        return self.strict and self.useful


@dataclass(frozen=True)
class Case:
    item: GroundCheckItem
    seed: int
    agreement: bool
    scores: dict[tuple[str, str], Result]


def decode(direct: dict, selector: dict, row: list, decisive: bool) -> dict[str, Result]:
    """Order is direct vote bits, selector bits, lexical bits, lexical strict, then two optional probabilities."""
    asked = selector["requested"]
    if len(row) != 4 + 2 * asked:
        raise ValueError("Reader scores must match the original trigger")
    first, second, local, strict, *p = row
    if any(type(x) is not int or not -1 <= x <= 3 for x in row[:3]) or type(strict) is not int or strict not in (0, 1):
        raise ValueError("Bad binary outcomes")
    ok = direct["verdict_ok"]
    if (not ok or not decisive) and any(r != -1 for r in row[:3]):
        raise ValueError("Ineligible reply got votes")
    if ok != selector["verdict_ok"] or (not ok and strict):
        raise ValueError("Inconsistent verdict")
    a = Result(direct["strict_grounded_ok"], first, False, 0, direct["completion_tokens"])
    b = Result(selector["strict_grounded_ok"], second, asked, 0, selector["completion_tokens"])
    c = Result(bool(strict), local, False, 0, a.tokens)
    if (not asked and (a != b or a != c)) or b.tokens < a.tokens:
        raise ValueError("Unexpected edit or token count")
    results = {"direct": a, "selector": b, "lexical": c}
    for cutoff in THRESHOLDS:
        route = c if asked and use_local(p, cutoff) else b
        results[f"{cutoff:.2f}"] = Result(route.strict, route.votes, route.extra, 2 * int(asked), route.tokens)
    results["routed"] = results["0.50"]
    return results


def load(web: list[GroundCheckItem], folder: Path = ARCHIVE) -> list[Case]:
    raw = (folder / "reader_checks.json").read_bytes()
    if sha256(raw).hexdigest() != SHA:
        raise ValueError("Reader archive mismatch")
    pack = json.loads(raw)
    rows = pack["rows"]
    full = pack["full"]
    if pack["items"] != fingerprint(web) or len(full) != len(web) or any(type(x) is not bool for x in full):
        raise ValueError("Changed web panel")
    if rows.keys() != {f"{a}_{s}" for a in ARMS for s in SEEDS} or any(len(r) != len(web) for r in rows.values()):
        raise ValueError("Incomplete reader panel")
    original = web_runs(web, folder)
    output = []
    for batch, seed in enumerate(SEEDS):
        for i, x in enumerate(web):
            scores = {}
            for arm in ARMS:
                matches = decode(
                    original[f"matched_{arm}"][batch][i],
                    original[f"cascade_{arm}"][batch][i],
                    rows[f"{arm}_{seed}"][i],
                    x.verdict != "UNVERIFIABLE",
                )
                scores.update({(arm, k): v for k, v in matches.items()})
            output.append(Case(x, seed, full[i], scores))
    return output


def summarize(values: list[Case], key: tuple[str, str]) -> dict[str, int]:
    rows = [c.scores[key] for c in values]
    return {
        "n": len(rows),
        "eligible": sum(v.votes >= 0 for v in rows),
        "strict": sum(v.strict for v in rows),
        "useful": sum(v.useful for v in rows),
        "joint": sum(v.both for v in rows),
        "calls": sum(v.extra for v in rows),
        "encoder_pairs": sum(v.comparisons for v in rows),
        "tokens": sum(v.tokens for v in rows),
    }


def report(values: list[Case], *, draws: int = 50000) -> dict[str, Any]:
    decisive = [c for c in values if c.item.verdict != "UNVERIFIABLE"]

    def summary(rows: list[Case]) -> dict:
        return {k: {a: summarize(rows, (a, k)) for a in ARMS} for k in (*POLICIES, *(f"{t:.2f}" for t in THRESHOLDS))}

    def contrast(left: tuple[str, str], right: tuple[str, str], metric: str) -> dict:
        return compare(
            (Trial(c.item.host, getattr(c.scores[left], metric), getattr(c.scores[right], metric)) for c in decisive),
            draws=draws,
        )

    paired = {
        k: {metric: contrast((ARMS[0], k), (ARMS[1], k), metric) for metric in ("strict", "useful", "both")}
        for k in POLICIES
    }
    return {
        "all": summary(values),
        "decisive": summary(decisive),
        "agreed": summary([c for c in decisive if c.agreement]),
        "by_seed": {str(s): summary([c for c in decisive if c.seed == s]) for s in SEEDS},
        "paired_decisive": paired,
        "trained_lexical_vs_selector": contrast(("final", "selector"), ("final", "lexical"), "useful"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    web = [GroundCheckItem.from_dict(x) for s in SPLITS for x in load_jsonl(args.data / (s + ".jsonl"))]
    print(json.dumps(report(load(web)), indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
