"""Check the predictability of GroundCheck verdicts from surface features with no test fitting."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from groundcheck import (
    SYSTEM_SOLVER,
    VERDICTS,
    GroundCheckItem,
    load_jsonl,
    parse_json_obj,
)
from groundcheck.evidence_missing import build_items as missing
from groundcheck.evidence_swap import build_items as swap
from groundcheck.scripts.overlap import tokens, training_claim
from groundcheck.scripts.quote_panel import SPLITS


@dataclass(frozen=True)
class Row:
    claim: str
    documents: tuple[str, ...]
    verdict: str


def training(path: Path) -> list[Row]:
    rows = []
    for record in load_jsonl(path):
        messages = record["messages"]
        if messages[0]["content"] != SYSTEM_SOLVER:
            continue
        assert len(messages) == 3 and messages[1]["role"] == "user" and messages[2]["role"] == "assistant"
        claim, docs = training_claim(messages[1]["content"])
        answer = parse_json_obj(messages[2]["content"].removeprefix("<think></think>"))
        if not answer or answer.get("verdict") not in VERDICTS:
            raise ValueError("Missing training target")
        rows.append(Row(claim, tuple(docs.values()), answer["verdict"]))
    assert len(rows) == 656
    return rows


def overlap(row: Row) -> list[float]:
    x = tokens(row.claim)
    docs = [tokens(d) for d in row.documents]
    values = [len(docs)]
    for cond in (lambda _: True, lambda w: any(c.isdigit() for c in w), str.isalpha):
        claim = [w for w in x if cond(w)]
        excerpts = [[w for w in d if cond(w)] for d in docs]
        values.append(float(bool(claim)))
        for n in [1, 2]:
            words = {tuple(claim[i : i + n]) for i in range(len(claim) - n + 1)}
            refs = {tuple(d[i : i + n]) for d in excerpts for i in range(len(d) - n + 1)}
            shared = len(words & refs)
            values.extend([shared / max(1, len(words)), shared / max(1, len(words | refs))])
    return values


def features(train: list[Row], tests: dict[str, list[Row]]) -> tuple[dict, dict]:
    """Fit vocabulary, IDF and scaling on the original supervised conversations alone."""

    def tfidf() -> TfidfVectorizer:
        return TfidfVectorizer(
            tokenizer=tokens,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            min_df=2,
        )

    claim = tfidf()
    source = tfidf()
    dense = StandardScaler()
    claim.fit([row.claim for row in train])
    source.fit(["\n".join(row.documents) for row in train])
    dense.fit([overlap(row) for row in train])

    def transform(rows):
        block = {
            "claim_only": claim.transform([r.claim for r in rows]),
            "documents_only": source.transform(["\n".join(r.documents) for r in rows]),
            "overlap": sp.csr_matrix(dense.transform([overlap(r) for r in rows])),
        }
        block["combined"] = sp.hstack(list(block.values()), format="csr")
        return block

    return transform(train), {name: transform(rows) for name, rows in tests.items()}


def report(rows: list[Row], choices: list[str]) -> dict:
    labels = defaultdict(Counter)
    for r, pred in zip(rows, choices, strict=True):
        labels[r.verdict][pred] += 1
    return {
        "n": len(rows),
        "correct": sum(labels[label][label] for label in VERDICTS),
        "confusion": {k: dict(v) for k, v in labels.items()},
    }


def classify(data: Path) -> dict:
    train = training(data / "sft_groundcheck_arm1_thinktag.jsonl")
    web = [GroundCheckItem.from_dict(r) for s in SPLITS for r in load_jsonl(data / f"{s}.jsonl")]
    raw = {"web": web, "missing": missing(), "swap": swap()}
    tests = {k: [Row(r.claim, tuple(r.docs.values()), r.verdict) for r in rows] for k, rows in raw.items()}
    assert all(len(rows) == 360 for rows in tests.values())
    features_train, features_eval = features(train, tests)
    targets = [r.verdict for r in train]
    counts = Counter(targets)
    majority = counts.most_common(1)[0][0]
    output = {
        "sklearn": sklearn.__version__,
        "train": dict(counts),
        "features": {k: x.shape[1] for k, x in features_train.items()},
        "tests": {k: {"majority": report(rows, [majority] * len(rows))} for k, rows in tests.items()},
    }
    for key, x in features_train.items():
        model = LogisticRegression(C=1, max_iter=1000)
        model.fit(x, targets)
        assert np.max(model.n_iter_) < 1000
        for name, rows in tests.items():
            out = report(rows, model.predict(features_eval[name][key]).tolist())
            output["tests"][name][key] = out
            if key == "claim_only" and name != "web":
                assert out["correct"] == 120
    return output


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    print(json.dumps(classify(p.parse_args().data), indent=2, sort_keys=True))  # noqa: T201


if __name__ == "__main__":
    main()
