"""Cheap field decisions. Require all changes and no other writes per customer reply."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize as scale

from lastcall.metrics import breakdown, concise, pack
from lastcall.task import Case, load, normalize


def as_answers(prob: list[float], threshold: float = 0.5) -> list[dict]:
    return [{"label": "Yes" if p >= threshold else "No", "pr": [p, 1 - p]} for p in prob]


def score(training: list[Case], cases: list[Case], prob: list[float], threshold: float = 0.5) -> dict:
    rows = pack(
        cases, as_answers(prob, threshold), {x.service for x in training}, {k for x in training for k in x.keys}
    )
    return {"counts": breakdown(rows), "rows": rows}


def prior(training: list[Case], test: list[Case]) -> list[float]:
    counts = defaultdict(Counter)
    for c in training:
        for k in c.keys:
            yes = k in c.changed
            for name in ((c.service, k), ("*", k), ("*", "*")):
                counts[name][yes] += 1
    out = []
    for item in test:
        for k in item.keys:
            ctr = counts.get((item.service, k)) or counts.get(("*", k)) or counts["*", "*"]
            out.append((ctr[True] + 1) / (ctr.total() + 2))
    return out


def features(data: list[Case]) -> list[dict[str, float]]:
    result = []
    for c in data:
        text = normalize(c.reply)
        words = text.split()
        tokens = {f"w={w}" for w in words} | {f"b={w}_{v}" for w, v in zip(words, words[1:], strict=False)}
        tokens |= {f"g={text[i : i + 3]}" for i in range(len(text) - 2)}
        tokens.add("bias")
        for f in c.fields:
            hints = set(normalize(f.key.replace("_", " ") + " " + f.description).split())
            hints -= {"of", "for", "the", "to", "a", "an", "is", "or", "in", "on", "at", "and"}
            hints.add("key=" + f.key)
            raw = normalize(f.value)
            hints.add("num=" + str(raw.isdigit()))
            hints.add("time=" + str(":" in f.value))
            z = dict.fromkeys(tokens, 1.0)
            for h in hints:
                z["field=" + h] = 1.0
                for t in tokens:
                    z[t + "|" + h] = 1.0
            z["mentions value"] = float(bool(raw) and (" " + raw + " ") in (" " + text + " "))
            z["mentions field"] = float(bool(hints & set(words)))
            result.append(z)
    return result


def logistic(training: list[Case], test: list[Case]) -> list[float]:

    hasher = FeatureHasher(n_features=2**19, alternate_sign=False)

    def matrix(data: list[Case]):
        return scale(hasher.transform(features(data)))

    model = LogisticRegression(C=32, solver="liblinear", max_iter=300, random_state=12)
    model.fit(matrix(training), [k in r.changed for r in training for k in r.keys])
    return model.predict_proba(matrix(test))[:, 1].tolist()


def nearest(training: list[Case], test: list[Case]) -> list[float]:

    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    features = v.fit_transform([normalize(x.reply) for x in training])
    sims = v.transform([normalize(x.reply) for x in test]) @ features.T
    probs = []
    for i, c in enumerate(test):
        weights = sims.getrow(i).toarray().ravel()
        candidates = weights.argsort()[::-1]
        for k in c.keys:
            indices = [j for j in candidates if k in training[j].keys][:7]
            total = sum(float(weights[j] ** 2) for j in indices)
            pos = sum(float(weights[j] ** 2) for j in indices if k in training[j].changed)
            probs.append(pos / total if total else 0.0)
    return probs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip-nearest", action="store_true")
    args = parser.parse_args()
    a, b = load(args.train), load(args.data)
    preds = {}
    for method in [prior, logistic] + ([] if args.skip_nearest else [nearest]):
        raw = method(a, b)
        res = score(a, b, raw)
        preds[method.__name__] = res
        sys.stdout.write(method.__name__ + " " + concise(res["counts"]) + "\n")
        sys.stdout.flush()
    args.out.write_text(json.dumps(preds, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
