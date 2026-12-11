"""Check the public training data against the complete and confirmation panels.

Match original user messages, complete archives, local windows, ordered
record triples and nine-word shingles. Shared archive syntax and vocabulary
are intentional. No threshold here certifies generalization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from wmc import generator, prompts


def window_texts(question: str) -> list[str]:
    _, payload = question.split("\n", 1)
    data, _ = json.JSONDecoder().raw_decode(payload)
    windows = data["local_windows"]
    if not windows or any(len(w["text"]) != w["end"] - w["start"] for w in windows):
        raise ValueError("Malformed user windows")
    return [w["text"] for w in windows]


def shingles(windows: list[str], n: int = 9) -> set[tuple[str, ...]]:
    if n <= 0:
        raise ValueError("Window must be positive")
    result = set()
    for part in windows:
        words = re.findall(r"\w+", part.lower())
        result.update(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
    return result


class Neighbors:
    def __init__(self, views: dict[str, list[str]]):
        self.postings = defaultdict(list)
        self.totals = {}
        for doc, segments in views.items():
            tokens = shingles(segments)
            self.totals[doc] = len(tokens)
            for token in tokens:
                self.postings[token].append(doc)

    def closest(self, views: list[str]) -> float:
        q = shingles(views)
        hits = Counter(doc for token in q for doc in self.postings.get(token, ()))
        return max((h / (len(q) + self.totals[doc] - h) for doc, h in hits.items()), default=0.0)


def triples(r: dict) -> set[tuple[str, str, str]]:
    return {(x["user"], x["date"], x["text"]) for x in r["records"]}


def training_documents(data: Path):
    by_id = {}
    by_source = Counter()
    replay = set()
    files = {}
    for name in ["sft_wmc_arm1", "grpo_arm2_proxy_only", "grpo_arm3_proxy_wc", "grpo_arm4b_iter_r1r2_wc"]:
        raw = (data / (name + ".jsonl")).read_bytes()
        files[name] = hashlib.sha256(raw).hexdigest()
        for r in map(json.loads, raw.splitlines()):
            msgs = r.get("messages") or r["prompt"]
            if r.get("domain") == "general_replay":
                replay.update(m["content"] for m in msgs if m["role"] == "user")
                by_source["general_replay"] += 1
                continue
            key = r["problem_id"].removeprefix("r2_")
            user = msgs[1]["content"]
            if msgs[1]["role"] != "user" or by_id.setdefault(key, user) != user:
                raise ValueError("Conflicting views of the same training record")
            by_source[name] += 1
    examples = {}
    groups = defaultdict(list)
    for key in by_id:
        match = re.fullmatch(r"wmc_(train|grpo)_s(\d+)_(\d+)", key)
        if not match:
            raise ValueError(f"Unknown generation key {key}")
        split, seed, index = match.groups()
        groups[split, int(seed)].append(int(index))
    for (split, seed), indices in groups.items():
        docs = generator.generate_wmc_split(split, count=max(indices) + 1, seed=seed)
        for i in indices:
            doc = docs[i]
            key = doc["problem_id"]
            if prompts.make_turn1_messages(doc)[1]["content"] != by_id[key]:
                raise ValueError(f"Training generator disagreement at {key}")
            examples[key] = doc
    if len(examples) != len(by_id) or len(set(by_id.values())) != len(examples):
        raise ValueError("Duplicate training documents under different names")
    return examples, by_id, replay, {"sources": files, "rows": dict(by_source), "unique": len(examples)}


def questions(benchmarks):
    for split in ("mixed_fresh", "paired_rare_middle", "ood_boilerplate", "loghub_ood"):
        yield split, generator.load_wmc_split(split, data_dir=benchmarks)
    for split, seeds, n in [
        ("fresh", [42, 137, 2026], 40),
        ("confirmation", [570091, 426173, 901393], 160),
        ("robustness_sources", [740123, 326917, 165811], 120),
    ]:
        yield split, [item for seed in seeds for item in generator.load_wmc_split("fresh", seed=seed, max_samples=n)]


def audit(data: Path, benchmarks: Path | None = None) -> dict[str, Any]:
    docs, queries, replay, training = training_documents(data)
    examples = set(queries.values()) | replay
    archives = {r["text"] for r in docs.values()}
    if len(archives) != len(docs):
        raise ValueError("Different training keys for the same archive")
    records = set().union(*(triples(x) for x in docs.values()))
    sets = {k: window_texts(user) for k, user in queries.items()}
    closest = Neighbors(sets)
    windows = {text for parts in sets.values() for text in parts}
    result = {"training": training, "evaluation": {}}
    previous = set()
    for split, items in questions(benchmarks):
        totals = Counter()
        scores = []
        known = set()
        for item in items:
            user = prompts.make_turn1_messages(item)[1]["content"]
            focus = window_texts(user)
            totals["identical_queries"] += user in examples
            totals["identical_archives"] += item["text"] in archives
            totals["shared_with_prior_panels"] += item["text"] in previous
            totals["any_exact_window"] += any(text in windows for text in focus)
            if item["domain"] != "loghub":
                matches = records & triples(item)
                totals["any_shared_record"] += bool(matches)
                totals["shared_records"] += len(matches)
            scores.append(closest.closest(focus))
            known.add(item["text"])
        previous.update(known)
        result["evaluation"][split] = dict(
            n=len(items),
            distinct=len(known),
            max_jaccard=round(max(scores), 6),
            at_least_half=sum(s >= 0.5 for s in scores),
            **totals,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--benchmarks", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.data, args.benchmarks)
    if args.output:
        args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    elif result != json.loads((Path(__file__).parent / "artifacts/overlap.json").read_text()):
        raise ValueError("Training data or held-out panel drift")
    sys.stdout.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
