"""Check the public training conversation text for reused claims and excerpts."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import median
from unicodedata import normalize

from groundcheck import SYSTEM_SOLVER, GroundCheckItem, format_user_prompt, load_jsonl, normalize_ws, parse_json_obj
from groundcheck.scripts.quote_panel import SPLITS


def tokens(text: str) -> list[str]:
    return ["".join(chars) for keep, chars in groupby(normalize("NFKC", text).casefold(), str.isalnum) if keep]


def shingles(text: str, size: int) -> set[tuple[str, ...]]:
    words = tokens(text)
    if size < 1:
        raise ValueError("Expected positive shingle size")
    return {tuple(words[i : i + size]) for i in range(len(words) - size + 1)}


def nearest(train: list[str], test: list[str], size: int) -> dict:
    """Compute maximum coverage and Jaccard per test row using exact token tuples."""
    index = defaultdict(list)
    lengths = {}
    for i, text in enumerate(train):
        grams = shingles(text, size)
        lengths[i] = len(grams)
        for gram in grams:
            index[gram].append(i)
    coverage = []
    jaccard = []
    for text in test:
        grams = shingles(text, size)
        if not grams:
            raise ValueError("Short test text cannot be compared")
        overlap = Counter(i for gram in grams for i in index.get(gram, ()))
        coverage.append(max(overlap.values(), default=0) / len(grams))
        jaccard.append(max((n / (lengths[i] + len(grams) - n) for i, n in overlap.items()), default=0.0))
    return {
        "n": len(test),
        "ngram_size": size,
        "median_coverage": median(coverage),
        "max_coverage": max(coverage),
        "median_jaccard": median(jaccard),
        "max_jaccard": max(jaccard),
        "all_ngrams_reused": coverage.count(1),
    }


def training_claim(prompt: str) -> tuple[str, dict[str, str]]:
    """Invert the canonical one- or two-document user message and require a round trip."""
    tail = "\n\nReturn ONLY the strict JSON verification object."
    block, marker, claim = prompt.removesuffix(tail).rpartition("\n\nCLAIM: ")
    first, pair, second = block.removeprefix("[DOC 1]\n").partition("\n\n[DOC 2]\n")
    docs = {"DOC 1": first}
    if pair:
        docs["DOC 2"] = second
    if not marker or not claim or format_user_prompt({"claim": claim, "docs": docs}) != prompt:
        raise ValueError("Expected the canonical prompt")
    return claim, docs


def teacher_quotes(rows: list[dict]) -> dict[str, int]:
    stats = Counter()
    for row in rows:
        turns = row["messages"]
        if turns[0]["content"] != SYSTEM_SOLVER:
            stats["replay"] += 1
            continue
        _, docs = training_claim(turns[1]["content"])
        response = parse_json_obj(turns[2]["content"])
        if response is None:
            raise ValueError("Malformed SFT response")
        entries = response["evidence"]
        if not entries:
            stats["empty_evidence"] += 1
            continue
        quotes = [(e["quote"], docs[e["doc_id"]]) for e in entries]
        literal = [q in text for q, text in quotes]
        stats["rows_with_quotes"] += 1
        stats["all_literal"] += all(literal)
        stats["all_normalized"] += all(normalize_ws(q) in normalize_ws(text) for q, text in quotes)
        stats["all_in_prompt_range"] += all(20 <= len(normalize_ws(q)) <= 320 for q, _ in quotes)
        stats["quotes"] += len(quotes)
        stats["literal_quotes"] += sum(literal)
    return dict(stats)


def training_text(data: Path) -> tuple[list[str], list[str]]:
    sft = load_jsonl(data / "sft_groundcheck_arm1_thinktag.jsonl")
    groups = load_jsonl(data / "grpo_arm2_groundcheck.jsonl")
    conversations = [r["messages"] for r in sft] + [r["prompt"] for r in groups]
    claims = []
    for messages in conversations:
        if messages[0]["content"] != SYSTEM_SOLVER:
            continue
        claim, _ = training_claim(messages[1]["content"])
        claims.append(claim)
    conversations.extend(reply for group in groups for reply in group["completions"])
    return claims, [m["content"] for msgs in conversations for m in msgs]


def report(data: Path) -> dict:
    items = [GroundCheckItem.from_dict(row) for split in SPLITS for row in load_jsonl(data / f"{split}.jsonl")]
    train_claims, messages = training_text(data)
    test_claims = [item.claim for item in items]
    excerpts = [text for item in items for text in item.docs.values()]
    corpus = "\0".join(normalize_ws(msg).casefold() for msg in messages)
    return {
        "teacher": teacher_quotes(load_jsonl(data / "sft_groundcheck_arm1_thinktag.jsonl")),
        "training_messages": len(messages),
        "training_claims": len(train_claims),
        "claims_found_in_training": sum(normalize_ws(text).casefold() in corpus for text in test_claims),
        "excerpts_found_in_training": sum(normalize_ws(text).casefold() in corpus for text in excerpts),
        "claims_against_claims": nearest(train_claims, test_claims, 3),
        "excerpts_against_messages": nearest(messages, excerpts, 8),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.data), indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
