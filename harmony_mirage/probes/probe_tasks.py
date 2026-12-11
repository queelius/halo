"""Generate independent paired prompts and a small, separate instruction-following check."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.request import urlopen

from harmony_mirage import families

from . import progress


@dataclass(frozen=True)
class Task:
    panel: str
    family: str
    task_id: str
    system: str
    user: str
    answer: str
    labels: tuple[str, ...] = ()
    signature: str | None = None

    @property
    def messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user},
        ]

    @property
    def sample_seed(self):
        # Couple both descriptions of a puzzle and both models, but sample each puzzle independently.
        return int.from_bytes(hashlib.sha256(("holdout-v1/" + self.task_id).encode()).digest()[:4], "big") % (2**31)


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    subset: str
    digest: str

    def get(self, path: Path):
        import pyarrow.parquet as pq  # noqa: PLC0415

        url = f"https://huggingface.co/datasets/{self.repo}/resolve/{self.revision}/{self.subset}/test-00000-of-00001.parquet"
        if not path.is_file():
            with urlopen(url, timeout=90) as stream:
                path.write_bytes(stream.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.digest:
            raise ValueError(f"Unexpected bytes from {url}")
        return pq.read_table(path).to_pylist()


ARC = Source(
    "allenai/ai2_arc",
    "210d026faf9955653af8916fad021475a3f00453",
    "ARC-Challenge",
    "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
)
GSM = Source(
    "openai/gsm8k",
    "740312add88f781978c0658806c59bc2815b9866",
    "main",
    "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
)


def _signature(family: str, meta: dict) -> str:
    encoded = json.dumps([family, meta], sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def split_signatures(split: str) -> set[str]:
    return {_signature(t.family, t.meta) for t in families.get_split(split)}


def _instruction(family: str, params: dict) -> str:
    match family:
        case "perturbed_tiling":
            return (
                "Tile every cell of a board of height 2 and width N exactly once. c1, c2, c3 and c4 are the "
                "numbers of colors available for a unit tile, a vertical domino, a horizontal domino and a 2 by 2 "
                "square respectively. A zero means the tile is unavailable. Horizontal dominoes may start "
                "independently in each row. Count distinct placements, including colors, modulo MOD. "
            ) + {
                "no_adj_same_vert": "Adjacent columns cannot both contain vertical dominoes of the same color.",
                "even_horiz": "The number of horizontal dominoes must be even across the whole board.",
                "staggered_allowed": "There are no additional restrictions.",
            }[params["rule"]]
        case "twisted_walk":
            return (
                "Each entry [u,v,w] of edges is a directed arc u to v with weight w. Take N steps from "
                "start_node to any of target_nodes. Reject walks that visit the three vertices of any "
                "forbidden_triples entry consecutively in the given order. Multiply the edge weights along "
                "each remaining walk and sum these products modulo MOD."
            )
        case "poly_weighted_sum":
            return (
                "Start a sequence with a0 and a1 at indices 0 and 1. At each later index take alpha times "
                "the previous element plus beta times the one before that. Multiply the element at index j "
                "by the polynomial evaluated at j, where poly_coeffs are in ascending order of power. "
                "Sum these weighted values from index 0 through N inclusive, modulo MOD."
            )
        case "nim_period_game":
            return (
                "Two players alternate taking a legal quantity from a heap. The permitted quantities are "
                "listed in moves, and taking more than the remaining heap size is illegal. "
                "The player unable to move wins if misere is true and loses otherwise. Both play optimally. "
                "How many initial heap sizes from 1 through N inclusive let the starting player win? Give the exact count."
            )
        case "modular_diophantine":
            return (
                "Count x with 1 <= x <= N. Every entry [a,b,m] in congruences requires m to divide a*x-b. "
                "Every entry [r,d] in exclusions forbids d from dividing x-r. All requirements and exclusions "
                "apply at once. Common divisors are possible. Give the exact count."
            )
        case "non_linear_count" if "c1" in params:
            return (
                "For each positive integer k through N inclusive, the term is the integer quotient of N by k, "
                "multiplied by c1 + c2*k. Find the sum of all terms modulo MOD. Iterating over every k is impractical."
            )
        case "non_linear_count":
            return (
                "Among the integers from 1 through N inclusive, count those giving remainder r on division by q "
                "and not divisible by any number listed in primes. Give the exact count."
            )
        case "high_order_recurrence":
            return (
                "Three sequences A, B, C are indexed from 0. Their first lag values in chronological order are "
                "in init_a, init_b, init_c. At every index j >= lag, compute A[j] by summing the terms in rules_a. "
                "A triple [S,d,c] contributes c times the value of sequence S at index j-d. Apply rules_b and "
                "rules_c to B and C in the same way. All arithmetic is modulo MOD. Return A[N]."
            )
        case _:
            raise ValueError(f"No alternate instruction for {family}")


def draw(family: str, count: int, excluded: set[str]) -> list[Task]:
    rng = random.Random(f"harmony-budget-20261211/{family}")
    accepted = set()
    tasks = []
    for _ in range(100_000):
        instance = families._samplers[family](rng, len(accepted))
        key = _signature(family, instance.params)
        if key in excluded or key in accepted:
            continue
        accepted.add(key)
        task_id = f"holdout-{family}-{len(accepted):03}"
        answer = str(instance.solver(instance.target_n, **instance.params))
        payload = {"N": instance.target_n, **instance.params}
        if instance.mod is not None:
            payload["MOD"] = instance.mod
        alt = _instruction(family, instance.params) + "\nInput data (JSON)\n" + json.dumps(payload, sort_keys=True)
        for panel, prompt in (("standard", instance.prompt), ("alternate", alt)):
            tasks.append(
                Task(
                    panel,
                    family,
                    task_id,
                    families.SYSTEM_PROMPT,
                    prompt,
                    answer,
                    signature=key,
                )
            )
        if len(accepted) == count:
            return tasks
    raise ValueError(f"Could not generate {count} fresh structures for {family}")


def controls(folder: Path, count: int) -> Iterator[Task]:
    for name, source in (("arc", ARC), ("gsm", GSM)):
        rows = source.get(folder / (name + ".parquet"))
        for i in sorted(random.Random("harmony-regression-20261211/" + name).sample(range(len(rows)), count)):
            r = rows[i]
            if name == "arc":
                labels = tuple(r["choices"]["label"])
                choices = "\n".join(f"{a}. {b}" for a, b in zip(labels, r["choices"]["text"], strict=True))
                if r["answerKey"] not in labels:
                    raise ValueError("Invalid ARC record")
                yield Task(
                    "control",
                    name,
                    f"{name}-{i}",
                    "Respond with only the label of the best answer.",
                    r["question"] + "\n" + choices,
                    r["answerKey"],
                    labels,
                )
            else:
                _, sep, numeric = r["answer"].rpartition("#### ")
                if not sep:
                    raise ValueError("Invalid GSM8K record")
                yield Task(
                    "control",
                    name,
                    f"{name}-{i}",
                    "Respond with only the integer answer, without commas or units.",
                    r["question"],
                    str(int(numeric.replace(",", ""))),
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        signatures = list(pool.map(split_signatures, families.SPLITS))
        excluded = set().union(*signatures)
        if len(excluded) != sum(map(len, signatures)):
            raise ValueError("Original splits overlap")
        groups = [pool.submit(draw, family, 40, excluded) for family in families.ALL_FAMILIES]
        tasks = [task for job in groups for task in job.result()]
    random.Random("harmony-budget-order").shuffle(tasks)
    tasks.sort(key=lambda t: t.panel != "standard")
    tasks.extend(controls(args.output.parent, 192))
    with args.output.open("w") as stream:
        for task in tasks:
            stream.write(json.dumps(asdict(task), sort_keys=True) + "\n")
    progress(f"Excluded {len(excluded)} structures, wrote {len(tasks)} prompts")
    progress(hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
