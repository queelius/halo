"""Small, independent exact oracles for the Harmony Mirage integer tasks."""

import itertools
import json
import math
import random
from collections import Counter

import pytest

from harmony_mirage import families, toolkits


def assert_family_splits():
    train = ("perturbed_tiling", "twisted_walk", "poly_weighted_sum", "nim_period_game", "modular_diophantine")
    ood = ("non_linear_count", "high_order_recurrence")
    design = {
        "train": (1001, train, 70),
        "pilot": (202600, train + ood, 5),
        "eval_id": (202601, train, 25),
        "eval_ood_family": (202602, ood, 50),
        "eval_fresh": (202699, train + ood, 15),
    }
    assert set(families.SPLITS) == set(design)
    seen_ids = set()
    seen_prompts = set()
    seen_structures = set()
    for name, (seed, expected_families, count) in design.items():
        tasks = families.get_split(name)
        assert families.SPLITS[name].seed == seed
        assert Counter(task.family for task in tasks) == dict.fromkeys(expected_families, count)
        assert families.get_split(name) == tasks
        for task in tasks:
            assert type(task.answer) is int
            assert task.mod is None or 0 <= task.answer < task.mod
            assert task.messages == [
                {"role": "system", "content": families.SYSTEM_PROMPT},
                {"role": "user", "content": task.prompt},
            ]
            assert str(task.target_n) in task.prompt
            assert "FINAL(" not in task.prompt
            key = (task.family, json.dumps(task.meta, sort_keys=True))
            assert task.task_id not in seen_ids and task.prompt not in seen_prompts and key not in seen_structures
            seen_ids.add(task.task_id)
            seen_prompts.add(task.prompt)
            seen_structures.add(key)


def _enumerate_tilings(n, c1, c2, c3, c4, rule):
    """Place every legal colored tile on the first empty cell of a small board."""
    shapes = [((0,), c1), ((0, 1), c2), ((0, 2), c3), ((0, 1, 2, 3), c4)]

    def fill(occupied, vertical_colors, horizontal_count):
        if len(occupied) == 2 * n:
            return int(rule != "even_horiz" or horizontal_count % 2 == 0)
        i = next(i for i in range(2 * n) if i not in occupied)
        total = 0
        for offsets, colors in shapes:
            cells = {i + offset for offset in offsets}
            if (1 in offsets and i % 2) or max(cells) >= 2 * n or cells & occupied:
                continue
            for color in range(colors):
                vertical = offsets == (0, 1)
                if vertical and rule == "no_adj_same_vert" and vertical_colors.get(i // 2 - 1) == color:
                    continue
                next_colors = vertical_colors | {i // 2: color} if vertical else vertical_colors
                total += fill(occupied | cells, next_colors, horizontal_count + (offsets == (0, 2)))
        return total

    return fill(set(), {}, 0)


def assert_exact_oracles():
    for rule in ("no_adj_same_vert", "even_horiz", "staggered_allowed"):
        args = {"c1": 1, "c2": 2, "c3": 2, "c4": 1, "rule": rule}
        for n in range(5):
            assert families._solve_perturbed_tiling(n, **args) == _enumerate_tilings(n, **args)

    walk = families.sample_twisted_walk(random.Random(42), 0)
    args = walk.params
    for n in range(5):
        weights = {(u, v): w for u, v, w in args["edges"]}
        total = 0
        for tail in itertools.product(sorted({x for edge in weights for x in edge}), repeat=n):
            path = (args["start_node"], *tail)
            if path[-1] not in args["target_nodes"]:
                continue
            if any(triple in args["forbidden_triples"] for triple in zip(path, path[1:], path[2:], strict=False)):
                continue
            total += math.prod(weights.get(pair, 0) for pair in itertools.pairwise(path))
        assert walk.solver(n, **args) == total

    poly = families.sample_poly_weighted_sum(random.Random(1), 0)
    args = poly.params
    terms = [args["a0"], args["a1"]]
    for n in range(20):
        if n >= len(terms):
            terms.append(args["alpha"] * terms[-1] + args["beta"] * terms[-2])
        expected = sum(
            a * sum(c * k**j for j, c in enumerate(args["poly_coeffs"])) for k, a in enumerate(terms[: n + 1])
        )
        assert poly.solver(n, **args) == expected % toolkits.MOD

    for moves, misere in itertools.product(([1, 2, 5], [3, 7, 9]), (False, True)):
        wins = []
        for n in range(150):
            legal = [s for s in moves if n >= s]
            wins.append(any(not wins[n - s] for s in legal) if legal else misere)
            assert families._solve_nim_period_game(n, moves=moves, misere=misere) == sum(wins[1:])

    diophantine = families.sample_modular_diophantine(random.Random(20), 0)
    args = diophantine.params
    expected = sum(
        all((a * x - b) % m == 0 for a, b, m in args["congruences"]) and all(x % d != r for r, d in args["exclusions"])
        for x in range(1, 100_001)
    )
    assert expected > 0
    assert diophantine.solver(100_000, **args) == expected
    assert families._solve_modular_diophantine(30, congruences=[(2, 1, 6)], exclusions=[]) == 0

    for n in (0, 1, 10, 999, 65_535):
        assert (
            families._solve_div_hyperbola(n, c1=2, c2=3)
            == sum((2 + 3 * k) * (n // k) for k in range(1, n + 1)) % toolkits.MOD
        )
        assert families._solve_coprime_excl(n, q=8, r=1, primes=[5, 7]) == sum(
            x % 8 == 1 and math.gcd(x, 35) == 1 for x in range(1, n + 1)
        )

    coupled = families.sample_high_order_recurrence(random.Random(7), 0)
    args = coupled.params
    streams = {s: list(args[f"init_{s.lower()}"]) for s in "ABC"}
    for n in range(35):
        if n >= args["lag"]:
            for s in streams:
                streams[s].append(
                    sum(c * streams[t][n - offset] for t, offset, c in args[f"rules_{s.lower()}"]) % toolkits.MOD
                )
        assert coupled.solver(n, **args) == streams["A"][n]


def assert_toolkits():
    assert toolkits.mat_mul([[2, 3], [4, 5]], [[6], [7]]) == [[33], [59]]
    assert toolkits.mat_pow([[1, 1], [1, 0]], 0) == [[1, 0], [0, 1]]
    with pytest.raises(ValueError, match="non-negative"):
        toolkits.mat_pow([[1]], -1)
    seq = [0, 1]
    for _ in range(100):
        seq.append((seq[-1] + seq[-2]) % toolkits.MOD)
    assert toolkits.berlekamp_massey(seq[:12]) == [1, 1]
    assert toolkits.extrapolate_linear_recurrence(seq[:12], 100) == (seq[100], [1, 1])
    assert toolkits.find_period([9, 4, 3, 4, 3, 4, 3]) == (1, 2)
    assert toolkits.find_period(list(range(15))) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
