"""Seeded integer problems adapted from The Asymmetric Reasoning-Extraction Mirage.

The manuscript is Paper B of Alexander Richard Towell’s small-model-harnesses project.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .toolkits import MOD, mat_pow

SYSTEM_PROMPT = (
    "Write a self-contained Python 3 script in one ```python ... ``` block. Use only the Python standard "
    "library and define every helper you need. The script must print only the final integer answer to stdout. "
    "When the problem specifies a modulus, use MOD = 10**9 + 7."
)


@dataclass(frozen=True)
class ClosureProblem:
    task_id: str
    family: str
    prompt: str
    answer: int
    mod: int | None
    target_n: int
    meta: dict[str, Any]

    @property
    def messages(self) -> list[dict[str, str]]:
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": self.prompt}]


@dataclass(frozen=True)
class _Instance:
    prompt: str
    target_n: int
    mod: int | None
    solver: Callable[..., int]
    params: dict[str, Any]


def _solve_perturbed_tiling(
    n: int,
    *,
    c1: int,
    c2: int,
    c3: int,
    c4: int,
    rule: str,
    mod: int = MOD,
) -> int:
    """Count colored tilings by exponentiating the column-profile transition matrix."""
    aux_states = 1 if rule == "staggered_allowed" else 2
    n_states = 4 * aux_states

    def idx(mask: int, aux: int) -> int:
        return mask * aux_states + aux

    M = [[0] * n_states for _ in range(n_states)]

    def add_trans(src: int, dst: int, w: int) -> None:
        if w:
            M[dst][src] = (M[dst][src] + w) % mod

    for mask in range(4):
        for aux in range(aux_states):
            src = idx(mask, aux)
            if mask == 0 and c4 > 0:
                next_aux = 0 if rule == "no_adj_same_vert" else aux
                add_trans(src, idx(3, next_aux), c4)

            if mask == 0 and c2 > 0:
                if rule == "no_adj_same_vert":
                    w = (c2 - 1) if aux == 1 else c2
                    add_trans(src, idx(0, 1), w)
                else:
                    add_trans(src, idx(0, aux), c2)

            empty_rows = [r for r in (0, 1) if not (mask & (1 << r))]
            k_empty = len(empty_rows)
            for choice in range(1 << k_empty):
                w = 1
                next_mask = 0
                h_added = 0
                for bit_i, r in enumerate(empty_rows):
                    if (choice >> bit_i) & 1:
                        w = (w * c3) % mod
                        next_mask |= 1 << r
                        h_added += 1
                    else:
                        w = (w * c1) % mod
                if w == 0:
                    continue
                if rule == "no_adj_same_vert":
                    next_aux = 0
                elif rule == "even_horiz":
                    next_aux = aux ^ (h_added & 1)
                else:
                    next_aux = 0
                add_trans(src, idx(next_mask, next_aux), w)

    P = mat_pow(M, n, mod=mod)
    start = idx(0, 0)
    if rule == "no_adj_same_vert":
        return (P[idx(0, 0)][start] + P[idx(0, 1)][start]) % mod
    return P[idx(0, 0)][start] % mod


def sample_perturbed_tiling(rng: random.Random, idx: int) -> _Instance:
    c1 = rng.randint(1, 3)
    c2 = rng.randint(2, 4)
    c3 = rng.randint(1, 3)
    c4 = rng.choice([0, 1, 2])
    rule = rng.choice(["staggered_allowed", "no_adj_same_vert", "even_horiz"])
    target_n = rng.randint(10**12, 9 * 10**12)

    tile_lines = [
        f"  - 1x1 unit squares in {c1} distinct color(s)",
        f"  - 2x1 vertical dominoes in {c2} distinct color(s)",
        f"  - 1x2 horizontal dominoes in {c3} distinct color(s) (horizontal dominoes MAY stagger across columns)",
    ]
    if c4 > 0:
        tile_lines.append(f"  - 2x2 square blocks in {c4} distinct color(s)")
    extra_rule = ""
    if rule == "no_adj_same_vert":
        extra_rule = (
            "\nAdditional constraint: NO two adjacent columns (column j and column j+1) may both be "
            "covered by a 2x1 vertical domino of the SAME color."
        )
    elif rule == "even_horiz":
        extra_rule = "\nAdditional constraint: The total number of 1x2 horizontal dominoes used on the entire board must be EVEN."

    prompt = (
        f"Perturbed Board Tiling, mod {MOD}:\n"
        f"Count the number of ways to completely tile a 2 x N rectangular board (2 rows, N columns) "
        f"with NO overlaps and NO gaps for N = {target_n}, using the following tile types:\n"
        + "\n".join(tile_lines)
        + extra_rule
        + f"\nTwo tilings are distinct if any cell has a different tile shape, orientation, or color.\n"
        f"Return the exact count modulo {MOD}."
    )
    return _Instance(
        prompt,
        target_n,
        MOD,
        _solve_perturbed_tiling,
        {"c1": c1, "c2": c2, "c3": c3, "c4": c4, "rule": rule},
    )


def _solve_twisted_walk(
    n: int,
    *,
    edges: list[tuple[int, int, int]],
    forbidden_triples: list[tuple[int, int, int]],
    start_node: int,
    target_nodes: list[int],
    mod: int = MOD,
) -> int:
    """Weight each last-edge state by the total weight of its admissible paths."""
    if n == 0:
        return 1 if start_node in target_nodes else 0
    forb = set(forbidden_triples)
    E = len(edges)
    if E == 0:
        return 0
    M = [[0] * E for _ in range(E)]
    for i, (u1, v1, _w1) in enumerate(edges):
        for j, (u2, v2, w2) in enumerate(edges):
            if v1 == u2 and (u1, v1, v2) not in forb:
                M[j][i] = (M[j][i] + w2) % mod

    P = mat_pow(M, n - 1, mod=mod)
    init = [w if u == start_node else 0 for (u, _v, w) in edges]
    tset = set(target_nodes)
    ans = 0
    for j, (_u, v, _w) in enumerate(edges):
        if v not in tset:
            continue
        row = P[j]
        s = 0
        for i in range(E):
            if init[i]:
                s = (s + row[i] * init[i]) % mod
        ans = (ans + s) % mod
    return ans


def sample_twisted_walk(rng: random.Random, idx: int) -> _Instance:
    num_nodes = rng.choice([4, 5])
    edges_map: dict[tuple[int, int], int] = {}
    for u in range(num_nodes):
        edges_map[(u, (u + 1) % num_nodes)] = rng.randint(1, 3)
        edges_map[(u, (u + 2) % num_nodes)] = rng.randint(1, 3)
    while len(edges_map) < num_nodes * 2 + 2:
        u = rng.randrange(num_nodes)
        v = rng.randrange(num_nodes)
        edges_map[(u, v)] = rng.randint(1, 3)
    edges = sorted((u, v, w) for (u, v), w in edges_map.items())

    triples: list[tuple[int, int, int]] = []
    for u1, v1, _ in edges:
        for u2, v2, _ in edges:
            if v1 == u2:
                triples.append((u1, v1, v2))
    rng.shuffle(triples)
    forb = sorted(triples[: rng.choice([2, 3])])
    target_nodes = sorted(rng.sample(range(num_nodes), k=2))
    target_n = rng.randint(10**12, 9 * 10**12)

    edge_str = ", ".join(f"({u}->{v}, w={w})" for u, v, w in edges)
    forb_str = ", ".join(f"{u}->{v}->{w}" for u, v, w in forb)
    prompt = (
        f"Twisted Weighted Graph Walks, mod {MOD}:\n"
        f"Consider a directed graph on vertices {{0, ..., {num_nodes - 1}}} with weighted directed edges:\n"
        f"  {edge_str}\n"
        f"The weight of a walk of length N (i.e. N edges) is the PRODUCT of the weights of its N edges.\n"
        f"A walk is VALID if it starts at vertex 0, ends in target set {target_nodes}, and NEVER contains "
        f"any of these forbidden consecutive 2-edge subpaths: {forb_str}.\n"
        f"Compute the sum of weights of ALL valid walks of length N = {target_n}, modulo {MOD}."
    )
    return _Instance(
        prompt,
        target_n,
        MOD,
        _solve_twisted_walk,
        {"edges": edges, "forbidden_triples": forb, "start_node": 0, "target_nodes": target_nodes},
    )


def _solve_poly_weighted_sum(
    n: int,
    *,
    poly_coeffs: list[int],
    alpha: int,
    beta: int,
    a0: int,
    a1: int,
    mod: int = MOD,
) -> int:
    """Propagate a_k and a_(k+1) times each power of k together with their weighted sum."""
    d = len(poly_coeffs) - 1
    m = d + 1
    dim = 2 * m + 1
    M = [[0] * dim for _ in range(dim)]
    for j in range(m):
        for i in range(j + 1):
            binom = math.comb(j, i) % mod
            M[j][i] = (M[j][i] + alpha * binom) % mod
            M[j][m + i] = (M[j][m + i] + beta * binom) % mod
            M[m + j][i] = (M[m + j][i] + binom) % mod
    M[2 * m][2 * m] = 1
    for j in range(m):
        pj = poly_coeffs[j] % mod
        for i in range(j + 1):
            binom = math.comb(j, i) % mod
            M[2 * m][i] = (M[2 * m][i] + pj * binom) % mod

    v = [0] * dim
    v[0] = a1 % mod
    v[m] = a0 % mod
    v[2 * m] = (poly_coeffs[0] * a0) % mod

    if n == 0:
        return v[2 * m]
    P = mat_pow(M, n, mod=mod)
    row = P[2 * m]
    return sum(row[i] * v[i] for i in range(dim)) % mod


def sample_poly_weighted_sum(rng: random.Random, idx: int) -> _Instance:
    deg = rng.choice([2, 3])
    poly_coeffs = [rng.randint(1, 7) for _ in range(deg + 1)]
    alpha = rng.randint(1, 5)
    beta = rng.randint(1, 5)
    a0 = rng.randint(1, 5)
    a1 = rng.randint(1, 7)
    target_n = rng.randint(10**12, 9 * 10**12)

    terms = []
    for j, c in enumerate(poly_coeffs):
        if j == 0:
            terms.append(str(c))
        elif j == 1:
            terms.append(f"{c}*k")
        else:
            terms.append(f"{c}*k^{j}")
    poly_str = " + ".join(terms)
    prompt = (
        f"Polynomial-Weighted Recurrence Sum, mod {MOD}:\n"
        f"Define the integer sequence a_k by:\n"
        f"  a_0 = {a0},  a_1 = {a1},  and  a_k = {alpha}*a_{{k-1}} + {beta}*a_{{k-2}}  for k >= 2.\n"
        f"Define the polynomial P(k) = {poly_str}.\n"
        f"Compute the exact sum S(N) = sum_{{k=0}}^{{N}} P(k) * a_k (modulo {MOD}) for N = {target_n}."
    )
    return _Instance(
        prompt,
        target_n,
        MOD,
        _solve_poly_weighted_sum,
        {"poly_coeffs": poly_coeffs, "alpha": alpha, "beta": beta, "a0": a0, "a1": a1},
    )


def _solve_nim_period_game(
    n: int,
    *,
    moves: Sequence[int],
    misere: bool,
) -> int:
    """Count winning positions by finding a repeated full window of game outcomes."""
    ms = sorted(set(moves))
    m_max = max(ms)
    win: list[int] = [1 if misere else 0]  # k = 0
    seen: dict[tuple[int, ...], int] = {}

    pre = -1
    per = -1
    k = 1
    while k <= n:
        legal = [s for s in ms if s <= k]
        winning = any(win[k - s] == 0 for s in legal) if legal else misere
        win.append(int(winning))
        if k >= m_max:
            state = tuple(win[k - m_max + 1 : k + 1])
            if state in seen:
                pre = seen[state] - m_max + 1
                per = k - seen[state]
                break
            seen[state] = k
        k += 1

    if per == -1:
        return sum(win[1 : n + 1])

    start_per = max(1, pre)
    if n < start_per:
        return sum(win[1 : n + 1])
    prefix_sum = sum(win[1:start_per])
    rem_len = n - start_per + 1
    full_cycles, tail = divmod(rem_len, per)
    cycle_sum = sum(win[start_per : start_per + per])
    tail_sum = sum(win[start_per : start_per + tail])
    return prefix_sum + full_cycles * cycle_sum + tail_sum


def sample_nim_period_game(rng: random.Random, idx: int) -> _Instance:
    moves = sorted(rng.sample(range(1, 13), k=3))
    misere = rng.choice([False, True])
    target_n = rng.randint(10**12, 9 * 10**12)

    if misere:
        end_rule = (
            "MISERE PLAY: a player who has NO legal move on their turn WINS (equivalently, the player "
            "who makes the last legal move LOSES)."
        )
    else:
        end_rule = "NORMAL PLAY: a player who has NO legal move on their turn LOSES (the player who makes the last legal move WINS)."

    prompt = (
        f"Impartial Take-Away Game Count, exact integer:\n"
        f"Two players alternate removing stones from a single pile. On each turn, a player may remove "
        f"exactly s stones for any s in {moves} with s <= current pile size.\n"
        f"{end_rule}\n"
        f"Assuming optimal play by both players, count how many starting pile sizes k in {{1, 2, ..., N}} "
        f"for N = {target_n} are WINNING positions for the FIRST player.\n"
        f"Return the EXACT integer count (do NOT take modulo)."
    )
    return _Instance(
        prompt,
        target_n,
        None,
        _solve_nim_period_game,
        {"moves": moves, "misere": misere},
    )


def _crt_merge(r1: int, m1: int, r2: int, m2: int) -> tuple[int, int] | None:
    """Merge x == r1 (mod m1) and x == r2 (mod m2); returns (r, lcm) or None if inconsistent."""
    g = math.gcd(m1, m2)
    if (r2 - r1) % g != 0:
        return None
    lcm = m1 // g * m2
    m1_g = m1 // g
    m2_g = m2 // g
    diff_g = (r2 - r1) // g
    inv = pow(m1_g, -1, m2_g)
    t = (diff_g * inv) % m2_g
    r = (r1 + m1 * t) % lcm
    return (r, lcm)


def _count_cong_in_range(n: int, r: int, m: int) -> int:
    """Count x in [1, n] with x == r (mod m)."""
    r_mod = r % m
    first = m if r_mod == 0 else r_mod
    if first > n:
        return 0
    return (n - first) // m + 1


def _solve_modular_diophantine(
    n: int,
    *,
    congruences: list[tuple[int, int, int]],  # (a_i, b_i, m_i): a_i * x == b_i (mod m_i)
    exclusions: list[tuple[int, int]],  # (r_j, d_j): x != r_j (mod d_j)
) -> int:
    """Exact generalized CRT + inclusion-exclusion over exclusion congruences."""
    r_cur, m_cur = 0, 1
    for a, b, m in congruences:
        g = math.gcd(a, m)
        if b % g != 0:
            return 0
        a_g, b_g, m_g = a // g, b // g, m // g
        r_i = (b_g * pow(a_g, -1, m_g)) % m_g
        merged = _crt_merge(r_cur, m_cur, r_i, m_g)
        if merged is None:
            return 0
        r_cur, m_cur = merged

    total = 0
    k = len(exclusions)
    for mask in range(1 << k):
        r_sub, m_sub = r_cur, m_cur
        ok = True
        bits = 0
        for j in range(k):
            if (mask >> j) & 1:
                bits += 1
                merged = _crt_merge(r_sub, m_sub, exclusions[j][0], exclusions[j][1])
                if merged is None:
                    ok = False
                    break
                r_sub, m_sub = merged
        if not ok:
            continue
        cnt = _count_cong_in_range(n, r_sub, m_sub)
        total += -cnt if (bits & 1) else cnt
    return total


def sample_modular_diophantine(rng: random.Random, idx: int) -> _Instance:
    x0 = rng.randint(1, 50_000)
    moduli_pool = [6, 8, 9, 10, 12, 14, 15, 18, 20, 21, 24, 25, 28, 30]
    ms = sorted(rng.sample(moduli_pool, k=4))
    congruences: list[tuple[int, int, int]] = []
    for m in ms:
        a = rng.randint(1, m - 1)
        b = (a * x0) % m
        congruences.append((a, b, m))
    excl_mods = rng.sample([7, 11, 13, 17, 19, 23], k=2)
    exclusions = sorted((rng.randrange(d), d) for d in excl_mods)
    target_n = rng.randint(10**12, 9 * 10**12)

    cong_lines = [f"  - {a}*x == {b} (mod {m})" for a, b, m in congruences]
    excl_lines = [f"  - x != {r} (mod {d})" for r, d in exclusions]
    prompt = (
        f"Coupled Modular Diophantine Count, exact integer:\n"
        f"Count how many integers x in {{1, 2, ..., N}} for N = {target_n} satisfy ALL of the following "
        f"linear congruences (note: moduli may share common factors and coefficients may share factors with moduli):\n"
        + "\n".join(cong_lines)
        + "\nAND simultaneously satisfy BOTH exclusion conditions:\n"
        + "\n".join(excl_lines)
        + "\nReturn the EXACT integer count (do NOT take modulo)."
    )
    return _Instance(
        prompt,
        target_n,
        None,
        _solve_modular_diophantine,
        {"congruences": congruences, "exclusions": exclusions},
    )


def _solve_div_hyperbola(n: int, *, c1: int, c2: int, mod: int = MOD) -> int:
    """Exact O(sqrt(n)) Dirichlet hyperbola sum: sum_{k=1}^n (c1 * floor(n/k) + c2 * k * floor(n/k)) mod P."""
    s1 = 0
    s2 = 0
    k = 1
    while k <= n:
        q = n // k
        r = n // q
        cnt = r - k + 1
        s1 = (s1 + (cnt % mod) * (q % mod)) % mod
        sum_k = ((k + r) * cnt // 2) % mod
        s2 = (s2 + sum_k * (q % mod)) % mod
        k = r + 1
    return (c1 * s1 + c2 * s2) % mod


def _solve_coprime_excl(n: int, *, q: int, r: int, primes: Sequence[int]) -> int:
    """Exact inclusion-exclusion count of x in [1, n] with x == r (mod q) and gcd(x, prod(primes)) == 1."""
    ps = list(primes)
    total = 0
    for mask in range(1 << len(ps)):
        d = 1
        bits = 0
        for i, p in enumerate(ps):
            if (mask >> i) & 1:
                d *= p
                bits += 1
        merged = _crt_merge(r, q, 0, d)
        if merged is None:
            continue
        cnt = _count_cong_in_range(n, merged[0], merged[1])
        total += -cnt if (bits & 1) else cnt
    return total


def sample_non_linear_count(rng: random.Random, idx: int) -> _Instance:
    if idx % 2 == 0:
        c1 = rng.randint(1, 9)
        c2 = rng.randint(1, 9)
        target_n = rng.randint(10**10, 5 * 10**10)
        prompt = (
            f"Divisor-Quotient Hyperbola Sum, mod {MOD}:\n"
            f"Compute the exact sum:\n"
            f"  F(N) = sum_{{k=1}}^{{N}} ({c1} * floor(N / k) + {c2} * k * floor(N / k))  (modulo {MOD})\n"
            f"for N = {target_n}.\n"
            f"Note: N ~ 10^10 so an O(N) loop will time out, and F(N) is NOT a linear recurrence.\n"
            f"Submit the exact answer modulo {MOD}."
        )
        return _Instance(
            prompt,
            target_n,
            MOD,
            _solve_div_hyperbola,
            {"c1": c1, "c2": c2},
        )
    else:
        q = rng.choice([7, 8, 9, 10, 12])
        r = rng.randint(1, q - 1)
        prime_pool = [p for p in [5, 7, 11, 13, 17, 19, 23, 29] if math.gcd(p, q) == 1]
        primes = sorted(rng.sample(prime_pool, k=4))
        M_prod = math.prod(primes)
        target_n = rng.randint(10**12, 9 * 10**12)
        prompt = (
            f"Shifted Coprime Count, exact integer:\n"
            f"Count how many integers x in {{1, 2, ..., N}} for N = {target_n} satisfy BOTH:\n"
            f"  1. x == {r} (mod {q})\n"
            f"  2. gcd(x, {M_prod}) = 1  (where {M_prod} = {' * '.join(str(p) for p in primes)})\n"
            f"Return the EXACT integer count (do NOT take modulo)."
        )
        return _Instance(
            prompt,
            target_n,
            None,
            _solve_coprime_excl,
            {"q": q, "r": r, "primes": primes},
        )


def _solve_coupled_recurrence(
    n: int,
    *,
    lag: int,
    init_a: Sequence[int],
    init_b: Sequence[int],
    init_c: Sequence[int],
    rules_a: Sequence[tuple[str, int, int]],
    rules_b: Sequence[tuple[str, int, int]],
    rules_c: Sequence[tuple[str, int, int]],
    mod: int = MOD,
) -> int:
    """Exponentiate the joint lag state of three coupled sequences."""
    k = int(lag)
    if n < k:
        return int(init_a[n]) % mod
    dim = 3 * k
    stream_base = {"A": 0, "B": k, "C": 2 * k}
    M = [[0] * dim for _ in range(dim)]
    for s_name, rules in (("A", rules_a), ("B", rules_b), ("C", rules_c)):
        row = stream_base[s_name]
        for src_s, off, coef in rules:
            col = stream_base[src_s] + (off - 1)
            M[row][col] = (M[row][col] + coef) % mod
        for j in range(1, k):
            M[row + j][row + j - 1] = 1
    P = mat_pow(M, n - (k - 1), mod)
    vec = [int(init_a[k - 1 - j]) % mod for j in range(k)]
    vec += [int(init_b[k - 1 - j]) % mod for j in range(k)]
    vec += [int(init_c[k - 1 - j]) % mod for j in range(k)]
    ans = 0
    for j in range(dim):
        ans = (ans + P[0][j] * vec[j]) % mod
    return ans


def sample_high_order_recurrence(rng: random.Random, idx: int) -> _Instance:
    lag = rng.choice([3, 4])  # The joint state has 3 * lag coordinates.
    init_a = [rng.randint(1, 7) for _ in range(lag)]
    init_b = [rng.randint(1, 7) for _ in range(lag)]
    init_c = [rng.randint(1, 7) for _ in range(lag)]

    def gen_rules(self_s: str, others: list[str]) -> list[tuple[str, int, int]]:
        rules: list[tuple[str, int, int]] = []
        for off in sorted(rng.sample(range(1, lag + 1), k=rng.randint(2, lag))):
            rules.append((self_s, off, rng.randint(1, 9)))
        for oth in others:
            for off in sorted(rng.sample(range(1, lag + 1), k=rng.randint(1, 2))):
                rules.append((oth, off, rng.randint(1, 7)))
        return rules

    rules_a = gen_rules("A", ["B", "C"])
    rules_b = gen_rules("B", ["A", "C"])
    rules_c = gen_rules("C", ["A", "B"])
    target_n = rng.randint(10**11, 9 * 10**12)

    def fmt_rules(rules: Sequence[tuple[str, int, int]]) -> str:
        return " + ".join(f"{c}*{s}(n-{off})" for s, off, c in rules)

    prompt = (
        f"High-Order Coupled Recurrence, mod {MOD}:\n"
        f"Three integer sequences A(n), B(n), C(n) (0-indexed) have initial values for n = 0..{lag - 1}:\n"
        f"  A[0..{lag - 1}] = {init_a}\n"
        f"  B[0..{lag - 1}] = {init_b}\n"
        f"  C[0..{lag - 1}] = {init_c}\n"
        f"For all n >= {lag}, they satisfy (modulo {MOD}):\n"
        f"  A(n) = {fmt_rules(rules_a)}\n"
        f"  B(n) = {fmt_rules(rules_b)}\n"
        f"  C(n) = {fmt_rules(rules_c)}\n"
        f"Compute A(N) mod {MOD} for N = {target_n}."
    )
    return _Instance(
        prompt,
        target_n,
        MOD,
        _solve_coupled_recurrence,
        {
            "lag": lag,
            "init_a": init_a,
            "init_b": init_b,
            "init_c": init_c,
            "rules_a": rules_a,
            "rules_b": rules_b,
            "rules_c": rules_c,
        },
    )


_train_samplers = {
    "perturbed_tiling": sample_perturbed_tiling,
    "twisted_walk": sample_twisted_walk,
    "poly_weighted_sum": sample_poly_weighted_sum,
    "nim_period_game": sample_nim_period_game,
    "modular_diophantine": sample_modular_diophantine,
}
_ood_samplers = {
    "non_linear_count": sample_non_linear_count,
    "high_order_recurrence": sample_high_order_recurrence,
}
_samplers = _train_samplers | _ood_samplers
TRAIN_FAMILIES = tuple(_train_samplers)
OOD_FAMILIES = tuple(_ood_samplers)
ALL_FAMILIES = tuple(_samplers)


@dataclass(frozen=True)
class Split:
    seed: int
    per_family: int
    families: tuple[str, ...]


SPLITS = {
    "train": Split(1001, 70, TRAIN_FAMILIES),
    "eval_id": Split(202601, 25, TRAIN_FAMILIES),
    "eval_ood_family": Split(202602, 50, OOD_FAMILIES),
    "eval_fresh": Split(202699, 15, ALL_FAMILIES),
    "pilot": Split(202600, 5, ALL_FAMILIES),
}


def get_split(name: str) -> list[ClosureProblem]:
    """Generate exact labels, assigning each structural instance exclusively to one split."""
    spec = SPLITS[name]
    problems = []
    for family in spec.families:
        rng = random.Random(f"{spec.seed}/{family}")
        # Give each split a share of the parameter space proportional to its sample size.
        # Excluding N from the key prevents cross-split duplicates with just the horizon changed.
        owners = [s for s in SPLITS.values() if family in s.families]
        slots = sum(s.per_family for s in owners)
        start = sum(s.per_family for s in owners[: owners.index(spec)])
        seen: set[bytes] = set()
        for _ in range(100_000):
            draw = _samplers[family](rng, len(seen))
            key = json.dumps([family, draw.params], sort_keys=True, separators=(",", ":")).encode()
            digest = hashlib.sha256(key).digest()
            slot = int.from_bytes(digest) % slots
            if not start <= slot < start + spec.per_family or digest in seen:
                continue
            seen.add(digest)
            problems.append(
                ClosureProblem(
                    task_id=f"{family}-{spec.seed}-{len(seen):03d}",
                    family=family,
                    prompt=draw.prompt,
                    target_n=draw.target_n,
                    mod=draw.mod,
                    meta=draw.params,
                    answer=draw.solver(draw.target_n, **draw.params),
                )
            )
            if len(seen) == spec.per_family:
                break
        else:
            raise RuntimeError(f"Could not draw {spec.per_family} distinct {family} instances for {name}")
    return problems
