"""Exact finite-field and sequence algorithms adapted from The Asymmetric Reasoning-Extraction Mirage."""

from collections.abc import Sequence

MOD = 1_000_000_007


def mat_mul(A: list[list[int]], B: list[list[int]], mod: int = MOD) -> list[list[int]]:
    """Exact matrix multiplication modulo `mod`."""
    n = len(A)
    k = len(B)
    m = len(B[0])
    out = [[0] * m for _ in range(n)]
    for i in range(n):
        Ai = A[i]
        oi = out[i]
        for t in range(k):
            v = Ai[t] % mod
            if v == 0:
                continue
            Bt = B[t]
            for j in range(m):
                oi[j] = (oi[j] + v * Bt[j]) % mod
    return out


def mat_pow(M: list[list[int]], exp: int, mod: int = MOD) -> list[list[int]]:
    """Exact binary matrix exponentiation `M^exp mod mod` in O(d^3 log exp)."""
    if exp < 0:
        raise ValueError("exp must be non-negative")
    d = len(M)
    res = [[1 if i == j else 0 for j in range(d)] for i in range(d)]
    base = [[x % mod for x in row] for row in M]
    e = exp
    while e > 0:
        if e & 1:
            res = mat_mul(res, base, mod)
        base = mat_mul(base, base, mod)
        e >>= 1
    return res


def berlekamp_massey(seq: Sequence[int], mod: int = MOD) -> list[int]:
    """Shortest linear recurrence `[c_1, ..., c_L]` over `GF(mod)` (prime `mod`).

    Satisfies: `seq[n] == sum(c[i] * seq[n - 1 - i] for i in range(L)) (mod mod)` for `n >= L`.
    """
    s = [int(x) % mod for x in seq]
    C = [1]
    B = [1]
    L = 0
    m = 1
    b = 1
    for n in range(len(s)):
        d = s[n]
        for i in range(1, L + 1):
            d = (d + C[i] * s[n - i]) % mod
        if d == 0:
            m += 1
        else:
            T = C[:]
            coef = d * pow(b, mod - 2, mod) % mod
            if len(C) < len(B) + m:
                C.extend([0] * (len(B) + m - len(C)))
            for i in range(len(B)):
                C[i + m] = (C[i + m] - coef * B[i]) % mod
            if n >= 2 * L:
                L = n + 1 - L
                B = T
                b = d
                m = 1
            else:
                m += 1
    return [(-C[i]) % mod for i in range(1, L + 1)]


def eval_linear_recurrence(
    init: Sequence[int],
    coeffs: Sequence[int],
    n: int,
    mod: int = MOD,
) -> int:
    """Evaluate `a[n] mod mod` (0-indexed) via Kitamasa / polynomial exponentiation in O(L^2 log n)."""
    L = len(coeffs)
    if n < len(init):
        return int(init[n]) % mod
    if L == 0:
        return 0
    c = [int(x) % mod for x in coeffs]
    a0 = [int(x) % mod for x in init[:L]]

    def poly_mul(p: list[int], q: list[int]) -> list[int]:
        res = [0] * (2 * L)
        for i, pi in enumerate(p):
            if pi == 0:
                continue
            for j, qj in enumerate(q):
                res[i + j] = (res[i + j] + pi * qj) % mod
        for i in range(2 * L - 1, L - 1, -1):
            v = res[i]
            if v == 0:
                continue
            for j in range(L):
                res[i - 1 - j] = (res[i - 1 - j] + v * c[j]) % mod
        return res[:L]

    # Compute x^n mod (x^L - c_0 x^{L-1} - ... - c_{L-1})
    pol = [0] * L
    pol[0] = 1
    base = [0] * L
    if L > 1:
        base[1] = 1
    else:
        base[0] = c[0]
    e = n
    while e > 0:
        if e & 1:
            pol = poly_mul(pol, base)
        base = poly_mul(base, base)
        e >>= 1
    ans = 0
    for i in range(L):
        ans = (ans + pol[i] * a0[i]) % mod
    return ans


def extrapolate_linear_recurrence(
    seq: Sequence[int],
    n: int,
    mod: int = MOD,
    min_margin: int = 2,
) -> tuple[int, list[int]]:
    """Infer shortest linear recurrence from `seq` (0-indexed) and evaluate at `n` mod `mod`.

    Raises ValueError if `seq` is too short to verify the inferred order (`2*L + min_margin > len(seq)`).
    Returns `(value_at_n, coeffs)`.
    """
    s = [int(x) % mod for x in seq]
    if n < len(s):
        return s[n], []
    coeffs = berlekamp_massey(s, mod=mod)
    L = len(coeffs)
    if L == 0:
        if all(x == 0 for x in s):
            return 0, []
        raise ValueError("Empty recurrence for non-zero sequence")
    if 2 * L + min_margin > len(s):
        raise ValueError(
            f"Sequence length {len(s)} too short to reliably confirm recurrence order L={L} "
            f"(need at least {2 * L + min_margin} terms)."
        )
    # Cross-verify entire tail
    for idx in range(L, len(s)):
        pred = sum(coeffs[j] * s[idx - 1 - j] for j in range(L)) % mod
        if pred != s[idx]:
            raise ValueError(f"Inferred recurrence failed verification at index {idx}")
    return eval_linear_recurrence(s[:L], coeffs, n, mod=mod), coeffs


def find_period(seq: Sequence[int], min_repeats: int = 3, max_period: int | None = None) -> tuple[int, int] | None:
    """Detect `(pre_period, period)` verified over at least `min_repeats` full trailing cycles."""
    n = len(seq)
    if n < 6:
        return None
    lim = max_period if max_period is not None else n // max(2, min_repeats)
    for p in range(1, min(lim, n // min_repeats) + 1):
        # Find earliest index where seq[i] == seq[i + p] holds all the way to the end
        start = n - p
        while start > 0 and seq[start - 1] == seq[start - 1 + p]:
            start -= 1
        if n - start >= min_repeats * p:
            return (start, p)
    return None
