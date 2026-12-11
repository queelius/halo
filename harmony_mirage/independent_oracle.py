"""Independent integer checks for all seven problem families at the actual target horizons.

The prime-field sequences are evaluated from short direct prefixes with Berlekamp–Massey
and polynomial reduction. The other tasks use period enumeration or a lattice-point sum.
No function here calls the solver or the matrix library in the competition checkout.
"""

import math
from collections import Counter
from itertools import product

P = 1_000_000_007


def recurrence(terms):
    """Shortest linear recurrence for a sequence over the prime field, newest lag first."""
    connection, previous = [1], [1]
    order, distance, previous_error = 0, 1, 1
    for n, current in enumerate(terms):
        error = (current + sum(connection[i] * terms[n - i] for i in range(1, order + 1))) % P
        if not error:
            distance += 1
            continue
        before = connection[:]
        factor = error * pow(previous_error, -1, P)
        connection.extend([0] * (distance + len(previous) - len(connection)))
        for i, value in enumerate(previous, distance):
            connection[i] = (connection[i] - factor * value) % P
        if order * 2 <= n:
            order, previous, previous_error = n + 1 - order, before, error
            distance = 1
        else:
            distance += 1
    return [(-x) % P for x in connection[1 : order + 1]]


def extrapolate(prefix, target):
    # All generated sequences have dimension at most 13. The 24 held-back terms check the fit.
    if len(prefix) < 64:
        raise ValueError("Too few terms")
    coeff = recurrence(prefix[:40])
    if len(coeff) > 13 or any(
        sum(value * prefix[i - d] for d, value in enumerate(coeff, 1)) % P != prefix[i] for i in range(40, len(prefix))
    ):
        raise ValueError("Recurrence violates the state bound or validation data")
    if target < len(prefix):
        return prefix[target]
    size = len(coeff)
    if not size:
        return 0

    def multiply(left, right):
        values = [0] * (2 * size - 1)
        for i, x in enumerate(left):
            for j, y in enumerate(right):
                values[i + j] += x * y
        for i in reversed(range(size, len(values))):
            for d, value in enumerate(coeff, 1):
                values[i - d] += (values[i] % P) * value
        return [value % P for value in values[:size]]

    scalar = [1] + [0] * (size - 1)
    power = [0, 1] + [0] * (size - 2) if size > 1 else [coeff[0]]
    while target:
        if target % 2:
            scalar = multiply(scalar, power)
        power = multiply(power, power)
        target //= 2
    return sum(a * b for a, b in zip(scalar, prefix[:size], strict=True)) % P


def tilings(c1, c2, c3, c4, rule):
    """Direct board extension retaining the actual previous vertical color, parity and occupied rows."""
    states = Counter({(False, False, None, 0): 1})
    for _ in range(64):
        yield (sum(count for (a, b, _, parity), count in states.items() if not (a or b or parity)) % P)
        next_states = Counter()
        for (a, b, color, parity), count in states.items():
            if not a and not b:
                for next_color in range(c2):
                    if rule != "no_adj_same_vert" or color != next_color:
                        next_states[False, False, next_color, parity] += count
                next_states[True, True, None, parity] += count * c4
            rows = [[(False, 1)] if full else [(False, c1), (True, c3)] for full in (a, b)]
            for (top, x), (bottom, y) in product(*rows):
                next_parity = parity ^ (top != bottom) if rule == "even_horiz" else 0
                next_states[top, bottom, None, next_parity] += count * x * y
        states = next_states


def walks(edges, start_node, target_nodes, forbidden_triples):
    paths = Counter({(None, start_node): 1})
    disallowed = set(map(tuple, forbidden_triples))
    for _ in range(64):
        yield sum(w for (_, v), w in paths.items() if v in target_nodes) % P
        future = Counter()
        for (u, v), weight in paths.items():
            for a, b, w in edges:
                if a == v and (u, v, b) not in disallowed:
                    future[v, b] += weight * w
        paths = future


def weighted(a0, a1, alpha, beta, poly_coeffs):
    total = 0
    for i in range(64):
        total += a0 * sum(x * i**e for e, x in enumerate(poly_coeffs))
        yield total % P
        a0, a1 = a1, alpha * a1 + beta * a0


def coupled(lag, init_a, init_b, init_c, rules_a, rules_b, rules_c):
    streams = {"A": list(init_a), "B": list(init_b), "C": list(init_c)}
    for i in range(64):
        if i >= lag:
            for name, rules in zip("ABC", (rules_a, rules_b, rules_c), strict=True):
                value = sum(coef * streams[src][i - d] for src, d, coef in rules)
                streams[name].append(value % P)
        yield streams["A"][i]


def game(n, moves, misere):
    """Represent the losing positions as one bit per recent pile size."""
    allowed = sum(1 << (x - 1) for x in moves)
    mask = (1 << max(moves)) - 1
    losses, wins = int(not misere), [0]
    seen = {}
    for i in range(1, n + 1):
        if i >= max(moves):
            if losses in seen:
                begin = seen[losses] - 1
                loops, rest = divmod(n - begin, i - 1 - begin)
                return wins[begin + rest] + loops * (wins[-1] - wins[begin])
            seen[losses] = i
        win = bool(losses & allowed) if i >= min(moves) else misere
        wins.append(wins[-1] + int(win))
        losses = ((losses << 1) & mask) + int(not win)
    return wins[-1]


def periodic(n, congruences, exclusions):
    """Enumerate one period of the required congruences, then one period of the exclusions."""
    period = math.lcm(*(m for _, _, m in congruences))
    valid = [i for i in range(1, period + 1) if all((a * i - b) % m == 0 for a, b, m in congruences)]
    cycle = math.lcm(period, *(d for _, d in exclusions))
    count, last = divmod(n, cycle)
    total = 0
    for start in valid:
        for x in range(start, cycle + 1, period):
            if all(x % d != r for r, d in exclusions):
                total += count + int(x <= last)
    return total


def hyperbola(n, c1, c2):
    """Count all positive (x,y) with xy <= n, weighted by c1+c2*x, via two strips."""
    side = math.isqrt(n)
    points = -side * side
    sum_x = -side * side * (side + 1) // 2
    for x in range(1, side + 1):
        width = n // x
        points += 2 * width
        sum_x += x * width + width * (width + 1) // 2
    return (c1 * points + c2 * sum_x) % P


def solve(family, n, data):
    match family:
        case "perturbed_tiling":
            terms = tilings(**data)
        case "twisted_walk":
            terms = walks(**data)
        case "poly_weighted_sum":
            terms = weighted(**data)
        case "high_order_recurrence":
            terms = coupled(**data)
        case "nim_period_game":
            return game(n, **data)
        case "modular_diophantine":
            return periodic(n, **data)
        case "non_linear_count" if "c1" in data:
            return hyperbola(n, **data)
        case "non_linear_count":
            return periodic(n, [(1, data["r"], data["q"])], [(0, p) for p in data["primes"]])
        case _:
            raise ValueError(f"Unknown puzzle family {family}")
    return extrapolate(list(terms), n)
