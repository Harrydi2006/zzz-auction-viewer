"""Exact unknown-member means on a signed lattice of catalogue prices.

An average P/Q is equivalent to sum(Q * price - P) == 0 over its members,
provided that there is a member. Non-members and members priced at P/Q both
add zero; keep separate mass for an empty suffix. Use only if the equivalence
holds for every feasible denominator, including display rounding.
"""

from __future__ import annotations

from valuation.work import checkpoint
from bisect import bisect_right
from fractions import Fraction
from functools import lru_cache
from math import gcd

import numpy as np


def line(scope, size):
    if not scope.mean or scope.total is not None:
        return
    targets = [scope.goal(k) for k in range(1, size + 1)]
    frac = next(
        (Fraction(s, k) for k, s in enumerate(targets, 1) if s is not None), None
    )
    if frac is None:
        return
    p, q = frac.numerator, frac.denominator
    if all(s == (p * k // q if k % q == 0 else None) for k, s in enumerate(targets, 1)):
        return p, q


def sparse_values(tasks, moves, low, high, nxt, cost_limit):
    """Sum the sparse residual DAG exactly or decline without consuming RNG."""
    # Coarse money ladders can be sparsely populated even on a very
    # wide interval. Keep one bit per reachable non-empty suffix sum.
    # Empty assignments are tracked separately, including at zero.
    empty = [1.0]
    bits = [0]
    for i, t in enumerate(nxt[1:], 1):
        if not i % 32: checkpoint()
        a, b = low[i], high[i]
        use = 0
        blank = 0.0
        if a <= b:
            for d, hit, pr, _, _ in moves[i]:
                u = low[t] + d - a
                if -bits[t].bit_length() < u <= b - a:
                    use |= bits[t] << u if u >= 0 else bits[t] >> -u
                if hit:
                    if a <= d <= b and empty[t]:
                        use |= 1 << (d - a)
                elif a <= 0 <= b:
                    blank += pr * empty[t]
            use &= (1 << (b - a + 1)) - 1
        bits.append(use)
        empty.append(blank)
    # A top-down pass eliminates positive coefficients that can never
    # contribute to any root. Reject over-budget requests before sampling.
    requests = [0] * len(nxt)
    for i, s, _req, _rows in tasks:
        if low[i] <= s <= high[i]:
            requests[i] |= 1 << (s - low[i])
    need = 0
    for i in range(len(nxt) - 1, 0, -1):
        if not i % 32: checkpoint()
        active = requests[i] & bits[i]
        requests[i] = active
        bits[i] = 0
        if not active:
            continue
        need += active.bit_count()
        if need > cost_limit:
            return
        t = nxt[i]
        if not bits[t]:
            continue
        for d, *_ in moves[i]:
            u = low[t] + d - low[i]
            if -bits[t].bit_length() < u < active.bit_length():
                requests[t] |= active >> u if u >= 0 else active << -u
    del bits
    memo = [{} for _ in nxt]

    def active_sums(mask, low):
        if mask.bit_count() < 10:
            xs = []
            while mask:
                last = mask & -mask
                xs.append(low + last.bit_length() - 1)
                mask ^= last
            return np.asarray(xs, dtype=np.int64)
        raw = mask.to_bytes((mask.bit_length() + 7) // 8, "little")
        return (
            np.unpackbits(np.frombuffer(raw, np.uint8), bitorder="little").nonzero()[0]
            + low
        )

    # Multiply by the actual catalogue probabilities. The bitsets have
    # no statistical weight: every compatible term is added exactly once.
    for i, t in enumerate(nxt[1:], 1):
        if not i % 32: checkpoint()
        if not requests[i]:
            continue
        sums = active_sums(requests[i], low[i])
        row = memo[i]
        child = memo[t]
        data = np.zeros(len(sums))
        if len(sums) < 40 or not child:
            for s in sums.tolist():
                v = 0.0
                for d, hit, w, _, _ in moves[i]:
                    v += w * (
                        child.get(s - d, 0.0) + (empty[t] if hit and s == d else 0.0)
                    )
                row[s] = v
        else:
            keys = np.array(list(child.keys()) + [np.iinfo(np.int64).max])
            z = np.array(list(child.values()) + [0.0])
            for d, hit, w, _, _ in moves[i]:
                delta = sums - d
                at = np.searchsorted(keys, delta)
                data += w * z[at] * (keys[at] == delta)
                if hit and empty[t]:
                    data[sums == d] += w * empty[t]
            row.update(zip(sums.tolist(), data.tolist()))

    def value(i, s, required):
        return memo[i].get(s, 0.0) + (empty[i] if not required and not s else 0.0)

    return value


def dense_values(moves, low, high, nxt):
    dist = [np.zeros(1)]
    empty = [1.0]
    for i, t in enumerate(nxt[1:], 1):
        if not i % 32: checkpoint()
        child = dist[t]
        lo, hi = low[i], high[i]
        acc = np.zeros(max(0, hi - lo + 1))
        zero = 0.0
        for shift, hit, prob, _, _ in moves[i]:
            offset = low[t] + shift - lo
            start, stop = max(0, -offset), min(len(child), len(acc) - offset)
            if start < stop:
                acc[start + offset : stop + offset] += prob * child[start:stop]
            if hit:
                if lo <= shift <= hi and empty[t]:
                    acc[shift - lo] += prob * empty[t]
            elif lo <= 0 <= hi:
                zero += prob * empty[t]
        dist.append(acc)
        empty.append(zero)

    def value(i, s, required):
        if s < low[i] or s > high[i]:
            return 0.0
        return float(dist[i][s - low[i]]) + (
            empty[i] if not required and s == 0 else 0.0
        )

    return value


def draw_mean(scope, groups, buckets, out, ratio, rng, *, limit=4500000, sparse=False):
    """Return None if ordinary count/sum elimination costs less memory.

    The caller has removed already assigned positions, leaving targets of
    (additional count, additional price). Every feasible completion lies
    on the same line even with a nonzero contribution from earlier scopes.
    """
    scale = line(scope, out.shape[1])
    if not scale:
        return
    p, q = scale
    by = {}
    unit = 0
    for pool, (_, options) in buckets.items():
        by[pool] = options
        for x, *_ in options:
            if x:
                unit = gcd(unit, abs(q * x - p))
    unit = unit or 1
    # Intern suffixes and measure the full cost before allocating any
    # polynomial or consuming random numbers.
    index = {}
    moves = [()]
    nxt = [0]
    low = [0]
    high = [0]
    tasks = []
    for (pools, goals), rows in groups.items():
        n, s = goals[0]
        target = q * s - p * n
        if target % unit:
            continue
        assert all(q * y - p * k == target for k, y in goals)
        i = 0
        for pool in reversed(pools):
            key = pool, i
            child = index.get(key)
            if child is None:
                options = [
                    ((q * x - p) // unit if x else 0, bool(x), mass, codes, cdf)
                    for x, mass, codes, cdf in by[pool]
                ]
                lo = low[i] + min(o[0] for o in options)
                hi = high[i] + max(o[0] for o in options)
                # Bound metadata even when the amount domain is enormous.
                # The dense memory limit itself applies after propagation.
                if len(nxt) >= 32768:
                    return
                child = len(nxt)
                index[key] = child
                nxt.append(i)
                moves.append(options)
                low.append(lo)
                high.append(hi)
            i = child
        tasks.append((i, target // unit, (0, 0) not in goals, rows))
    # Only suffix values participating in at least one of the requested
    # root sums can affect either probability or sampling. Propagate the
    # bounding interval of all requests down the shared suffix DAG. A node
    # is numbered after its child, so one reverse pass suffices.
    ask_low = [hi + 1 for hi in high]
    ask_high = [lo - 1 for lo in low]
    for i, goal, _, _ in tasks:
        if low[i] <= goal <= high[i]:
            ask_low[i] = min(ask_low[i], goal)
            ask_high[i] = max(ask_high[i], goal)
    budget = 0
    # Dense slots are float64s. Sparse feasibility uses two bitmaps,
    # plus bounded sums and probabilities only on active coefficients.
    max_budget = 32 * limit if sparse else limit
    for i in range(len(nxt) - 1, 0, -1):
        if not i % 32: checkpoint()
        a, b = ask_low[i], ask_high[i]
        if a > b:
            continue
        budget += b - a + 1
        if budget > max_budget:
            return
        t = nxt[i]
        # True shifts, including any non-member branch of zero.
        smallest = min(m[0] for m in moves[i])
        largest = max(m[0] for m in moves[i])
        left, right = max(low[t], a - largest), min(high[t], b - smallest)
        if left <= right:
            ask_low[t] = min(ask_low[t], left)
            ask_high[t] = max(ask_high[t], right)
    low, high = ask_low, ask_high
    low[0] = high[0] = 0
    if budget <= limit:
        value = dense_values(moves, low, high, nxt)
    else:
        value = sparse_values(tasks, moves, low, high, nxt, min(400000, limit))
        if value is None:
            return

    @lru_cache(16384)
    def options_for(i, s, required):
        accum = 0.0
        intervals = []
        choices = []
        for d, hit, w, codes, cdf in moves[i]:
            ask = required and not hit
            part = w * value(nxt[i], s - d, ask)
            if part > 0:
                accum += part
                intervals.append(accum)
                choices.append((s - d, ask, codes, cdf))
        return intervals, choices

    try:
        for spec, goal, required, rows in tasks:
            checkpoint()
            mass = value(spec, goal, required)
            if mass <= 0:
                continue
            random = rng.random((len(rows), 2 * len(rows[0][1])))
            for (r, cols), u in zip(rows, random, strict=True):
                i = spec
                s = goal
                ask = required
                for j, col in enumerate(cols):
                    ends, choices = options_for(i, s, ask)
                    k = min(len(ends) - 1, bisect_right(ends, u[2 * j] * ends[-1]))
                    s, ask, codes, cdf = choices[k]
                    out[r, col] = codes[
                        min(len(cdf) - 1, bisect_right(cdf, u[2 * j + 1] * cdf[-1]))
                    ]
                    i = nxt[i]
                assert not i and not s and not ask
                ratio[r] = mass
        return out, ratio
    finally:
        options_for.cache_clear()
