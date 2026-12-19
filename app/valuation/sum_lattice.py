"""Exact conditional catalogue sums with unrelated price increments.

Split slots into two independent products. For example, cheap items can
change a sum in units of 50, while most of the expensive pools only change
it in multiples of 500 or 1,000. Store each product on its own lattice and
join only the pairs of coefficients whose sums equal the observation.
No quantization, FFT epsilon, inferred IDs or relaxation of the clue.
"""

from __future__ import annotations

from valuation.work import checkpoint
from bisect import bisect_right
from math import gcd

import numpy as np

from .constraints import Limit
from .kernels import polynomial, backward


def coefficient_pairs(left, right, goal):
    """Return slices for non-negative integer solutions of a*i+b*j=t."""
    lo, a, x = left
    hi, b, y = right
    target = goal - lo - hi
    common = gcd(a, b)
    if target < 0 or target % common:
        return
    step = b // common
    stride = a // common
    residue = ((target // common) * pow(stride, -1, step)) % step if step > 1 else 0
    lower = max(0, (target - (len(y) - 1) * b + a - 1) // a)
    upper = min(target // a, len(x) - 1)
    first = lower + (residue - lower) % step
    if first > upper:
        return
    j = (target - first * a) // b
    n = 1 + (upper - first) // step
    return first, step, x[first : upper + 1 : step] * y[j::-stride][:n]


def draw_sum(groups, buckets, out, ratio, rng, max_goal):
    """One target per group. Each slot's options are price, mass, IDs, CDF."""
    meta = {}
    for pool, (high, options) in buckets.items():
        first = min(v for v, *_ in options)
        divisor = gcd(*(v - first for v, *_ in options))
        meta[pool] = first, divisor, high - first
    # Choose one common split across all layouts so the same product is
    # reusable. Minimize storage for two independent price grids. Constant
    # pools need no polynomial and never affect the stride.
    common = {a for _, a, _ in meta.values() if a > 1}

    def cost(pivot):
        spans = [0, 0]
        steps = [0, 0]
        for _, d, w in meta.values():
            if w:
                k = int(d % pivot == 0)
                spans[k] += w
                steps[k] = gcd(steps[k], d)
        return sum(n // max(1, d) for n, d in zip(spans, steps))

    pivot = min(sorted(common), key=cost, default=1)
    from .sampling import exact_sum
    native = exact_sum(groups, buckets, out, ratio, rng, max_goal, meta, pivot)
    if native is not None:
        return native
    empty = (0, 0, np.ones(1))
    cache = {(): empty}
    allocated = 0

    def table(keys):
        nonlocal allocated
        if keys in cache:
            return cache[keys]
        key = keys[0]
        base, g, v = table(keys[1:])
        floor, inc, width = meta[key]
        d = gcd(g, inc)
        if not d:
            raise ArithmeticError("constant in polynomial")
        lo = floor + base
        length = min((max_goal - lo) // d + 1, 1 + (width + (len(v) - 1) * g) // d)
        if length < 1:
            raise ArithmeticError("residual below price floor")
        allocated += length
        if allocated > 16000000:
            raise Limit
        result = np.zeros(length)
        stride = max(g // d, 1)
        if not polynomial(result,v,stride,buckets[key][1],floor,d):
            for value, p, *_ in buckets[key][1]:
                start = (value - floor) // d
                if start < length:
                    segment = result[start::stride]
                    segment[: min(len(v), len(segment))] += v[: len(segment)] * p
        cache[keys] = (lo, d, result)
        return cache[keys]

    def pack(types):
        # A constant has stride one in the CRT join. It never enters the
        # inner products, where its increment would be zero.
        if not types:
            return (0, 1, empty[2])
        return table(types)

    for (pools, goals), rows in groups.items():
        checkpoint()
        if allocated > 5500000:
            cache = {(): empty}
            allocated = 0
        if len(goals) != 1 or goals[0][0] != -1:
            raise Limit
        goal = goals[0][1]
        if sum(meta[k][0] for k in pools) > goal:
            continue
        a = []
        b = []
        fixed = []
        for col, pool in enumerate(pools):
            lo, d, width = meta[pool]
            if d == 0:
                goal -= lo
                fixed.append((col, buckets[pool][1][0]))
            else:
                (a if d % pivot else b).append((pool, col))

        def build(group):
            # Fine increments are added last. For equal-cost suffixes,
            # canonical order shares their coefficients across layouts.
            group.sort(key=lambda pair: (meta[pair[0]][1], -meta[pair[0]][2], pair[0]))
            types = tuple(k for k, _ in group)
            suffix = []
            for i, (pool, col) in enumerate(group):
                minor = types[i + 1 :]
                # Sampling uses precisely the marginal already computed by
                # the convolution. Keep the suffix reference for each depth.
                suffix.append((col, buckets[pool][1], pack(minor), pack(types[i:])))
            return pack(types), suffix

        left, lpath = build(a)
        right, rpath = build(b)
        join = coefficient_pairs(left, right, goal)
        if not join:
            continue
        start, step, p = join
        cdf = p.cumsum()
        z = float(cdf[-1])
        if not z:
            continue
        draws = rng.random((len(rows), 1 + 2 * len(pools)))
        split = np.searchsorted(cdf, draws[:, 0] * z, side="right")
        split = left[0] + (start + step * split) * left[1]
        if backward(rows,fixed,lpath,rpath,goal,split,draws,out,ratio,z):
            continue
        for (row, cols), u, value in zip(rows, draws.tolist(), split.tolist()):
            ratio[row] = z
            for col, (_, _, codes, dist) in fixed:
                out[row, cols[col]] = codes[
                    bisect_right(dist, u[2 * col + 2] * dist[-1])
                ]
            for path, amount in ((lpath, value), (rpath, goal - value)):
                for col, options, tail, current in path:
                    offset, d, posterior = tail
                    base, stride, coeffs = current
                    target = u[2 * col + 1] * float(coeffs[(amount - base) // stride])
                    residual = amount - offset
                    size = len(posterior)
                    last = None
                    for option in options:
                        price, prior, codes, dist = option
                        diff = residual - price
                        if diff < 0 or diff % d:
                            continue
                        idx = diff // d
                        if idx >= size:
                            continue
                        mass = float(posterior[idx])
                        if mass:
                            last = option
                            target -= prior * mass
                            if target < 0:
                                break
                    else:
                        # Rounding at the last CDF boundary cannot create
                        # an impossible item, even in a very small tail.
                        if last is None:
                            raise ArithmeticError("no supporting price")
                        price, _, codes, dist = last
                    out[row, cols[col]] = codes[
                        bisect_right(dist, u[2 * col + 2] * dist[-1])
                    ]
                    amount -= price
                if amount:
                    raise ArithmeticError("residual after exact conditioning")
    return out, ratio
