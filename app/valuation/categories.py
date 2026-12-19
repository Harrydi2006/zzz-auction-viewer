"""Sum-product over simultaneous catalogue subtotals and unknown denominators.

An item chooses a single physical ID. It contributes to exactly one (or no)
category here. Its contributions to previously priced scopes are immutable.
Independent suffix reachability is used for pruning, not for likelihoods.
"""

from __future__ import annotations

from valuation.work import checkpoint
from bisect import bisect_right
from collections import defaultdict
from functools import lru_cache
from itertools import accumulate, product

import numpy as np
from game_rules import CATS

from .constraints import Limit


def joint_draw(
    scopes, slots, ids, at, assigned, weights, rng, rep=12, *, budget=1000000
):
    if not 2 <= len(scopes) <= 3 or len({s.number for s in scopes}) != len(scopes):
        raise Limit
    which = {CATS[s.number - 1]: i for i, s in enumerate(scopes)}
    layout = slots.layout
    cat = [which.get(x[1], -1) for x in layout.items] + [-1]
    price = [int(x[-1] // 50) for x in layout.items] + [0]
    shared = np.asarray(cat)[ids]
    prices = np.asarray(price)[ids]
    known = [(assigned & (shared == j)) for j in range(len(scopes))]
    amounts = [(prices * x).sum(1).tolist() for x in known]
    fixed = [x.sum(1).tolist() for x in known]
    # Group by the actual reduced catalogue and already fixed contributions.
    # The order of cells matters when storing a draw, not when calculating
    # the event probability.
    groups = defaultdict(list)
    pools = {}
    bins = []
    ranks = []
    ceilings = [0] * len(scopes)
    out = ids.copy()
    ratio = np.zeros(len(ids))

    def intern(pool):
        if pool not in pools:
            by = defaultdict(list)
            for i in pool:
                j = cat[i]
                by[j, price[i] if j >= 0 else 0].append(i)
            if list(by) == [(-1, 0)]:
                pools[pool] = None
            else:
                p = sum(layout.freq[i] for i in pool)
                options = []
                for (j, x), codes in sorted(by.items()):
                    cdf = tuple(accumulate(float(layout.freq[k]) for k in codes))
                    options.append((j, x, float(cdf[-1] / p), tuple(codes), cdf))
                pools[pool] = len(bins)
                bins.append(tuple(options))
                ranks.append(((-1, 0) in by, -max(x for j, x in by), len(by), pool))
        return pools[pool]

    @lru_cache(4096)
    def residual(j, done, paid, size):
        scope = scopes[j]
        if scope.mean is None:
            target = scope.goal(int(bool(scope.total)))
            return (
                ((-1, target - paid),) if target is not None and target >= paid else ()
            )
        return tuple(
            (k, s - paid)
            for k in range(size + 1)
            if (s := scope.goal(done + k)) is not None and s >= paid
        )

    seen_sets = {}
    for row in np.flatnonzero(weights > 0).tolist():
        # Grade and shape are invariant inside a physical layout. Which IDs
        # are already frozen can vary across the price draws within it.
        mask = assigned[row].tobytes()
        key = (row // rep, mask)
        if key not in seen_sets:
            cols = []
            for col in np.flatnonzero((at[row] >= 0) & ~assigned[row]).tolist():
                index = intern(slots.pool(int(at[row, col]), int(ids[row, col]), False))
                if index is not None:
                    cols.append((index, col))
            cols.sort(key=lambda it: ranks[it[0]])
            seen_sets[key] = tuple(x for x, _ in cols), tuple(pos for _, pos in cols)
        types, positions = seen_sets[key]
        if len(types) > 30:
            raise Limit
        targets = []
        for j, scope in enumerate(scopes):
            choices = residual(j, fixed[j][row], amounts[j][row], len(types))
            if not choices:
                break
            targets.append(choices)
            # The target of a nonnegative mean increases with its count.
            ceilings[j] = max(ceilings[j], choices[-1][1])
        else:
            groups[types, tuple(targets)].append((row, positions))
    if not groups:
        return out, ratio
    if max(ceilings) > 60000:
        raise Limit
    caps = [(1 << (x + 1)) - 1 for x in ceilings]
    # Interning a suffix shares both bitsets and scalar masses among all
    # layouts with the same still-unassigned slots.
    index = {}
    nxt = [0]
    moves = [()]
    length = [0]

    def node(types):
        h = 0
        for slot in reversed(types):
            key = slot, h
            if key not in index:
                index[key] = len(nxt)
                nxt.append(h)
                length.append(length[h] + 1)
                moves.append(bins[slot])
            h = index[key]
        return h

    @lru_cache(None)
    def reachable(h, j):
        nonlocal budget
        if not h:
            return (1,)
        tail = reachable(nxt[h], j)
        required = all(k == j for k, *_ in moves[h])
        if scopes[j].mean is None:
            # For a subtotal, the denominator is free. One bitset is
            # sufficient. The joint recursion still enforces exclusivity.
            budget -= 1 + ceilings[j] // 4000
            if budget < 0:
                raise Limit
            amounts = 0 if required else tail[0]
            for k, x, *_ in moves[h]:
                if k == j and x <= ceilings[j]:
                    amounts |= tail[0] << x
            return (amounts & caps[j],)
        a = ([0] * len(tail) if required else list(tail)) + [0]
        budget -= 1 + len(a) * (1 + ceilings[j] // 4000)
        if budget < 0:
            raise Limit
        for k, x, *_ in moves[h]:
            if k != j or x > ceilings[j]:
                continue
            for n, mask in enumerate(tail, 1):
                if mask:
                    a[n] |= (mask << x) & caps[j]
        return tuple(a)

    @lru_cache(None)
    def least(h, j, n, s):
        if s < 0 or n > length[h]:
            return 999
        choices = reachable(h, j)
        if n >= 0:
            return n if (choices[n] >> s) & 1 else 999
        return int(s > 0) if (choices[0] >> s) & 1 else 999

    def edges(h, goals):
        for j, x, w, ids0, prob in moves[h]:
            remaining = goals
            if j >= 0:
                k, s = goals[j]
                if x > s or k == 0:
                    continue
                remaining = (
                    goals[:j] + ((k - 1 if k > 0 else -1, s - x),) + goals[j + 1 :]
                )
            yield remaining, w, ids0, prob

    @lru_cache(None)
    def ways(h, goals):
        checkpoint()
        nonlocal budget
        budget -= 1
        if budget < 0:
            raise Limit
        available = length[h]
        for j, (n, s) in enumerate(goals):
            available -= least(h, j, n, s)
            if available < 0:
                return 0.0
        if not h:
            return 1.0
        return sum(w * ways(nxt[h], g) for g, w, *_ in edges(h, goals))

    try:
        for (types, targets), rows in groups.items():
            h = node(types)
            domain = [None] * len(scopes)
            # Empty domain propagation before building a large price table.
            for j in sorted(
                range(len(scopes)),
                key=lambda x: (len(targets[x]), scopes[x].mean is not None),
            ):
                domain[j] = [
                    (n, s) for n, s in targets[j] if least(h, j, n, s) <= length[h]
                ]
                if not domain[j]:
                    break
            if not all(domain):
                continue
            feasible = []
            p = 0.0
            for g in product(*domain):
                mass = ways(h, g)
                if mass:
                    p += mass
                    feasible.append((g, p))
            if p <= 0:
                continue
            draws = rng.random((len(rows), 1 + 2 * len(types)))
            for (row, positions), u in zip(rows, draws):
                goals = next(g for g, end in feasible if u[0] * p < end)
                pos = h
                for ix, col in enumerate(positions):
                    choice = u[1 + 2 * ix] * ways(pos, goals)
                    last = None
                    for g, w, codes, cum in edges(pos, goals):
                        m = w * ways(nxt[pos], g)
                        if m > 0:
                            last = (g, codes, cum)
                            choice -= m
                            if choice < 0:
                                break
                    if last is None:
                        raise AssertionError("zero-mass category branch")
                    goals, codes, cum = last
                    out[row, col] = codes[bisect_right(cum, u[2 + 2 * ix] * cum[-1])]
                    pos = nxt[pos]
                assert all(n <= 0 and s == 0 for n, s in goals)
                ratio[row] = p
        return out, ratio
    finally:
        ways.cache_clear()
        least.cache_clear()
        reachable.cache_clear()
