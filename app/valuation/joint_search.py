"""Experimental conditional Poisson catalogue proposal for intersecting means.

Sample whole independent lines, never copy a rare feasible line to raise ESS.
Prices are in 50-coin units. A count cap truncates a proposal, not a proof.
"""

from math import factorial
from random import Random

import numpy as np
from game_rules import CATS, GRADES, ITEMS

from .spatial import free_mask, positions, rect
from .work import checkpoint

EMPTY = len(ITEMS)
PRICE = np.array([x[-1] // 50 for x in ITEMS] + [0])
AREA = np.array([x[2] * x[3] for x in ITEMS] + [0])
GRADE = np.array([x[0] for x in ITEMS] + [""])
CAT = np.array([x[1] for x in ITEMS] + [""])


def poisson(rate, n):
    return np.exp(-rate) * rate**n / factorial(n)


def extend(prev, pool, rate, scale=1):
    out = np.zeros_like(prev)
    for i in pool:
        k = PRICE[i] // scale
        if 0 < k < len(out):
            out[k:] += prev[:-k] * rate[i]
    return out


def draw(pool, rate, prev, rest, rng, scale=1):
    # Backward draw using the mass of every attainable suffix.
    u, ix = np.unique(rest, return_inverse=True)
    delta = u[:, None] - PRICE[pool] // scale
    mass = prev[np.maximum(0, delta)] * (delta >= 0) * rate[pool]
    cdf = mass.cumsum(1)
    if not np.all(cdf[:, -1] > 0):
        raise ArithmeticError("empty conditional suffix")
    threshold = rng.random(len(rest)) * cdf[ix, -1]
    return pool[np.minimum((cdf[ix] <= threshold[:, None]).sum(1), len(pool) - 1)]


def subtotal(scope, visible, hidden, rate, n, rng, cap):
    # Sum the hidden iid draws first, then peel off the visible slots.
    # Price and count are drawn jointly, including the Poisson count mass.
    choices = []
    mu = rate[hidden].sum()
    for count in range(cap + 1):
        goal = scope.goal(len(visible) + count)
        if goal is None or not 0 < goal <= 60000 or (count and not mu):
            continue
        pools = visible + [hidden] * count
        if (
            not pools
            or sum(PRICE[p].min() for p in pools) > goal
            or sum(PRICE[p].max() for p in pools) < goal
        ):
            continue
        dp = [np.zeros(goal + 1)]
        dp[0][0] = 1.0
        for pool in pools:
            checkpoint()
            dp.append(extend(dp[-1], pool, rate) / rate[pool].sum())
        mass = dp[-1][goal] * poisson(float(mu), count)
        if mass > 0:
            choices.append((mass, pools, dp, goal))
    if not choices:
        return
    w = np.array([x[0] for x in choices])
    selected = rng.choice(len(w), n, p=w / w.sum())
    result = np.full((n, max(len(x[1]) for x in choices)), EMPTY, np.uint16)
    for j, (_, pools, dp, goal) in enumerate(choices):
        rows = np.flatnonzero(selected == j)
        if not len(rows):
            continue
        rest = np.full(len(rows), goal)
        for k in reversed(range(len(pools))):
            checkpoint()
            ids = draw(pools[k], rate, dp[k], rest, rng)
            result[rows, k] = ids
            rest -= PRICE[ids]
    return result


def suffix(scope, pool, rate, ids, belongs, cap, rng):
    # Marginalize the count of the last disjoint group and its subtotal.
    count = belongs[ids].sum(1)
    paid = (PRICE[ids] * belongs[ids]).sum(1)
    goals = np.array([scope.goal(i) or -1 for i in range(int(count.max()) + cap + 1)])
    scale = int(np.gcd.reduce(PRICE[pool]))
    top = min(100000, int(goals.max())) // scale
    if top <= 0:
        return
    dp = [np.zeros(top + 1)]
    dp[0][0] = 1.0
    mu = rate[pool].sum()
    weights = []
    for k in range(cap + 1):
        checkpoint()
        if k:
            dp.append(extend(dp[-1], pool, rate, scale) / mu)
        diff = goals[count + k] - paid
        valid = (diff >= 0) & (diff <= top * scale) & (diff % scale == 0)
        weights.append(
            np.where(
                valid, dp[k][np.clip(diff // scale, 0, top)] * poisson(float(mu), k), 0
            )
        )
    cdf = np.cumsum(weights, axis=0)
    mass = cdf[-1]
    k = (cdf <= rng.random(len(ids)) * mass).sum(0)
    k[mass == 0] = 0
    result = np.full((len(ids), cap), EMPTY, np.uint16)
    rest = (goals[count + k] - paid) // scale
    for i in reversed(range(cap)):
        rows = np.flatnonzero(k > i)
        if len(rows):
            item = draw(pool, rate, dp[i], rest[rows], rng, scale)
            result[rows, i] = item
            rest[rows] -= PRICE[item] // scale
    return result, mass


def attempt(layout, tiles, plan, seed, n, debug=None):
    complete = getattr(layout, "complete_categories", ())
    if not complete or not all(
        t.get("q")
        and t.get("w")
        and t.get("h")
        and not t.get("region")
        and not t.get("dashed")
        for t in tiles
    ):
        return
    cats = [s for s in plan.scopes if s.axis == 3]
    grades = [s for s in plan.scopes if s.axis == 2]
    sizes = {s.number: s for s in plan.scopes if s.axis == 5}
    if (
        len(cats) != 2
        or len(grades) != 1
        or set(sizes) != {1, 2}
        or len(plan.facts) != 6
        or 8203 not in plan.facts
        or not all(s.mean for s in plan.scopes)
    ):
        return
    cats.sort(key=lambda s: CATS[s.number - 1] not in complete)
    fixed, other = [CATS[s.number - 1] for s in cats]
    grade = GRADES[grades[0].number - 1]
    if fixed not in complete or other in complete or grade == "B":
        return
    rng = np.random.default_rng(seed)
    py = Random(int(seed))
    hidden = ~np.isin(CAT, tuple(complete)) & (AREA > 0)
    profile = np.mean(layout.profiles, axis=0)
    rate = np.r_[
        np.asarray(layout.freq)
        * np.array([profile[GRADES.index(row[0])] for row in ITEMS]),
        0.0,
    ]
    if np.any(rate[:-1] <= 0):
        return
    by = [[], [], [], []]
    for t in tiles:
        cat = t.get("c")
        domain = np.array(
            [
                i
                for i, (g, c, w, h, p) in enumerate(ITEMS)
                if g == t["q"]
                and (w, h) == (t["w"], t["h"])
                and (c == cat if cat else c not in complete)
                and t.get("itemId", i) == i
            ],
            int,
        )
        if not len(domain):
            return
        by[0 if cat == fixed else min(3, t["w"] * t["h"])].append((t, domain))
    # Condition the entire disclosed category once. Its contributions to
    # both area sums must be invariant for this factorization.
    import itertools

    if np.prod([len(p) for t, p in by[0]], dtype=float) > 200000 or not by[0]:
        return
    combos = np.array(list(itertools.product(*(p for t, p in by[0]))), dtype=np.uint16)
    goal = cats[0].goal(combos.shape[1])
    combos = combos[PRICE[combos].sum(1) == goal]
    if not len(combos):
        return
    cw = rate[combos].prod(1)
    base = combos[rng.choice(len(cw), n, p=cw / cw.sum())]
    parts = [base]
    visible = [t for t, p in by[0]]
    free = free_mask(tiles)
    for a in (1, 2):
        used = AREA[combos] == a
        totals = (PRICE[combos] * used).sum(1)
        if np.ptp(totals):
            return
        # Include singleton slots for their exact contributions to this size.
        known = [np.array([i]) for i in combos[0][used[0]]]
        pools = known + [p for t, p in by[a]]
        block = subtotal(
            sizes[a],
            pools,
            np.flatnonzero(hidden & (AREA == a)),
            rate,
            n,
            rng,
            min(22, free.bit_count() // a),
        )
        if block is None:
            return
        parts.append(block[:, len(known) :])
    columns = list(range(len(visible)))
    start = len(visible)
    for a in (1, 2):
        visible.extend(t for t, p in by[a])
        columns.extend(range(start, start + len(by[a])))
        start += parts[a].shape[1]
    for t, p in by[3]:
        columns.append(start)
        start += 1
        visible.append(t)
        parts.append(rng.choice(p, (n, 1), p=rate[p] / rate[p].sum()))
    ids = np.column_stack(parts)
    large = hidden & (AREA > 2)
    ind, special, b = CAT == other, GRADE == grade, GRADE == "B"
    weight = np.ones(n)
    for mask, exact in [(b, True), (ind & special, False)]:
        pool = np.flatnonzero(large & mask)
        mu = float(rate[pool].sum())
        if exact:
            count = int(plan.facts[8203]) - b[ids].sum(1)
            weight *= np.array([poisson(mu, k) for k in range(121)])[
                np.clip(count, 0, 120)
            ] * (count >= 0)
        else:
            count = rng.poisson(mu, n)
        if not mu:
            weight[count != 0] = 0
            continue
        width = min(30, int(count.max(initial=0)))
        weight[count > width] = 0
        extra = rng.choice(pool, (n, width), p=rate[pool] / mu)
        extra[np.arange(width) >= count[:, None]] = EMPTY
        ids = np.column_stack((ids, extra))
    for scope, mask, group in [
        (cats[1], ind, ind & ~special & ~b),
        (grades[0], special, special & ~ind),
    ]:
        keep = weight > 0
        if debug is not None:
            debug.append(int(keep.sum()))
        if not keep.any():
            return
        ids, weight = ids[keep], weight[keep]
        pool = np.flatnonzero(large & group)
        if not len(pool):
            return
        answer = suffix(scope, pool, rate, ids, mask, 16, rng)
        if answer is None:
            return
        block, mass = answer
        weight *= mass
        ids = np.column_stack((ids, block))
    keep = weight > 0
    ids, weight = ids[keep], weight[keep]
    if not len(ids):
        return
    # Delay unobserved, unconstrained large items until both residuals fit.
    pool = np.flatnonzero(large & ~(b | ind | special))
    mu = float(rate[pool].sum())
    if mu:
        spare = 120 - AREA[ids].sum(1)
        avg = rate[pool] @ AREA[pool] / mu
        proposal = np.clip((layout.occupancy[0] - 120 + spare) / avg, 0.35, mu)
        count = rng.poisson(proposal)
        weight *= np.exp(proposal - mu) * (mu / proposal) ** count
        width = int(count.max())
        extra = rng.choice(pool, (len(ids), width), p=rate[pool] / mu)
        extra[np.arange(width) >= count[:, None]] = EMPTY
        ids = np.column_stack((ids, extra))
    area = AREA[ids].sum(1)
    mu, sd = layout.occupancy
    weight *= np.exp(-0.5 * ((area - mu) / sd) ** 2)
    keep = np.flatnonzero((weight > 0) & (area <= 120))
    if debug is not None:
        debug.append(len(keep))
    if not len(keep):
        return
    order = columns + [i for i in range(ids.shape[1]) if i not in columns]
    ids = ids[keep][:, order]
    at = np.full(ids.shape, -1, np.int16)
    at[:, : len(columns)] = [t["x"] + 12 * t["y"] for t in visible]
    accepted = []
    for i, row in enumerate(ids):
        if not i % 32:
            checkpoint()
        space = free
        for j in np.argsort(-AREA[row[len(columns) :]]) + len(columns):
            if row[j] == EMPTY:
                break
            w, h = ITEMS[row[j]][2:4]
            bits = positions(space, w, h)
            if not bits:
                break
            # Choose a corner of the remaining space. This reduces
            # fragmentation compared with independent random origins.
            loc = (
                (bits & -bits).bit_length() - 1
                if py.randrange(2)
                else bits.bit_length() - 1
            )
            at[i, j] = loc
            space ^= rect(loc % 12, loc // 12, w, h)
        if (at[i] >= 0).sum() == (row != EMPTY).sum():
            accepted.append(i)
    if debug is not None:
        debug.append(len(accepted))
    if not accepted:
        return
    ix = np.array(accepted)
    w = weight[keep[ix]]
    return ids[ix], w, at[ix]


def propose(layout, tiles, plan, seed, samples):
    if len(plan.scopes) != 5 or not getattr(layout, "complete_categories", None):
        return
    blocks = []
    chunks = 8 if samples <= 896 else 12
    for sub in np.random.SeedSequence(seed).spawn(chunks):
        batch = attempt(layout, tiles, plan, int(sub.generate_state(1)[0]), 32768)
        if batch is not None:
            blocks.append(batch)
    if not blocks:
        return
    width = max(x.shape[1] for x, w, a in blocks)
    ids = np.concatenate(
        [
            np.pad(x, ((0, 0), (0, width - x.shape[1])), constant_values=EMPTY)
            for x, w, a in blocks
        ]
    )
    at = np.concatenate(
        [
            np.pad(a, ((0, 0), (0, width - a.shape[1])), constant_values=-1)
            for x, w, a in blocks
        ]
    )
    weight = np.concatenate([w for x, w, a in blocks])
    # Downstream uses blocks of twelve. Shuffle independent lines into
    # conservative blocks. Never duplicate or resample a high-weight row.
    order = np.random.default_rng(seed).permutation(len(ids))[: len(ids) // 12 * 12]
    if len(order) < 60:
        return
    weight = weight[order]
    return ids[order], weight / weight.sum(), at[order]
