"""Recover an open board after exact quality and category prices collapse.

With a category subtotal a slot's quality need not be sampled before its
membership is resolved. Keep an uncoloured footprint as such, solve the
category, then eliminate optional grade memberships from remaining pools.
The posterior count correction is shared with the two-size intersection.
"""

from __future__ import annotations

from math import comb
from random import Random

import numpy as np
from game_rules import GRADES

from .conditioned import Budget, Grades
from .counts import normalized
from .coupled import Pilot
from .price_guide import Particles
from .venue import SHAPES


def orientation_mixture(layout, pi):
    """Within grade, give each oriented shape one vote, then preserve ID odds.

    This alternative packing prior is recorded on recovered posteriors. All
    catalogue weights, quality profiles and occupancy come from this venue.
    """
    freq = np.zeros(len(layout.items))
    for i, g in enumerate(GRADES):
        domains = layout.pool(g)
        for row in domains:
            codes = list(row[4])
            # Known anchors can belong to a grade with zero further draws.
            freq[codes] = (pi[i] or 1.0) * layout.freq[codes] / (len(domains) * row[3])
    return freq


def project(layout, law, reserved, need, free, minimum, total, n, seed, proposal):
    mu = law.means()
    valid = np.array([np.any(a[:, 1:]) for a in law.axes])
    if not valid.any():
        raise Budget
    pi = normalized(np.where(valid, mu + 0.1, 0.0)).tolist()
    freq = orientation_mixture(layout, pi)
    prior = Grades(law)
    pilot = Pilot(
        law, prior.base, freq, tuple(pi), frozenset(x[1] for x in reserved), True
    )

    def pool(wh, cat=None):
        codes = tuple(
            id_
            for i, g in enumerate(GRADES)
            if pi[i]
            for row in layout.pool(g, cat, wh)
            for id_ in row[4]
        )
        return (None, None, None, None, codes)

    fixed = reserved.copy()
    for _, cat, x, y, wh in need:
        if not wh:
            raise Budget
        values = pool(wh, cat)
        if not values[4]:
            raise Budget
        fixed.append((values, x + 12 * y))
    domains = [pool(s) for s in SHAPES]
    mix = [float(freq[list(d[4])].sum()) for d in domains]
    rng = Random(seed + 55337)
    # The expanded budget is spent on cheap geometry particles, not 12
    # independent copies of every high-dimensional catalogue convolution.
    m = max(1, n // 4)
    paths = Particles(
        layout,
        free,
        mix,
        0,
        lambda s, _: s,
        None,
        sum(mu) - len(need),
        len(fixed),
        m * 16,
        rng,
    )
    raw = {}
    for length, candidates in paths.paths.items():
        k = length + len(need)
        if k < minimum or total is not None and total != k or k >= len(prior.base):
            continue
        coefficient = prior.base[k] / comb(length + len(fixed), length)
        prev = 0.0
        for cumulative, path in candidates:
            w = (cumulative - prev) * coefficient
            prev = cumulative
            if w > 0:
                raw[path] = raw.get(path, 0.0) + w
    if not raw:
        raise Budget
    keys = list(raw)
    prob = normalized(np.array(list(raw.values())))
    cdf = prob.cumsum()
    cdf[-1] = 1.0
    selected = np.searchsorted(cdf, (np.arange(m) + rng.random()) / m, side="right")
    plans = [fixed + [(domains[s], pos) for s, pos in keys[i]] for i in selected]
    proposal.update(
        pilot=pilot,
        ordered=True,
        gradeGuide=dict(
            proposals=paths.nterms,
            distinct=len(set(selected.tolist())),
            paths=m,
            shapePrior="equal-orientation",
            resamples=paths.rounds,
        ),
    )
    return plans, np.ones(m)


def effective(post):
    """Count repeated price parents and resampled geometric ancestors once."""
    at = post["at"][::12]
    src = post["source"]
    # Both the position and the orientation are part of a physical layout.
    from game_rules import ITEMS

    shape = np.array([w * 10 + h for _, _, w, h, _ in ITEMS] + [0], int)[src.ids[::12]]
    code = np.sort(100 * at.astype(int) + shape, axis=1)
    _, inverse = np.unique(code, axis=0, return_inverse=True)
    w = post["w"]
    parents = w.reshape(-1, 4).sum(1)
    paths = np.bincount(inverse.ravel(), weights=w.reshape(-1, 12).sum(1))
    post["layouts"] = min(post["layouts"], round(1.0 / float(paths @ paths)))
    post["ess"] = min(post["ess"], round(1.0 / float(parents @ parents)))


def batches(scope, groups, buckets, out, ratio, rng):
    """Split only the working set, never the set of allowed price sums."""
    from .constraints import Limit
    from .mean_lattice import draw_mean, line

    if line(scope, out.shape[1]) is None:
        raise Limit
    # draw_mean checks the full memory requirement before drawing anything.
    # Split an over-budget group without invalidating the earlier draws.
    work = [groups]
    passes = 0
    while work:
        queue = work.pop()
        passes += 1
        if passes > 64:
            raise Limit
        if draw_mean(scope, queue, buckets, out, ratio, rng) is not None:
            continue
        if len(queue) < 2:
            raise Limit
        items = list(queue.items())
        split = len(items) // 2
        work.extend([dict(items[split:]), dict(items[:split])])
    return out, ratio
