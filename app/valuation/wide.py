"""Room-local conditional sampler for large confirmed wealthy boards.

Draw plausible counts and prefix area, then sample shapes conditional on the
next free cell and residual capacity. This defines an approximate sequential
prior, not a uniform distribution on partitions. Discard unfinished boards.
"""

from math import ceil
from random import Random

from game_rules import GRADES
from grid_geometry import FULL, W

from .counts import CountPrior


def wide(
    layout, reserved, observed, closed, free, exact, lower, whole, feasible, n, seed
):
    law = CountPrior(layout, observed, exact, lower, feasible, free.bit_count())
    end = (FULL ^ free).bit_length()
    occupied = 120 - free.bit_count()
    areas = list(range(end, 121))
    rng = Random(seed)
    tries = 4 * n
    # Include the smallest possible extent even if occupancy is atypical.
    targets = rng.choices(
        areas, weights=[float(layout.occupancy_weight(a)) for a in areas], k=tries
    )
    pools = {}
    for j in range(len(closed), 5):
        items = layout.pool(GRADES[j])
        total = sum(o[3] for o in items)
        pools[j] = [(o, o[0] * o[1], o[3] / total) for o in items]
    biggest = max(a for group in pools.values() for _, a, _ in group)
    minimum = ceil((end - occupied) / biggest)
    draws = (
        law.draw(tries, minimum, None if whole is None else whole - sum(observed), seed)
        - observed
    )
    paths = []
    cache = {}
    for counts, target in zip(draws.tolist(), targets, strict=True):
        cells = target - occupied
        left = sum(counts)
        if not left <= cells <= left * biggest:
            continue
        space = free & ((1 << target) - 1)
        chosen = reserved.copy()
        while space and left:
            pos = (space & -space).bit_length() - 1
            key = pos % W, (space >> pos)
            if key not in cache:
                cache[key] = [
                    (j, o, a, p)
                    for j, group in pools.items()
                    for o, a, p in group
                    if key[0] + o[0] <= W and o[2] & key[1] == o[2]
                ]
            options = []
            cumulative = []
            mass = 0.0
            small = max(1, cells - (left - 1) * biggest)
            large = cells - left + 1
            # Highly fragmented cavities can only be covered by placing
            # larger pieces early. Preserve a chance of every fitting size.
            alpha = min(5, max(0, 3 * (cells / left - 1.65)))
            sizes = {a: a**alpha for a in (1, 2, 4, 6, 9, 12)}
            for j, o, a, p in cache[key]:
                if counts[j] and small <= a <= large:
                    # Prefer larger legal rectangles while coverage lags.
                    mass += counts[j] * p * sizes[a]
                    options.append((j, o, a))
                    cumulative.append(mass)
            if not options:
                break
            j, o, a = rng.choices(options, cum_weights=cumulative)[0]
            chosen.append((o, pos))
            space ^= o[2] << pos
            cells -= a
            counts[j] -= 1
            left -= 1
        if not space and not left:
            paths.append(chosen)
            if len(paths) == n:
                break
    if not paths:
        raise ValueError("没有与轮廓兼容的摆法")
    return paths, [1.0 / len(paths)] * len(paths), minimum


def calibrate(post, tiles, closed):
    """Match the price mixture to same-room neighbours on plain grade reveals.
    Only reweight actual candidates, never manufacture a price or a layout.
    """
    import numpy as np

    from .posterior import quantiles
    from .venue import wealthy_rows

    from profile_mode import LOCAL
    if LOCAL:
        from shadow_density import fitted
        from game_rules import WEALTHY
        model = fitted(WEALTHY.name)["wideKernel"]
        hist = np.asarray(model["hist"])
        ref = hist[:, :3]
        multiplicity = hist[:, 4]
        source_values = hist[:, 3] * 50000
        upper = model["maxValue"]
        width = model["width"]
    else:
        ref = wealthy_rows()
        multiplicity = 1
        source_values = ref[:, 6]
        upper = source_values.max()
        width = max(250000.0, 1.06 * source_values.std() * len(ref) ** (-0.2))
    d = len(closed)
    counts = np.array([sum(t.get("q") == g for t in tiles) for g in closed])
    delta = np.sqrt(ref[:, :d] + 0.375) - np.sqrt(counts + 0.375)
    prior = multiplicity * np.exp(-2 * (delta**2).sum(1))
    prior /= prior.sum()
    v, w = post["v"], post["w"]
    # Smooth both distributions with the same Gaussian kernel. A half tick
    # avoids singular ratios near a point mass. Unrepresented tails stay out.
    step = 50000
    grid = np.arange(0, max(v.max(), upper) + step, step)

    def density(x, mass):
        h = np.bincount(
            np.rint(x / step).astype(int), weights=mass, minlength=len(grid)
        )
        return np.exp(-0.5 * ((grid[:, None] - grid[h > 0]) / width) ** 2) @ h[h > 0]

    ratio = density(source_values, prior) / np.maximum(1e-12, density(v, w))
    new = w * np.interp(v, grid, ratio)
    if not new.sum():
        return
    new /= new.sum()
    mass = new.reshape(-1, 12).sum(1)
    post.update(
        w=new,
        q=quantiles(v, new, (0.1, 0.25, 0.5, 0.9)),
        ess=round(1 / float(new @ new)),
        layouts=round(1 / float(mass @ mass)),
    )
