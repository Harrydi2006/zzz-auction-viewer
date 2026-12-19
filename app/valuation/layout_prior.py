"""Empirical length priors for wealthy-room layout proposals."""

from collections import defaultdict
from math import exp
import numpy as np
from .conditioned import Budget, Grades
from .price_guide import Particles
from .venue import SHAPES


def restore_counts(paths, weights, law):
    """Preserve the pre-board count marginal while weighting packing within each count."""

    counts = np.fromiter(map(len, paths), dtype=int)
    w = np.asarray(weights, dtype=float)
    prior = Grades(law).base
    totals = np.bincount(counts, weights=w)
    scale = np.divide(
        prior[counts], totals[counts], out=np.zeros_like(w), where=totals[counts] > 0
    )
    adjusted = w * scale
    return adjusted if adjusted.sum() > 0 else weights


def stratified_paths(
    layout, free, mix, required, code, mu, need, visible, n, rng, hist
):
    """Sample orientations within a length before using the count likelihood.

    The second proposal favours larger rectangles. Its rate is a search
    parameter, not the probability of an item. Both strata share the old
    particle budget. The area likelihood is a moment approximation.
    """
    support = defaultdict(float)
    rates = (1.0, 0.075)
    for rate in rates:
        try:
            particles = Particles(
                layout,
                free,
                [v * rate for v in mix],
                required,
                code,
                None,
                mu.sum() - len(need),
                visible,
                3 * n // len(rates),
                rng,
            )
        except Budget:
            continue
        batch = defaultdict(float)
        for length, parts in particles.paths.items():
            k = length + len(need)
            if k >= len(hist.base) or not hist.base[k]:
                continue
            # Rate and combinatorial terms are constant at each length and
            # cancel during normalization within a stratum.
            prev = 0.0
            for val, path in parts:
                m = val - prev
                prev = val
                if m:
                    batch[path] += m
        if batch:
            # Conditional on count, use catalogue path likelihoods. Mix
            # within each supported count, preserving the prior only once.
            totals = defaultdict(float)
            for path, w in batch.items():
                totals[len(path)] += w
            for path, w in batch.items():
                support[path] += w / totals[len(path)]

    if support:
        totals = defaultdict(float)
        for path, w in support.items():
            totals[len(path)] += w
        p = sum(mix[: len(SHAPES)])
        for path, w in support.items():
            length = len(path)
            support[path] = (
                w / totals[length] * hist.base[length + len(need)] * p**length
            )
        # At the same total area, condition count on the amount of free space.
        # The distribution of occupied area is already encoded by the tail.
        # Use residual area per item from the venue, not an independent second count draw.
        sizes = np.array([w * h for w, h in SHAPES])
        expected_area = layout.occupancy[0] / np.mean(np.sum(layout.profiles, axis=1))
        variance = max(
            1e-9, np.average((sizes - expected_area) ** 2, weights=mix[: len(sizes)])
        )

        for path in support:
            length = len(path)
            area = sum(sizes[s] for s, pos in path)
            if length:
                support[path] *= (
                    exp(
                        -0.5
                        * (area - expected_area * length) ** 2
                        / (variance * length)
                    )
                    / length**0.5
                )

    return support
