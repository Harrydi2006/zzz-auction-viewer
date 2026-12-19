"""Cheap necessary conditions shared by the grid tracker and the sampler.

Failure is a proof of a contradiction. Success alone is never a valuation.
The full item solver still checks category labels, pins and intersections.
"""

from functools import lru_cache
from game_rules import ITEMS, GRADES
from grid_geometry import free_mask


def count_limits(facts):
    # A reported two-decimal mean of positive, 50-coin-multiple prices
    # constrains the integer number of items even before prices are drawn.
    limits = {}
    for key, area in SIZE_MEAN.items():
        if key not in facts:
            continue
        value = facts[key]
        limits[area] = (
            [
                n
                for n in range(1, 120 // area + 1)
                if abs(round(n * value / 50) * 50 - n * value) <= 0.0051 * n
            ]
            if value
            else [0]
        )
    return limits


SIZE_MEAN = {8515: 1, 8516: 2, 8518: 4, 8519: 6}


@lru_cache(128)
def span(grades, area, width=0):
    values = [
        p
        for g, c, w, h, p in ITEMS
        if g in grades and w * h == area and (not width or w == width)
    ]
    return (min(values), max(values)) if values else None


def conflicts(tiles, closed, facts):
    """Ignore extra objects outside the guaranteed reveal. This widens bounds."""
    high = facts.get(8001, GRADES[-1])
    grades = GRADES[: GRADES.index(high) + 1] if high in tuple(GRADES) else GRADES
    for g in closed:
        j = GRADES.index(g)
        group = [t for t in tiles if t["q"] == g]
        if group and g not in grades:
            return True
        area = sum(t["w"] * t["h"] for t in group)
        if j and 8101 + j in facts and area != facts[8101 + j]:
            return True
        if 8202 + j in facts:
            extra = sum(t["w"] * t["h"] - 1 for t in group if t.get("region"))
            if not len(group) <= facts[8202 + j] <= len(group) + extra:
                return True
    if not SIZE_MEAN.keys() & facts.keys() or any(t.get("region") for t in tiles):
        return False
    hidden = "".join(
        g for g in grades if g not in closed and facts.get(8202 + GRADES.index(g)) != 0
    )
    free = free_mask(tiles).bit_count()
    limits = count_limits(facts)
    for key, area in SIZE_MEAN.items():
        if key not in facts:
            continue
        costs = [span(t["q"], area, t["w"]) for t in tiles if t["w"] * t["h"] == area]
        if not all(costs):
            return True
        floor = sum(v[0] for v in costs)
        ceiling = sum(v[1] for v in costs)
        added = span(hidden, area)
        for n in limits[area]:
            remaining = n - len(costs)
            if remaining < 0 or remaining * area > free or remaining and not added:
                continue
            lo, hi = added or (0, 0)
            total = 50 * round(facts[key] * n / 50)
            if floor + remaining * lo <= total <= ceiling + remaining * hi:
                break
        else:
            return True
    return False
