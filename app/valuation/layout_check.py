"""Independently certify the geometry of a recovered layout proposal."""

from functools import lru_cache

import numpy as np
from game_rules import ITEMS
from grid_geometry import H, W

from .venue import SHAPES, SIZE
from .work import checkpoint


@lru_cache(1)
def _masks():
    # Two words per rectangle. An invalid origin has a zero mask.
    lo, hi = np.zeros((2, len(SHAPES) + 1, H * W + 1), dtype=np.uint64)
    for s, (w, h) in enumerate(SHAPES):
        shape = sum(1 << (x + W * y) for x in range(w) for y in range(h))
        for k in range(W * H):
            if k % W + w <= W and k // W + h <= H:
                m = shape << k
                lo[s, k] = m & ((1 << 64) - 1)
                hi[s, k] = m >> 64
    return lo, hi


def packed(post):
    """Require every positive candidate to cover exactly [0, sum(area))."""
    src = post.get("source")
    at = post.get("at")
    if src is None or at is None or at.shape != src.ids.shape:
        return False
    lo, hi = _masks()
    sizes = np.r_[SIZE, len(SHAPES)]
    prefix = np.array([((1 << k) - 1) for k in range(65)], np.uint64)
    rows = np.flatnonzero(post["w"] > 0)
    for start in range(0, len(rows), 2048):
        checkpoint()
        ix = rows[start : start + 2048]
        pos = at[ix]
        ids = src.ids[ix]
        area = src.area[ix]
        if (
            np.any((ids == len(ITEMS)) != (pos == -1))
            or np.any((pos < -1) | (pos >= W * H))
            or np.any(area > W * H)
            or np.any(area <= 0)
        ):
            return False
        s = sizes[ids]
        for table, n in ((lo, area.clip(max=64)), (hi, (area - 64).clip(min=0))):
            if np.any(np.bitwise_or.reduce(table[s, pos], axis=1) != prefix[n]):
                return False
    return bool(len(rows))
