"""Batched NumPy sort with a native rectangle placement loop."""

from . import kernels
import ctypes as ct
import numpy as np
from valuation import group_search as gs
from valuation.spatial import starts, rect, checkpoint

native_batches = 0
fn = getattr(kernels.lib, "place_rectangles", None)
if fn:
    fn.argtypes = [ct.c_size_t] * 5 + [ct.c_void_p] * 8
    fn.restype = None


def bits(x):
    x = int(x)
    assert 0 <= x < 1 << 120
    return x & ((1 << 64) - 1), x >> 64


shape = np.array(
    [[w, h, *bits(starts(w, h)), *bits(rect(0, 0, w, h))] for w, h in gs.SHAPES]
    + [[0] * 6],
    np.uint64,
)


def place(tiles, marks, free, ids, rng):
    rows, cols = ids.shape
    if not fn or not kernels.enabled() or not rows or not len(tiles) <= cols < 65536:
        return None
    if ids.size and (ids.min() < 0 or ids.max() >= len(shape)):
        return None
    ids = np.ascontiguousarray(ids, np.uint16)
    at = np.full((rows, cols), -1, np.int16)
    at[:, : len(tiles)] = [t["x"] + 12 * t["y"] for t in tiles]
    keep = np.zeros(rows, np.uint8)
    known = np.array(list(marks), dtype=np.intp)
    allowed = np.zeros((len(tiles), len(shape), 2), np.uint64)
    for j in known:
        assert 0 <= j < len(tiles) and 0 <= at[0, j] < 120
        for k, wh in enumerate(gs.SHAPES):
            if wh in marks[j]:
                allowed[j, k] = bits(marks[j][wh])
    m = len(known)
    first = known[np.argsort(-gs.AREA[ids[:, known]], axis=1, kind="stable")]
    hidden = np.argsort(-gs.AREA[ids[:, len(tiles) :]], axis=1) + len(tiles)
    order = np.ascontiguousarray(np.column_stack((first, hidden)), np.uint16)
    version, words, gauss = rng.getstate()
    assert version == 3 and len(words) == 625
    state = np.array(words, np.uint32)
    mask = np.array(bits(free), np.uint64)
    for i in range(0, rows, 512):
        checkpoint()
        fn(
            min(512, rows - i),
            cols,
            order.shape[1],
            m,
            len(shape),
            *(
                a.ctypes.data
                for a in (
                    mask,
                    ids[i:],
                    order[i:],
                    shape,
                    allowed,
                    state,
                    at[i:],
                    keep[i:],
                )
            ),
        )
    global native_batches
    native_batches += 1
    rng.setstate((version, tuple(map(int, state)), gauss))
    return np.flatnonzero(keep), at
