"""Typed bridge for the ordered tiling kernel. Keep model policy in Python."""

import ctypes as ct
from random import Random

import numpy as np

from . import kernels
from .conditioned import Budget
from .ordered import ORIGINS
from .work import checkpoint

CHECK = ct.CFUNCTYPE(ct.c_int)
LOW = (1 << 64) - 1
PAIRS = tuple((s, p) for p in range(120) for s in range(256))


def generate(
    population, rng, label, mix, transitions, pivot, deferred, shape, compact=False
):
    fn = getattr(kernels.lib, "particle_layout_mass", None)
    if not kernels.enabled() or fn is None or type(rng) is not Random:
        return None
    ver, words, gauss = rng.getstate()
    n = len(population)
    if ver != 3 or len(words) != 625 or not 0 < n < 2**31 or len(ORIGINS) != 120:
        return None
    offsets = [0]
    moves = []
    for pos, choices in enumerate(ORIGINS):
        if len(choices) > 32:
            return None
        for s, bits in choices:
            if not 0 <= s < 256 or bits.bit_length() > 120 or not bits & (1 << pos):
                return None
            code = label(s, bits)
            if code is None or not mix[code]:
                continue
            unit = 1.0 / mix[code] if s in pivot and not deferred else 1.0
            moves.append(
                (bits & LOW, bits >> 64, transitions[code], unit, s, int(s in pivot))
            )
        offsets.append(len(moves))
    edges = np.array(moves, dtype="u8,u8,f8,f8,u8,u8")
    starts = np.array(offsets, np.uint64)
    state = np.array(words, np.uint32)
    rows = np.zeros((2, n, 36), np.uint64)
    rows[0, :, :2] = [(m & LOW, m >> 64) for m, *_ in population]
    if np.any(rows[0, :, 1] >= 1 << 56):
        raise ValueError("mask outside board")
    rows[0, :, 2:4].view(np.float64).fill(1.0)
    memo = np.zeros((65536, 3), np.uint64)
    seen = np.zeros((65536, 2), np.uint64)
    stats = np.zeros(4, np.uint64)
    errors = []

    @CHECK
    def stop():
        try:
            checkpoint()
            return 0
        except BaseException as e:  # noqa: BLE001 - propagate after returning across the C ABI
            errors.append(e)
            return 1

    ptr = ct.c_void_p
    fn.argtypes = [ptr, ct.c_size_t, ptr, ptr, ptr, ct.c_double, ptr, ptr, ptr, CHECK]
    fn.restype = ct.c_int
    count = fn(
        rows.ctypes.data,
        n,
        edges.ctypes.data,
        starts.ctypes.data,
        state.ctypes.data,
        shape if not deferred else 1.0,
        memo.ctypes.data,
        seen.ctypes.data,
        stats.ctypes.data,
        stop,
    )
    if errors:
        raise errors[0]
    rng.setstate((ver, tuple(state.tolist()), gauss))
    if count <= 0:
        raise Budget
    side, resets, nodes = stats[:3].tolist()
    normalizer = float(stats.view(np.float64)[3])
    if compact:
        # Neutral tilings carry no price pivot. Preserve the original
        # two-byte (shape, position) representation until grade assignment.
        live = rows[side, :count]
        raw = memoryview(live).cast("B")
        stride = live.strides[0]
        start = 6 * rows.itemsize
        lengths = live[:, 4].tolist()
        weights = live[:, 2].view(np.float64).tolist()
        result = []
        for i, length in enumerate(lengths):
            offset = i * stride + start
            path = bytes(raw[offset : offset + 2 * length])
            result.append((0, path, weights[i], 0, 1.0))
        return result, resets, nodes, normalizer
    result = []
    for row in rows[side, :count]:
        w, factor = row[2:4].view(np.float64).tolist()
        path = tuple(
            map(PAIRS.__getitem__, row[6:].view(np.uint16)[: int(row[4])].tolist())
        )
        result.append((0, path, w, int(row[5]), factor))
    return result, resets, nodes, normalizer
