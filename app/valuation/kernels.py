"""Optional x64 and Apple Silicon kernels. The Python implementation remains the reference."""

import ctypes as ct
import os
import sys
from pathlib import Path

import numpy as np

lib = None
mode = os.getenv("AUCTION_CPU", "auto")
avx = False
if sys.platform in ("win32", "darwin") and ct.sizeof(ct.c_void_p) == 8:
    try:
        lib = ct.CDLL(str(Path(__file__).with_name("auction_cpu.dylib" if sys.platform == "darwin" else "auction_cpu.dll")))
        ptr, size = ct.c_void_p, ct.c_size_t
        lib.backward.argtypes = [ptr, ptr, ptr, ptr, ct.c_int64, ptr, ptr, size, size]
        lib.summarize.argtypes = [ptr, ptr, ptr, size, size, ptr, ct.c_int]
        lib.polynomial.argtypes = [ptr, size, ptr, size, size, ptr, ptr, size, ct.c_int]
        lib.rank_slots.argtypes = [ptr, size, size, ptr, ptr]
        lib.summarize.restype = lib.polynomial.restype = lib.rank_slots.restype = None
        avx = bool(np._core._multiarray_umath.__cpu_features__.get("AVX2"))
    except (OSError, AttributeError):
        lib = None


def enabled():
    return lib is not None and mode != "python"


def summarize(q, a, v):
    if (
        not enabled()
        or q.ndim != 2
        or any(
            x.shape != q.shape or x.dtype != np.int64 or not x.flags.c_contiguous
            for x in (q, a, v)
        )
    ):
        return None
    out = np.zeros((len(q), 12), np.int64)
    lib.summarize(
        q.ctypes.data,
        a.ctypes.data,
        v.ctypes.data,
        *q.shape,
        out.ctypes.data,
        avx and mode != "scalar",
    )
    return out.T


def polynomial(out, v, stride, options, floor, d):
    if (
        not enabled()
        or len(v) < 16
        or out.ndim != 1
        or out.dtype != np.float64
        or not out.flags.c_contiguous
        or not out.flags.writeable
        or stride < 1
        or v.ndim != 1
        or v.dtype != np.float64
        or not v.flags.c_contiguous
    ):
        return False
    shifts = np.array([(x[0] - floor) // d for x in options], np.int64)
    prob = np.array([x[1] for x in options], np.float64)
    lib.polynomial(
        out.ctypes.data,
        len(out),
        v.ctypes.data,
        len(v),
        stride,
        shifts.ctypes.data,
        prob.ctypes.data,
        len(prob),
        avx and mode != "scalar",
    )
    return True


def ranked(keys):
    keys = np.ascontiguousarray(keys, dtype=np.int32)
    ranks = np.zeros_like(keys)
    cols = np.zeros_like(keys)
    lib.rank_slots(keys.ctypes.data, *keys.shape, ranks.ctypes.data, cols.ctypes.data)
    return ranks, cols


def backward(rows, fixed, left, right, goal, split, draws, out, ratio, z):
    if not enabled() or len(rows) < 24:
        return False
    steps, options, codes = [], [], []

    def add(col, side, tail, current, choices):
        first = len(options)
        for price, prob, ids, cdf in choices:
            if not ids or len(ids) != len(cdf):
                raise ValueError("invalid catalogue bucket")
            start = len(codes)
            codes.extend(zip(ids, cdf))
            options.append((price, prob, start, len(codes)))
        if first == len(options):
            raise ValueError("empty price options")
        steps.append((col, side, *tail, *current, first, len(options)))

    for col, choice in fixed:
        add(col, 2, (0, 1, 0, 0), (0, 1, 0, 0), [choice])
    for side, path in enumerate((left, right)):
        for col, choices, (offset, d, v), (base, stride, w) in path:
            if (
                d <= 0
                or stride <= 0
                or any(
                    a.dtype != np.float64 or not a.flags.c_contiguous for a in (v, w)
                )
            ):
                return False
            add(
                col,
                side,
                (offset, d, len(v), v.ctypes.data),
                (base, stride, len(w), w.ctypes.data),
                choices,
            )
    n = len(steps)
    if not n or draws.shape != (len(rows), 2 * n + 1):
        return False
    buf = [
        np.asarray(steps, np.int64),
        np.asarray(options, np.float64),
        np.asarray(codes, np.float64),
        np.ascontiguousarray(split, np.int64),
        np.ascontiguousarray(draws, np.float64),
        np.empty((len(rows), n), np.int64),
    ]
    if buf[3].shape != (len(rows),):
        return False
    a, b, c, d, u, result = [x.ctypes.data for x in buf]
    error = lib.backward(a, b, c, d, goal, u, result, len(rows), n)
    if error:
        raise ArithmeticError(f"invalid lattice path {error}")
    indices, columns = zip(*rows)
    ix = np.asarray(indices)
    out[ix[:, None], np.asarray(columns)] = buf[-1]
    ratio[ix] = z
    return True
