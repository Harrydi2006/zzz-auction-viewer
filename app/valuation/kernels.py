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


class ResidualFallback(Exception):
    """Native workspace exhausted. Restart the reference with the same RNG."""


class Residual:
    """Per-solve suffix cache. No Python pointers are kept after a call."""

    def __init__(self, specs, buckets, limit, guide, budget):
        from .work import checkpoint

        self.fn = lib.residual_prices
        stop_type = ct.CFUNCTYPE(ct.c_int)
        self.fn.argtypes = [ct.c_void_p] * 7 + [stop_type]
        self.fn.restype = ct.c_int
        errors = self.errors = []

        @stop_type
        def stop():
            try:
                checkpoint()
            except BaseException as exc:
                errors.append(exc)
                return 1
            return 0

        self.stop = stop
        offsets = {}
        self.options = []
        for pool, (_, choices) in buckets.items():
            begin = len(self.options)
            self.options.extend(choices)
            offsets[pool] = begin, len(self.options)
        edges = np.asarray(
            [(d, pr) for d, pr, _, _ in self.options], np.float64
        ).reshape(-1, 2)
        nodes = [(0, 0, 0, 0)]
        index = {}
        self.roots = {}
        stride = 2
        for spec, goals in specs:
            if len(spec) > 120 or any(
                n < -1 or n > len(spec) or s < 0 for n, s in goals
            ):
                raise ResidualFallback
            stride = max(stride, max(n for n, _ in goals) + 2)
            tail = 0
            for pool in reversed(spec):
                key = pool, tail
                if key not in index:
                    index[key] = len(nodes)
                    nodes.append((tail, nodes[tail][1] + 1, *offsets[pool]))
                tail = index[key]
            self.roots[spec] = tail
        # Residual keys have 19 sum bits, 24 state bits and 21 epoch bits.
        # Never allocate the dense state x sum product. Cap the bitmap arena
        # at 64 MiB and the hash at 32 MiB, sizing down for small problems.
        states = len(nodes) * stride
        if (
            states > 2**21
            or not 0 <= limit < 2**19
            or not 0 < budget <= 1500000
            or len(edges) >= 2**32
            or len(specs) >= 2**21
        ):
            raise ResidualFallback
        spans = np.zeros((states, 4), np.uint32)
        words = min(8 * 1024 * 1024, states * (1 + limit // 64))
        arena = np.zeros(words, np.uint64)
        # Each new memo entry consumes a unit of budget. Keep at least
        # one empty slot even if every possible state is explored.
        bound = min(1500000, int(states * (limit + 1)))
        capacity = min(2**21, 1 << (2 * bound).bit_length())
        memo = np.zeros((capacity, 2), np.uint64)
        arena[0] = 1
        spans[1, 2] = 1
        self.head = np.array(
            [
                len(nodes),
                len(edges),
                stride,
                limit,
                budget,
                len(arena),
                1,
                1,
                len(memo),
                0,
                guide,
                0,
                0,
            ],
            np.int64,
        )
        self.bufs = self.head, np.asarray(nodes, np.uint32), edges, spans, arena, memo
        self.args = tuple(a.ctypes.data for a in self.bufs)

    def run(self, root, data):
        from .constraints import Limit

        if (
            data.ndim != 2
            or data.dtype != np.float64
            or not data.flags.c_contiguous
            or not data.flags.writeable
            or not 0 <= root < self.head[0]
            or data.shape[1] not in (3, 3 + int(self.bufs[1][root, 1]))
        ):
            raise ResidualFallback
        self.head[9] = root
        self.head[11:] = data.shape
        status = self.fn(*self.args, data.ctypes.data, self.stop)
        if self.errors:
            raise self.errors[0]
        if status == 1:
            raise Limit
        if status:
            raise ResidualFallback

    def evaluate(self, spec, goals, reset):
        if reset and self.head[4] < 500000:
            self.head[4] = 1500000
            self.head[6] = 1
            self.head[7] += 1
        values = np.empty((len(goals), 3), np.float64)
        values[:, :2] = goals
        self.run(self.roots[spec], values)
        return values[:, 2].tolist()

    def sample(self, spec, goals, rows, draws, cdf, mix, out, ratio):
        from bisect import bisect_right

        data = np.empty((len(rows), 3 + len(spec)), np.float64)
        data[:, 3:] = draws[:, 1::2]
        for row, u in zip(data, draws):
            k = bisect_right(cdf, u[0] if mix is not None else u[0] * cdf[-1])
            if k >= len(goals):
                raise ResidualFallback
            row[:2] = goals[k]
            row[2] = 1.0 / mix[k] if mix is not None else cdf[-1]
        if spec:
            self.run(self.roots[spec], data)
        for (i, cols), row, u in zip(rows, data.tolist(), draws.tolist()):
            ratio[i] = row[2]
            for col, idx, draw in zip(cols, row[3:], u[2::2]):
                _, _, codes, dist = self.options[int(idx)]
                out[i, col] = codes[bisect_right(dist, draw * dist[-1])]
