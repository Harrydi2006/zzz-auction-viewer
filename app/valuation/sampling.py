"""v112 batch interfaces. Random streams and catalogue probabilities stay local."""

import ctypes as ct
from random import Random

import numpy as np
from grid_geometry import W, rect

from . import kernels
from .conditioned import Budget
from .venue import SHAPES
from .work import checkpoint

active = True
P = ct.c_void_p
N = ct.c_size_t
STOP = ct.CFUNCTYPE(ct.c_int)


def kernel(name):
    if active and kernels.enabled():
        return getattr(kernels.lib, name, None)


def grades(
    indices,
    keys,
    counts,
    ratios,
    probs,
    draw,
    groups,
    mix,
    baseline,
    areas,
    reserved,
    required,
    code,
    rng,
    packed=False,
):
    fn = kernel("assign_grades")
    if (
        not fn
        or type(rng) is not Random
        or any(v < 0 or v > 120 for v in areas.values())
    ):
        return None
    version, words, gauss = rng.getstate()
    if version != 3 or len(words) != 625:
        return None
    n = len(indices)
    if counts.shape != (n, 5):
        return None
    items = []
    spec = []

    def add(opts, denom, area):
        row = [len(opts), area, denom, 0.0, 0.0, 0.0, 0.0, 0.0]
        values = [None] * 5
        for grade, item, q in opts:
            if q <= 0:
                return False
            row[grade + 3] = q
            values[grade] = item
        items.extend(values)
        spec.append(row)
        return True

    for i, opts in enumerate(groups):
        w, h = SHAPES[i % len(SHAPES)]
        if not add(opts, mix[i], w * h):
            return None
    prefix = []
    for opts, pos, d, area in baseline:
        prefix.append((len(spec), pos))
        if not add(opts, d, area):
            return None
    # Translate each distinct shape and origin once, retaining marker labels.
    lookup = {}

    def cell(pair):
        if pair not in lookup:
            s, pos = pair
            group = code(s, rect(pos % W, pos // W, *SHAPES[s])) if required else s
            lookup[pair] = (group, pos)
        return lookup[pair]

    if isinstance(keys[0], bytes):
        if any(not 0 <= g < 256 for g, _ in prefix):
            return None
        head = bytes(v for pair in prefix for v in pair)
        blocks = [head + keys[i] for i in indices.tolist()]
        offsets = np.zeros(n + 1, np.uintp)
        offsets[1:] = np.cumsum([len(b) // 2 for b in blocks])
        if np.diff(offsets).max() > 120:
            return None
        data = np.frombuffer(b"".join(blocks), np.uint8).reshape(-1, 2).astype(np.int32)
        if required:
            from .ordered import ORIGINS

            # Markers select a different catalogue for the same footprint.
            # Prefix codes are already fully resolved and cannot be shapes.
            mapping = np.broadcast_to(np.arange(256, dtype=np.int32), (120, 256)).copy()
            for pos, options in enumerate(ORIGINS):
                for shape, bits in options:
                    if bits & required:
                        mapped = code(shape, bits)
                        mapping[pos, shape] = -1 if mapped is None else mapped
            data[:, 0] = mapping[data[:, 1], data[:, 0]]
    else:
        cells = []
        offsets = [0]
        cache = {}
        for ix in indices.tolist():
            if ix not in cache:
                cache[ix] = prefix + list(map(cell, keys[ix]))
            if len(cache[ix]) > 120:
                return None
            cells.extend(cache[ix])
            offsets.append(len(cells))
        data = np.array(cells, np.int32).reshape(-1, 2)
    if len(data) and (data[:, 0].min() < 0 or data[:, 0].max() >= len(spec)):
        return None
    c = np.array(counts, np.int32, order="C", copy=True)
    w = np.ascontiguousarray(ratios * probs[indices] / draw[indices], np.float64)
    if w.shape != (n,):
        return None
    state = np.array(words, np.uint32)
    scratch = np.empty(5 * 121 * 121 * 2, np.uint64)
    if scratch.ctypes.data % 16:
        return None
    buffers = [
        np.array(spec, np.float64),
        data,
        np.array(offsets, np.uintp),
        c,
        np.array([areas.get(j, -1) for j in range(5)], np.int32),
        w,
        state,
        scratch,
    ]
    errors = []

    @STOP
    def stop():
        try:
            checkpoint()
        except BaseException as exc:  # noqa: BLE001 - rethrow outside callback
            errors.append(exc)
            return 1
        return 0

    fn.argtypes = [N, N] + [P] * 8 + [STOP]
    fn.restype = ct.c_int
    rc = fn(n, len(spec), *(a.ctypes.data for a in buffers), stop)
    if errors:
        raise errors[0]
    rng.setstate((version, tuple(state.tolist()), gauss))
    if rc:
        raise Budget
    if packed and kernel("stage_slots") and kernel("fill_items"):
        staged = stage(items, reserved, data, buffers[2], w)
        if staged is not None:
            return staged
    paths = []
    weights = []
    codes = data[:, 0].tolist()
    positions = data[:, 1].tolist()
    for i, mass in enumerate(w.tolist()):
        if mass:
            start, end = offsets[i : i + 2]
            paths.append(
                reserved
                + list(
                    zip(map(items.__getitem__, codes[start:end]), positions[start:end])
                )
            )
            weights.append(mass)
    if not paths:
        raise Budget
    return paths, weights


class Slots:
    def __init__(self, buckets, slots, positions, cols):
        self.buckets, self.slots, self.positions, self.cols = (
            buckets,
            slots,
            positions,
            cols,
        )


def stage(items, reserved, data, offsets, weights):
    keep = weights != 0
    kept = weights[keep]
    if not len(kept):
        raise Budget
    fixed = len(reserved)
    cols = fixed + int(np.diff(offsets)[keep].max())
    if not cols or len(data) < 128:
        return None
    prefix = np.array(
        [(len(items) + i, pos) for i, (_, pos) in enumerate(reserved)], np.int32
    )
    keys = items + [item for item, _ in reserved]
    lookup = {}
    pools = np.array(
        [
            lookup.setdefault(item[4], len(lookup)) if item is not None else -1
            for item in keys
        ],
        np.int32,
    )
    ranks = np.zeros(len(keys), np.int32)
    slots = np.zeros(len(kept) * cols, np.int32)
    positions = np.full(len(slots), -1, np.int16)
    fn = kernel("stage_slots")
    fn.argtypes = [N, N, P, P, P, P, N, P, N, P, P, P]
    fn.restype = ct.c_int
    result = fn(
        len(weights),
        cols,
        data.ctypes.data,
        offsets.ctypes.data,
        weights.ctypes.data,
        prefix.ctypes.data,
        fixed,
        pools.ctypes.data,
        len(keys),
        ranks.ctypes.data,
        slots.ctypes.data,
        positions.ctypes.data,
    )
    if result != len(kept):
        raise ArithmeticError("invalid grade slot")
    order = [None] * np.count_nonzero(ranks)
    for ids, idx in lookup.items():
        if ranks[idx]:
            order[ranks[idx] - 1] = ids
    return Slots(order, slots, positions, cols), kept


def materialize(layout, paths, weights, rep, seed, pilot):
    if isinstance(paths, Slots):
        result = fill(
            layout,
            paths.buckets,
            paths.slots,
            paths.positions,
            paths.cols,
            weights,
            rep,
            seed,
            pilot,
        )
        if result is None:
            raise ValueError("invalid item weights in packed layout")
        return result

    fn = kernel("fill_items")
    if not fn or not paths or rep < 1:
        return None
    cols = max(map(len, paths))
    if not cols:
        return None
    buckets = {}
    slots = []
    positions = []
    for path in paths:
        for item, pos in path:
            slots.append(buckets.setdefault(item[4], len(buckets) + 1))
            positions.append(pos)
        pad = cols - len(path)
        slots.extend([0] * pad)
        positions.extend([-1] * pad)
    slots = np.array(slots, np.int32)
    positions = np.array(positions, np.int16)
    return fill(layout, buckets, slots, positions, cols, weights, rep, seed, pilot)


def fill(layout, buckets, slots, positions, cols, weights, rep, seed, pilot):
    fn = kernel("fill_items")
    # Keep NumPy's exact pairwise normalization followed by sequential CDF.
    ids = []
    cdf = []
    offsets = [0, 0]
    freq = pilot.freq if pilot else layout.freq
    from .counts import stratify, quantile_grid
    balanced = rep > 1 and stratify(layout)
    for pool in buckets:
        if balanced:
            pool = sorted(pool, key=lambda i: layout.items[i][-1])
        if not pool:
            return None
        weight = freq[list(pool)]
        p = (weight / weight.sum()).astype(np.float64, copy=False).cumsum()
        if not p[-1] > 0 or not np.isfinite(p[-1]):
            return None
        cdf.extend((p / p[-1]).tolist())
        ids.extend(pool)
        offsets.append(len(ids))
    sizes = np.bincount(slots) * rep
    sizes[0] = 0
    cursor = np.array(sizes.cumsum() - sizes, np.uintp)
    rng = np.random.default_rng(20261213 + seed - 259831)
    # fill_items consumes rep consecutive uniforms per occupied slot.
    size = int(sizes.sum())
    draws = (quantile_grid(rng, (size // rep, rep)).ravel()
             if balanced else rng.random(size))
    out = np.full((len(weights) * rep, cols), layout.empty, np.uint16)
    loc = np.empty(out.shape, np.int16)
    buffers = [
        slots,
        positions,
        loc,
        np.array(offsets, np.uintp),
        np.array(ids, np.uint16),
        np.array(cdf, np.float64),
        cursor,
        draws,
        out,
    ]
    fn.argtypes = [N] * 3 + [P] * 9
    fn.restype = None
    fn(len(slots), cols, rep, *(a.ctypes.data for a in buffers))
    return out, np.repeat(np.array(weights), rep), loc


def exact_sum(groups, buckets, out, ratio, rng, max_goal, meta, pivot, *, dense=False):
    """Intern the suffix graph in reference order; Rust evaluates the full batch."""
    from math import gcd

    from .constraints import Limit

    fn = kernel("sum_plan")
    if not fn or not isinstance(rng, np.random.Generator):
        return None
    if any(len(goals) != 1 or goals[0][0] != -1 for pools, goals in groups):
        return None
    opts = []
    codes = []
    info = {}
    for pool in sorted({p for pools, _ in groups for p in pools}):
        first = len(opts)
        for price, pr, ids, dist in buckets[pool][1]:
            if not ids or len(ids) != len(dist) or price < 0:
                raise ValueError("invalid price bucket")
            begin = len(codes)
            codes.extend(zip(ids, dist))
            opts.append((price, pr, begin, len(codes)))
        if len(opts) == first:
            raise ValueError("empty price bucket")
        info[pool] = (first, len(opts))
    options = np.asarray(opts, np.float64)
    catalogue = np.asarray(codes, np.float64)
    fn.argtypes = [P, N, P, P, P, P, N] + [P] * 7 + [ct.c_int, STOP]
    fn.restype = ct.c_int64
    errors = []

    @STOP
    def stop():
        try:
            checkpoint()
        except BaseException as exc:  # noqa: BLE001 - raised after native return
            errors.append(exc)
            return 1
        return 0

    def execute():
        if not jobs:
            return
        checkpoint()
        # Pre-draw an upper bound; restore unused tail for unsupported goals.
        saved = rng.bit_generator.state
        tape = rng.random(draw_count)
        result = np.empty(out_count, np.int64)
        mass = np.zeros(len(jobs))
        graph = np.asarray(nodes, np.uintp)
        tasks = np.asarray(jobs, np.uintp)
        buffers = [
            np.asarray(steps, np.uintp),
            np.empty((max_cols, 12), np.int64),
            np.empty(max_len),
            np.empty(max_rows, np.int64),
            tape,
            result,
            mass,
        ]
        arena = np.zeros(allocated)
        used = fn(
            graph.ctypes.data,
            len(nodes),
            arena.ctypes.data,
            options.ctypes.data,
            catalogue.ctypes.data,
            tasks.ctypes.data,
            len(jobs),
            *(a.ctypes.data for a in buffers),
            kernels.avx and kernels.mode != "scalar",
            stop,
        )
        if errors:
            raise errors[0]
        if used < 0:
            raise ArithmeticError(f"native price path {used}")
        if used != draw_count:
            rng.bit_generator.state = saved
            rng.random(used)
        for rows, job, z in zip(dest, jobs, mass):
            if not z:
                continue
            width, n, start = job[4:]
            ids, cols = zip(*rows)
            ix = np.asarray(ids)
            if width:
                out[ix[:, None], np.asarray(cols)] = result[
                    start : start + n * width
                ].reshape(n, width)
            ratio[ix] = z

    def build(side, order):
        nonlocal allocated, max_len
        if not dense:
            order.sort(key=lambda pair: (meta[pair[0]][1], -meta[pair[0]][2], pair[0]))
        child = 0
        path = []
        for pool, col in reversed(order):
            key = (pool, child)
            idx = cache.get(key)
            if idx is None:
                floor, inc, width = meta[pool]
                _, size, base, g = nodes[child][:4]
                d = gcd(inc, g if child else 0)
                lo = base + floor
                length = min(
                    (max_goal - lo) // d + 1, 1 + (width + (size - 1) * g) // d
                )
                if length < 1:
                    raise ArithmeticError("residual below floor")
                idx = cache[key] = len(nodes)
                nodes.append((allocated, length, lo, d, child, *info[pool]))
                allocated += length
                max_len = max(length, max_len)
                if allocated - 1 > (12500000 if dense else 16000000):
                    raise Limit
            child = idx
            path.append((col, side, child, 0))
        steps.extend(reversed(path))
        return child

    jobs = []
    allocated = 1
    for (pools, goals), rows in groups.items():
        if not jobs or (
            allocated - 1 + (1 + max_goal) * len(pools) > 12500000
            if dense
            else allocated > 5500001
        ):
            execute()
            nodes = [(0, 1, 0, 1, 0, 0, 0)]
            cache = {}
            jobs = []
            steps = []
            dest = []
            allocated = max_len = 1
            max_cols = max_rows = draw_count = out_count = 0
        goal = goals[0][1]
        if sum(meta[p][0] for p in pools) > goal:
            continue
        start = len(steps)
        a = []
        b = []
        for col, p in enumerate(pools):
            lo, d, _ = meta[p]
            if not d:
                goal -= lo
                steps.append((col, 2, 0, info[p][0]))
            else:
                (a if dense or d % pivot else b).append((p, col))
        left = build(0, a)
        right = build(1, b)
        width, n = len(pools), len(rows)
        jobs.append((left, right, goal, start, width, n, out_count))
        dest.append(rows)
        max_cols = max(width, max_cols)
        max_rows = max(n, max_rows)
        draw_count += n * (2 * width + 1)
        out_count += n * width
    execute()
    return out, ratio
