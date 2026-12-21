"""Pre-bid position residual. Keep the sampled distribution and its interval intact."""

from dataclasses import dataclass

import numpy as np

M = 1e6


def base_features(mean, quantiles, ts, closed, facts):
    q = np.asarray(quantiles) / M
    ev = mean / M
    f = {str(k): v for k, v in dict(facts).items()}

    def area(t):
        return t.get("w", 0) * t.get("h", 0)

    v = [
        ev,
        *q,
        q[2] - q[0],
        ev - q[1],
        len(closed),
        len(ts),
        sum(map(area, ts)),
        sum(t.get("price", 0) for t in ts) / M,
        len(f),
        sum("c" in t for t in ts),
        sum("w" not in t for t in ts),
        max(
            [12 * (t["y"] + t.get("h", 1) - 1) + t["x"] + t.get("w", 1) for t in ts]
            + [0]
        ),
    ]
    for g in ["C", "B", "A", "S", "Z", None]:
        group = [t for t in ts if t.get("q") == g]
        v.extend(
            [
                len(group),
                sum(map(area, group)),
                sum(t.get("price", 0) for t in group) / M,
                sum(area(t) >= 4 for t in group),
                sum(area(t) == 1 for t in group),
            ]
        )
    for k in [
        8001,
        8002,
        8102,
        8103,
        8104,
        8105,
        8106,
        8201,
        8202,
        8203,
        8204,
        8205,
        8206,
        8301,
        8302,
        8303,
        8304,
        8305,
    ]:
        z = f.get(str(k))
        v.append(-1 if z is None else "CBASZ".index(z) if k == 8001 else z)
    for low, hi in [(8306, 8311), (8502, 8504), (8509, 8514), (8515, 8519)]:
        vals = [z for k, z in f.items() if low <= int(k) <= hi]
        v.extend([len(vals), sum(vals) / M])
    return v


def position(tiles, closed):
    # Anchor position is the first occupied cell. At bid time total occupied area is unknown.
    low = []
    high = []
    rare = []
    for t in tiles:
        if not t.get("w"):
            continue
        k = 12 * t["y"] + t["x"]
        if t.get("q") in ("C", "B"):
            low.append(k)
        if t.get("q") in ("A", "S", "Z"):
            high.append(k)
        if t.get("q") in ("S", "Z"):
            rare.append(k)
    v = []
    for g in [low, high, rare]:
        v.extend(
            [
                np.mean(g) if g else -1,
                max(g, default=-1),
                sum(k >= 60 for k in g),
                sum(k >= 84 for k in g),
                sum(k < 36 for k in g),
            ]
        )
    v.extend(
        [
            sum(k > max(high, default=-1) for k in low),
            sum(k > max(low, default=-1) for k in high),
        ]
    )
    if closed.startswith("CB"):
        v.extend(
            [
                sum(k >= z for k in low) - sum(k < z for k in low) * (100 - z) / z
                for z in (48, 72)
            ]
        )
    else:
        v.extend([0, 0])
    return v


def vector(mean, q, tiles, closed, facts):
    # The streaming posterior also reports p25. The replay used only p10, p50, p90.
    if len(q) == 4:
        q = (q[0], q[2], q[3])
    if len(q) != 3:
        raise ValueError("invalid quantiles")
    return np.asarray(
        base_features(mean, q, tiles, closed, facts) + position(tiles, closed), float
    )


WIDTH = len(vector(0, [0, 0, 0], [], "", {}))


@dataclass(frozen=True, eq=False)
class Model:
    room: str
    n: int
    coef: np.ndarray
    intercept: float
    roots: np.ndarray
    split: int
    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    value: np.ndarray

    def __post_init__(self):
        size = self.value.size
        if (
            self.n <= 0
            or self.coef.shape != (WIDTH,)
            or self.roots.ndim != 1
            or not 0 < self.split < len(self.roots)
            or any(
                x.shape != (size,)
                for x in (
                    self.feature,
                    self.threshold,
                    self.left,
                    self.right,
                    self.value,
                )
            )
            or any(
                x.dtype.kind != "i"
                for x in (self.roots, self.feature, self.left, self.right)
            )
            or any(
                x.dtype.kind != "f" or not np.isfinite(x).all()
                for x in (self.value, self.threshold, self.coef)
            )
            or not np.isfinite(self.intercept)
            or self.roots[0] != 0
            or self.roots[-1] >= size
            or np.any(np.diff(self.roots) <= 0)
        ):
            raise ValueError("invalid position model")
        # Exported trees have parent-before-child order and consecutive node blocks.
        inner = self.feature != -1
        ids = np.flatnonzero(inner)
        end = np.r_[self.roots[1:], size][
            np.searchsorted(self.roots, ids, side="right") - 1
        ]
        if (
            np.any(self.feature < -1)
            or np.any(self.feature >= WIDTH)
            or any(
                np.any(a[inner] <= ids) or np.any(a[inner] >= end)
                for a in (self.left, self.right)
            )
        ):
            raise ValueError("invalid position tree")

    def estimate(self, x):
        if x.shape != self.coef.shape or not np.isfinite(x).all():
            raise ValueError("invalid position input")
        if x[1] == x[3]:
            return int(round(x[0] * M))
        # sklearn uses float32 inputs for ExtraTrees and float64 for histogram boosting.
        rounded = x.astype(np.float32).astype(float)
        nodes = self.roots.copy()
        ids = np.arange(len(nodes))
        for _ in range(128):
            ids = ids[self.feature[nodes[ids]] >= 0]
            if not len(ids):
                break
            j = nodes[ids]
            k = self.feature[j]
            v = np.where(ids < self.split, x[k], rounded[k])
            nodes[ids] = np.where(v <= self.threshold[j], self.left[j], self.right[j])
        else:
            raise ValueError("position tree depth")
        leaf = self.value[nodes]
        delta = (
            self.intercept
            + self.coef @ x
            + leaf[: self.split].sum()
            + leaf[self.split :].mean()
        )
        if not np.isfinite(delta):
            raise ValueError("invalid position result")
        return int(round(max(0.01, x[0] + delta / 3) * M))


def load(data, prefix, room):
    if "position_format" not in data:
        return None
    if str(data["position_format"]) != "position-v1":
        raise ValueError("unknown position format")
    key = prefix + "_position_"
    if str(data[key + "room"]) != room:
        raise ValueError("position room mismatch")
    return Model(
        room=room,
        n=int(data[key + "n"]),
        intercept=float(data[key + "intercept"]),
        split=int(data[key + "split"]),
        **{
            name: data[key + name]
            for name in (
                "coef",
                "roots",
                "feature",
                "threshold",
                "left",
                "right",
                "value",
            )
        },
    )


def bid_hist(reader, info, post):
    """Use the same final visible evidence as the solver, after pooling local and peer draws."""
    hist = info["hist"]
    model = getattr(reader, "position_model", None)
    evidence = getattr(reader, "final_evidence", None)
    if (
        model is None
        or model.room != reader.rules.name
        or (getattr(reader.bank, "pressure", None) or {}).get("room") != model.room
        or evidence is None
        or not post
        or post.get("_hist") is not hist
        or info.get("partial")
        or info.get("subsetNote")
        or getattr(reader, "grid_disputed", False)
        or info.get("cellPrice")
        or post.get("cellPrice")
        or any(
            getattr(reader, "audit", {}).get(k)
            for k in (
                "verified_subset",
                "unstable_grid",
                "deferred_marks",
                "unverified_rare",
            )
        )
        or hist.get("point") is not None
        or not info.get("q")
        or info["q"][0] == info["q"][-1]
    ):
        return hist
    try:
        x = vector(
            hist["mean"],
            info["q"],
            [dict(t) for t in evidence.tiles],
            evidence.closed,
            evidence.facts,
        )
        # A pooled update may carry only draws, with the known floor on the original solve.
        floor = (reader.p or {}).get("floor", 0)
        mean = max(model.estimate(x), int(floor))
    except (ArithmeticError, ValueError, TypeError, KeyError, IndexError) as exc:
        info["positionError"] = type(exc).__name__
        return hist
    info["positionCalibration"] = dict(
        baseMean=hist["mean"], adjustedMean=mean, delta=mean - hist["mean"], n=model.n
    )
    return dict(hist, mean=mean)
