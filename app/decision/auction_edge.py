"""Wealthy final auction. Conditional on an opportunity to take the next tick."""

from collections import Counter
import numpy as np
from game_rules import WEALTHY as W
from .opponents import logistic
from .final import ceiling


def features(price, value, stage, own):
    x, y, r, o = np.broadcast_arrays(
        (price - 6e6) / 1e6, (value - 6e6) / 1e6, stage, own
    )
    return np.stack([np.ones_like(x), x, y, o, x * o, y * o, r == 2, r == 3], -1)


def fit(rows, values):
    # One unit of evidence per game per leader type. Exclude censored replies.
    events = [
        (key, b) for key, b in rows if key in values and type(b.get("reply")) is bool
    ]
    counts = Counter((key, b["own"]) for key, b in events)
    if {b["reply"] for _, b in events if b["own"]} != {True, False}:
        return None
    price, truth, stage, own, y, weight = np.array(
        [
            (
                b["price"],
                values[k],
                b["stage"],
                b["own"],
                b["reply"],
                1 / counts[k, b["own"]],
            )
            for k, b in events
        ]
    ).T
    X = features(price, truth, stage, own)
    # Shared slopes with regularized adjustments for bids placed by us.
    beta = np.zeros(X.shape[1])
    penalty = np.diag([1, 2, 2, 2, 5, 5, 5, 5])
    for _ in range(12):
        p = logistic(X @ beta)
        step = np.linalg.solve(
            penalty + X.T @ ((weight * p * (1 - p))[:, None] * X),
            X.T @ (weight * (y - p)) - penalty @ beta,
        )
        beta += step
        if np.max(abs(step)) < 1e-7:
            break
    return beta, len(set(k for k, b in events)), int(price.max())


def hazard(model, price, value, stage, own):
    return logistic(features(price, value, stage, int(own)) @ model[0])


def posterior(hist):
    # Bins are available on both the initial solve and pooled updates. Preserve
    # the exact displayed mean. No settlement or reconstructed item is needed.
    if "point" in hist:
        return np.array([float(hist["point"])]), np.ones(1)
    w = np.asarray(hist["mass"], float)
    if (
        w.ndim != 1
        or not len(w)
        or not np.isfinite(w).all()
        or w.min() < 0
        or w.sum() <= 0
    ):
        raise ValueError("invalid price histogram")
    w = w / w.sum()
    v = (np.arange(len(w)) + 0.5) * hist["step"] + hist["start"]
    return v + hist["mean"] - v @ w, w


def evaluate(model, v, w, stage, mean):
    base = ceiling(mean, W)
    # Evaluate the last bid we would be willing to make at each reached tick.
    # Don't extrapolate speculative bids above both the mean and local history.
    hi = min(W.max_bid, max(base, model[2]))
    prices = np.arange(W.start, hi + 1, W.increment)
    if not len(prices):
        return None
    # Let rivals keep trading after a pass or an overbid. Include their entry
    # in loss sharing. Our own paid fees are sunk under both actions.
    grid = np.arange(W.start, min(W.max_bid, hi + 8 * W.increment) + 1, W.increment)
    q = hazard(model, grid[:, None], v[None, :], stage, False)
    refund = np.maximum(0, grid[:, None] + W.entry - v) // 4
    for i in range(len(grid) - 2, -1, -1):
        refund[i] += q[i] * (refund[i + 1] - refund[i])
    n = len(prices)
    stop = np.vstack([refund[0], refund[: n - 1]])
    reply = hazard(model, prices[:, None], v[None, :], stage, True)
    if len(grid) == n:
        reply[-1] = 0.0
    lose = refund[np.minimum(np.arange(n) + 1, len(grid) - 1)]
    won = 1 - reply
    gain = (won * (v - prices[:, None]) + reply * lose - stop) @ w
    # An upper limit, not a jump instruction. Do not cross an unprofitable
    # tick to collect a speculative rebate beyond it.
    bad = np.flatnonzero(gain <= 0)
    idx = int(bad[0]) if len(bad) else n
    cap = int(prices[idx - 1]) if idx else 0
    i = min(idx, n - 1) if cap < base else max(idx - 1, 0)
    win = won[i] @ w
    return dict(
        cap=cap,
        old=base,
        price=int(prices[i]),
        games=model[1],
        follow=round(float(reply[i] @ w), 5),
        ifWon=round(float((won[i] * v) @ w / max(win, 1e-15))),
        extra=round(float(gain[i])),
        passRefund=round(float(stop[i] @ w)),
        followRefund=round(float((reply[i] * lose[i]) @ w)),
    )


def quote(market, hist, stage):
    if getattr(market, "rules", None) != W:
        return None
    model = getattr(market, "auction_edge", None)
    if model is None or stage not in (2, 3, 4) or not hist or not hist.get("mass"):
        return None
    if not hist.get("step") or not np.isfinite(hist.get("mean", np.nan)):
        return None
    try:
        return evaluate(model, *posterior(hist), stage, hist["mean"])
    except (TypeError, KeyError, ValueError, ArithmeticError):
        return None
