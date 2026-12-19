"""Residual A/S price affinity conditional on the existing legal box samples."""
from collections import Counter, defaultdict

import numpy as np

from game_rules import ITEMS, WEALTHY
from .constraints import Plan
from .venue import venue_data
from .work import checkpoint


def fit(boxes, law):
    """Moment estimate with shrinkage. Units are 100,000 coins."""
    if law["room"] != WEALTHY.name or len(boxes) < 12:
        return None
    groups = defaultdict(list)
    for i, (grade, cat, w, h, _) in enumerate(ITEMS):
        if grade in ("A", "S"):
            groups[grade, cat, w, h].append(i)
    freq = venue_data(WEALTHY.name)[1]
    count = np.bincount([i for box in boxes for i in box], minlength=len(ITEMS))
    price = np.array([x[-1] for x in ITEMS]) / 1e5
    table = np.zeros((len(ITEMS) + 1, 3))
    old = np.expm1(np.asarray(law["table"])[:, 0])
    for ix in groups.values():
        if not np.ptp(price[ix]):
            continue
        p = count[ix] + 8 * freq[ix] / freq[ix].sum()
        p /= p.sum()
        r = price[ix] - p @ price[ix]
        table[ix, 0] = r
        table[ix, 1] = p @ (r*r)
        # Approximate the price loading already captured by the binary law.
        table[ix, 2] = p @ (r * old[ix]) * len(boxes) / (len(boxes) + 20)
    pairs = np.zeros(3)
    for box in boxes:
        x = table[box]
        pairs += x.sum(0)**2 - (x*x).sum(0)
    if pairs[1] <= 0:
        return None
    tau = max(0., (pairs[0] - pairs[2]) / pairs[1]) * len(boxes)/(len(boxes)+20)
    return dict(tau=float(tau), table=table[:, :2].tolist())


def partition(evidence, table):
    # A price clue fixes the sum over each candidate's actual members. Do
    # not multiply a mean by a rounded point estimate of its group count.
    scopes = [s for s in Plan(dict(evidence.facts)).scopes
              if (s.axis == 3 and s.mean is not None)
              or (s.axis == 2 and s.total is not None)]
    fixed = Counter(t["itemId"] for t in map(dict, evidence.tiles)
                    if t.get("itemId") is not None)
    if not scopes and not fixed:
        return None
    covered = np.array([any(s.includes(item) for s in scopes)
                        for item in ITEMS] + [False])
    # A fixed copy outside the union says nothing about hidden duplicates.
    known = np.zeros(2)
    for i, n in fixed.items():
        if not covered[i]:
            known += n * table[i]
    return covered, known, fixed, len(scopes)


def update(model, evidence, ids, w):
    """Project inferred continuous price tilt onto unknown items only."""
    tau = model["tau"]
    if tau <= 0:
        return None
    table = np.asarray(model["table"])
    inputs = partition(evidence, table)
    if inputs is None:
        return None
    covered, known, fixed, groups = inputs
    score = np.zeros(len(w))
    slope = np.zeros(len(w))
    seen = table * covered[:, None]
    rest = table - seen
    for start in range(0, len(w), 4096):
        checkpoint()
        sl = slice(start, start+4096)
        j = ids[sl]
        if any(np.any(((j == i).sum(1) < n) & (w[sl] > 0)) for i, n in fixed.items()):
            return None
        r = seen[:, 0][j].sum(1) + known[0]
        v = seen[:, 1][j].sum(1) + known[1]
        # Gaussian random effect with observation variance v.
        t = tau*r/(1 + tau*v)
        slope[sl] = t
        unseen = rest[:, 0][j].sum(1) - known[0]
        var = np.maximum(0., rest[:, 1][j].sum(1) - known[1])
        score[sl] = t*unseen - 0.5*t*t*var
    if not np.isfinite(score).all() or np.ptp(score[w>0]) < 1e-9:
        return None
    base = w.reshape(-1, 12).sum(1)
    tilt = np.clip(score, -1., 1.)
    for _ in range(4):
        m = w * np.exp(tilt)
        m /= m.sum()
        a = m.reshape(-1, 12).sum(1)
        if .8*(m@m) <= w@w and .8*(a@a) <= base@base:
            return m, dict(scopes=groups, items=sum(fixed.values()), tilt=float(m@slope))
        tilt *= .5
    return None
