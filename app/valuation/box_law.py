"""Venue-local latent two-state box law conditional on the solver's legal shapes."""

from functools import lru_cache
from collections import defaultdict
import numpy as np
from game_rules import ITEMS, GRADES, CATS
from valuation.venue import venue_data
from valuation.work import checkpoint


@lru_cache(3)
def design(room):
    freq = venue_data(room)[1]
    # Each price contrast is centered within exact oriented shape and category.
    # Each category contrast is centered within grade and oriented shape.
    n = len(ITEMS)
    g = len(GRADES)
    d = g * len(CATS)
    cols = np.zeros((n + 1, 2 * d))
    structure = np.zeros((n + 1, g + 1))
    categories = defaultdict(list)
    prices = defaultdict(list)
    for i, (grade, cat, w, h, v) in enumerate(ITEMS):
        k = GRADES.index(grade)
        j = k * len(CATS) + CATS.index(cat)
        structure[i, k] = 1
        structure[i, -1] = w * h
        categories[k, w, h].append(i)
        prices[j, w, h].append(i)
        cols[i, d + j] = 1
    for (j, _, _), ix in prices.items():
        v = np.array([ITEMS[i][-1] for i in ix], float)
        if freq[ix].sum() and np.ptp(v):
            v -= np.average(v, weights=freq[ix])
            cols[ix, j] = v / max(abs(v))
    for ix in categories.values():
        if freq[ix].sum():
            cols[ix, d:] -= np.average(cols[ix, d:], axis=0, weights=freq[ix])
    return cols, structure


def history(ledger, key, room):
    for k, (venue, slots, blocked) in sorted(ledger.data.items()):
        if (
            k[:15] >= key[:15]
            or venue != room
            or blocked
            or not slots
            or ledger.reviews.get(k, {}).get("status") != "accepted"
        ):
            continue
        if all(s and len({tuple(ITEMS[i]) for i in s}) == 1 for s in slots):
            yield [s[0] for s in slots]


def fit(room, boxes):
    """Regularized EM. Fit relative item odds and the mixing gate from past boxes only."""
    n = len(boxes)
    if n < 2:
        return None
    X, S = design(room)
    counts = np.zeros((n, len(X)))
    for i, ids in enumerate(boxes):
        np.add.at(counts[i], ids, 1)
    stats = counts @ S
    scale = stats.std(0).clip(1)
    z = (stats - stats.mean(0)) / scale
    # Signed item effects via shrinkage towards independent draws. No named
    # item, venue-specific thresholds, or high-value labels enter the fit.
    d = X.shape[1] // 2
    coef = np.r_[np.full(d, 0.25), np.zeros(d)]
    gate = np.zeros(z.shape[1])
    total = counts.sum(0)
    for _ in range(18):
        t = X @ coef
        odds = counts @ (np.log1p(t) - np.log1p(-t))
        a = z @ gate
        y = np.tanh((odds + a) * 0.5)
        # Penalized logistic gate, with features known for each candidate.
        p = 1 / (1 + np.exp(-a))
        gate += np.linalg.solve(
            z.T @ ((p * (1 - p))[:, None] * z) + 6 * np.eye(len(gate)),
            z.T @ ((1 + y) * 0.5 - p) - 6 * gate,
        )
        mass = counts.T @ y
        # Diagonal Fisher step with separate shrinkage for nested contrasts.
        reg = np.r_[np.full(d, 3.0), np.full(d, 12.0)]
        grad = X.T @ ((mass - total * t) / (1 - t * t)) - reg * coef
        info = (X * X).T @ (total / (1 - t * t)) + reg
        coef += 0.7 * grad / info
        coef *= min(1.0, 0.94 / max(1e-12, max(abs(X @ coef))))
    t = X @ coef
    gate = gate / scale
    # Three additive sufficient statistics per item allow constant-size peer sync.
    table = np.column_stack([np.log1p(t), np.log1p(-t), S @ gate])
    return dict(room=room, n=n, table=table.tolist(), bias=float(-stats.mean(0) @ gate))


def adjust(model, room, ids, w, layout=None):
    if not model or model["room"] != room:
        return w
    table = np.asarray(model["table"])
    if table.shape != (len(ITEMS) + 1, 3):
        return w
    a, b, c = table.T
    out = np.empty(len(w))
    for i in range(0, len(w), 2048):
        checkpoint()
        s = slice(i, i + 2048)
        j = ids[s]
        odds = c[j].sum(1) + model["bias"]
        log = np.logaddexp(a[j].sum(1) + odds, b[j].sum(1)) - np.logaddexp(odds, 0)
        out[s] = np.clip(log, -1.5, 1.5)
    # Smooth tempering, bounded even for extreme inventories.
    strength = model["n"] / (model["n"] + 20)
    if not np.isfinite(out).all() or np.ptp(out[w > 0]) < 1e-9:
        return w
    for _ in range(4):
        m = w * np.exp(strength * out)
        m /= m.sum()
        if (m @ m) * 0.8 <= w @ w:
            if layout is None:
                return m
            mass = np.bincount(layout, weights=m)
            old = np.bincount(layout, weights=w)
            if 0.8 * (mass @ mass) <= old @ old:
                return m
        strength *= 0.5
    return w


def bind(bank, ledger, key, room):
    """Freeze exactly one snapshot per confirmed game. Peer receives only coefficients."""
    import os
    from game_rules import WEALTHY

    bank.__dict__.pop("box_law", None)
    bank.__dict__.pop("box_training", None)
    if room != bank.room or os.getenv("AUCTION_BOX_LAW", "on") != "on":
        return
    boxes = list(history(ledger, key, room))
    model = fit(room, boxes)
    if model is not None:
        # Keep the new law in observation only in rooms without a policy replay.
        # In particular, do not double-count the newcomer CB sampling prior.
        bank.box_training = model
        if room == WEALTHY.name:
            from .preference import fit as fit_preference
            mode = os.environ.get("AUCTION_PRICE_PREFERENCE", "off")
            if mode in ("on", "shadow"):
                preference = fit_preference(boxes, model)
                if preference:
                    model.update(preference=preference, preferenceMode=mode)
            bank.box_law = model


def condition(bank, p, evidence):
    model = getattr(bank, "box_law", None)
    if (
        not model
        or model["room"] != bank.room
        or p.get("boxLaw")
        or p.get("cellPrice")
        or p.get("room", bank.room) != bank.room
    ):
        return p
    src = p.get("source")
    ids = getattr(src, "ids", None)
    w = p["w"]
    if (
        getattr(src, "room", bank.room) != bank.room
        or ids is None
        or len(ids) != len(w)
        or not len(w)
        or len(w) % 12
        or p.get("layouts", 12) < 5
        or p.get("ess", 0) < 10
    ):
        return p
    layout = np.arange(len(w)) // 12
    m = adjust(model, bank.room, ids, w, layout)
    if model.get("preference"):
        from .preference import update
        result = update(model["preference"], evidence, ids, m)
        if result:
            candidate, meta = result
            meta.update(mode=model["preferenceMode"], base=round(float(m @ p["v"])),
                        proposed=round(float(candidate @ p["v"])))
            p = dict(p, preference=meta)
            if meta["mode"] == "on":
                m = candidate
    if m is w:
        return dict(p, boxLaw=model["n"])
    return _replace(dict(p, boxLaw=model["n"]), m, evidence, p)


def _replace(p, m, evidence, fallback):
    from valuation.posterior import quantiles, gap_estimate
    from valuation.quality import effective

    new = dict(
        p,
        w=m,
        q=quantiles(p["v"], m, (0.1, 0.25, 0.5, 0.9)),
        ess=min(p["ess"], round(1 / (m @ m))),
    )
    if "layouts" in p:
        a = m.reshape(-1, 12).sum(1)
        new["layouts"] = min(p["layouts"], round(1 / (a @ a)))
    if new.get("gradeGuide"):
        effective(new)
    if any(
        new.get(k, limit) < min(p.get(k, limit), limit)
        for k, limit in (("ess", 32), ("layouts", 12))
    ):
        return fallback
    if "scanHits" in p and "scanGap" in p:
        new["scanGap"] = dict(p["scanGap"], innerCovered=float(m[p["scanHits"]].sum()))
    if "packing" in p:
        new["packing"] = gap_estimate(
            [dict(t) for t in evidence.tiles], new, dict(evidence.facts)
        )
    return new


def temperature(p, evidence, layers):
    """Frozen v128 fit on 74 historical wealthy boxes with the size prior.

    Ratios measure increments, not absolute probabilities. Apply once after
    the box law; preserve every structural zero and both ESS floors.
    """
    mask, base, counts, joint = layers
    old = p["w"]
    if not np.array_equal(old > 0, mask):
        return p
    w = old[mask]
    if not all(np.all(x > 0) for x in (base, counts, joint)):
        return p
    z = .35296052 * np.log(counts / base) + .36307125 * np.log(joint / counts)
    if not np.isfinite(z).all():
        return p
    a = w * np.exp(np.clip(z - w @ z, -1., 1.))
    a /= a.sum()
    m = np.zeros_like(old, dtype=float)
    m[mask] = a
    for original, updated, limit in (
        (w, a, 32),
        (old.reshape(-1,12).sum(1), m.reshape(-1,12).sum(1), 12),
    ):
        if 1 / (updated @ updated) + 1e-8 < min(limit, 1 / (original @ original)):
            return p
    return _replace(dict(p, jointTemperature=True), m, evidence, p)
