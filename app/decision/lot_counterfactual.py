"""Paired, offline wealthy lot scenarios, conditional on a close this round.

Only the winner sees the lot. A historical rival maximum is a censored proxy,
not a reservation price. We vary the incremental response rather than
interpreting a selected winner's later bid as a causal effect. Nothing here
sets a live limit. All gains are before the prospective lot fee.
"""

import numpy as np

from game_rules import CARDS, ITEMS, WEALTHY as W
from valuation.bank import Bank

from . import auction_edge
from .final import ceiling
from .rival_table import contest, signal


SEATS = (2, 3, 4)
RANDOM = (2, 5, 14, 15, 16)


def _cap(model, stage, values, w):
    mean = float(w @ values)
    if model is not None:
        # Same stopping rule as final_view. Bound the size of the hazard grid
        # by grouping into 10k buckets, preserving the weighted mean.
        bucket = np.rint(values / 10000).astype(int)
        mass = np.bincount(bucket, weights=w)
        centers = np.bincount(bucket, weights=w * values)
        active = mass > 0
        edge = auction_edge.evaluate(
            model, centers[active] / mass[active], mass[active], stage, mean
        )
        if edge:
            return edge["cap"]
    return ceiling(mean, W)


def _policies(values, w, signal_value, block, stage, model, future=()):
    # Never split the twelve price draws of a layout across folds. Train
    # only on the other folds, including the cut points for a numeric lot.
    fold = block % 4
    base = np.zeros(len(w), int)
    own = base.copy()
    for i in range(4):
        train = fold != i
        test = ~train
        if not test.any():
            continue
        p = w * train
        p /= p.sum()
        base[test] = _cap(model, stage, values, p)
        if future:
            # Same next-round observations for both policies. Fit coarse
            # readout bins on the other layout folds only. Sparse groups
            # inherit parent stops; the lot only refines supported groups.
            def refine(parent, policy, feature):
                cuts = np.unique(np.quantile(feature[train], [.33, .67]))
                child = parent * 3 + np.searchsorted(cuts, feature)
                for group in np.unique(child[test]):
                    sub = p * (child == group)
                    mass = np.bincount(block, weights=sub)
                    if sub.sum() and sub.sum() ** 2 >= 4 * (mass @ mass):
                        policy[test & (child == group)] = _cap(model, stage, values, sub / sub.sum())
                return child
            groups = np.zeros(len(w), int)
            for feature in future:
                groups = refine(groups, base, feature)
            own[test] = base[test]
            if signal_value is not None:
                refine(groups, own, signal_value)
            continue
        own[test] = base[test]
        if signal_value is None:
            continue
        x = signal_value
        if len(np.unique(x[train])) > 8:
            order = x.argsort()
            cdf = p[order].cumsum()
            cuts = x[order[np.searchsorted(cdf, np.arange(1, 8) / 8)]]
            x = np.searchsorted(np.unique(cuts), x)
        for group in np.unique(x[test]):
            sub = p * (x == group)
            mass = np.bincount(block, weights=sub)
            if sub.sum() == 0 or sub.sum() ** 2 < 4 * (mass @ mass):
                continue
            own[test & (x == group)] = _cap(model, stage, values, sub / sub.sum())
    return base, own


def _belief(history, evidence, extra):
    """Historical response surface. No evaluation box prices or private cards.

    Each feature is a pair of visible readouts (past games, new draws).
    Fit a shrunk conditional mean by coarse bins; pool rare combinations
    into their parent, never extrapolating an unsupported readout.
    """
    n = len(extra[1])
    prior = np.full(n, history.mean())
    keys = np.zeros(len(history) + n, dtype=int)
    for index, (old, current) in enumerate([*evidence, extra]):
        cuts = np.unique(np.quantile(old, [0.2, 0.4, 0.6, 0.8]))
        bins = np.searchsorted(cuts, np.r_[old, current])
        parent = np.bincount(keys[:len(old)], minlength=keys.max() + 1)[keys[len(old):]]
        _, keys = np.unique(keys * 5 + bins, return_inverse=True)
        train, test = keys[:len(old)], keys[len(old):]
        counts = np.bincount(train, minlength=keys.max() + 1)[test]
        total = np.bincount(train, weights=history, minlength=keys.max() + 1)[test]
        # Avoid spurious updates from redundant or constant features.
        if index == len(evidence):
            before = prior
        if len(np.unique(old)) > 1:
            updated = (total + 4 * prior) / (counts + 4)
            prior = np.where((counts >= 3) & (counts < parent), updated, prior)
    return before, prior


def _snap(x):
    ticks = W.start + W.increment * np.rint((x - W.start) / W.increment)
    return np.where(ticks < W.start, 0, np.minimum(ticks, ceiling(W.max_bid, W))).astype(int)


def _run(post, k, stage, context, history, support):
    if context.get("venue") != W.name or stage not in (2, 3, 4) or k not in CARDS:
        raise ValueError("unsupported lot")
    source = post.get("source")
    if getattr(source, "room", None) != W.name:
        raise ValueError("no wealthy inventory")
    w = np.asarray(post["w"], float)
    values = np.asarray(post["v"], float)
    if (w.ndim != 1 or w.shape != values.shape or len(w) != len(source.ids)
            or not np.isfinite(w).all() or not np.isfinite(values).all()
            or np.any(w < 0) or not w.sum() > 0):
        raise ValueError("invalid posterior")
    valid = w > 0
    w = w[valid] / w.sum()
    values = values[valid]
    block = np.flatnonzero(valid) // (12 if "layouts" in post else 1)
    mass = np.bincount(block, weights=w)
    ess = min(float(post.get("layouts", np.inf)), 1 / (mass @ mass))
    ids = history["ids"]
    caps = history["caps"]
    shares = np.array([history["shares"][s] for s in SEATS], float)
    support.update(layoutESS=round(ess, 2), boxes=len(ids), caps=[len(caps[s]) for s in SEATS],
                   games=int(history.get("games", 0)), effectGames=int(history.get("effectGames", 0)))
    if (history.get("status") not in ("ok", "scenario") or ess < 12 or len(ids) < 8
            or min(support["caps"]) < 1):
        raise ValueError("insufficient layouts, histories or seat maxima")
    if not np.isfinite(shares).all() or min(shares) < 0 or shares.sum() <= 0:
        raise ValueError("no rival shares")
    shares /= shares.sum()
    historical = np.full((len(ids), max(map(len, ids))), len(ITEMS), int)
    for i, row in enumerate(ids):
        if not len(row) or min(row) < 0 or max(row) >= len(ITEMS):
            raise ValueError("incomplete history")
        historical[i, :len(row)] = row
    past = Bank(historical, room=W.name)
    current = Bank(source.ids[valid], room=W.name)
    seed = int(post.get("_drawSeed", 0)) + k
    rng = np.random.default_rng(seed)

    def pair(card):
        return signal(past, card, rng), signal(current, card, rng)

    lot = pair(k)
    public = {c: pair(c) for c in context.get("public", ()) if c in CARDS}
    repeatable = CARDS[k]["f"] in RANDOM
    known = not repeatable and (k in public or k in post.get("seen", ()))
    model = getattr(post.get("opponents"), "auction_edge", None)
    future = []
    if context.get("openingPath"):
        # Future private draws never touch the rival RNG or evidence.
        private_rng = np.random.default_rng(seed + 2119)
        observed = set(public) | set(post.get("seen", ()))
        for tag, card in context["openingPath"]:
            random = CARDS[card]["f"] in RANDOM
            if tag == "public":
                old, new = pair(card)
                public[(card, len(public)) if random else card] = (old, new)
            else:
                new = signal(current, card, private_rng)
            if random or card not in observed:
                future.append(new)
                observed.add(card)
            known |= card == k and not repeatable
    base, own = _policies(values, w, None if known else lot[1], block, stage, model, future)
    limits = np.empty((len(w), 4), int)
    limits[:, 0] = base
    changes = {}
    for seat in SEATS:
        cards = dict(public)
        for award in context.get("awards", ()):
            card = award.get("cardId")
            if (award.get("seat") == seat and award.get("status") == "observed_zero"
                    and 0 < award.get("round", 0) < stage and card in CARDS):
                cards[card] = pair(card)
        before, after = _belief(past.total, list(cards.values()), lot)
        if k in cards and not repeatable:
            after = before
        donor = rng.choice(caps[seat], len(w))
        limits[:, seat - 1] = _snap(donor + before - past.total.mean())
        changes[seat] = after - before

    # Distinguish sparse or redundant cues from actual changes in stop prices.
    support["beliefChangeMass"] = [
        round(float(w @ (np.abs(changes[s]) > 1e-6)), 5) for s in SEATS
    ]
    support["fullResponseCapChangeMass"] = [
        round(float(w @ (_snap(limits[:, s - 1] + changes[s]) != limits[:, s - 1])), 5)
        for s in SEATS
    ]

    # Identical order and minimum raises in every branch. Fees already paid
    # cancel. Include the winner's entry in their loss, as in auction_edge.
    start = rng.integers(4, size=len(w))
    jumps = np.zeros((len(w), 20), int)

    def profit():
        price, winner, _ = contest(limits, -1, start, jumps)
        refund = np.where(winner > 0, np.maximum(0, price + W.entry - values) // 4, 0)
        return float(w @ np.where(winner == 0, values - price, refund))

    neutral = profit()
    limits[:, 0] = own
    with_card = profit()
    limits[:, 0] = base
    self_gain = round(with_card - neutral)

    def scenario(response):
        lost = []
        for seat in SEATS:
            prior = limits[:, seat - 1].copy()
            limits[:, seat - 1] = _snap(prior + response * changes[seat])
            lost.append(profit())
            limits[:, seat - 1] = prior
        without = float(shares @ lost)
        blocked = round(neutral - without)
        return dict(response=response, seatProfit=list(map(round, lost)), loseProfit=round(without),
                    blockingGain=blocked, total=self_gain + blocked, selfGain=self_gain)

    result = dict(status="scenario", reason="uncalibrated rival response", selfGain=self_gain,
                  blockingGain=None, total=None, winProfit=round(with_card), neutralProfit=round(neutral),
                  policy="auction_edge" if model is not None else "meanCeiling", shares=shares.tolist(),
                  sensitivity=[scenario(r) for r in (0., 0.5, 1.)])
    response = history.get("response")
    if response is not None and np.isfinite(response) and 0 <= response <= 1 and support["effectGames"] >= 12:
        result.update(status="ok", reason="", **scenario(float(response)))
    return result


def evaluate(post, card_id, round_no, *, context, history):
    """Return diagnostics only. No automatic uplift or substitution of baseline."""
    support = {}
    result = dict(baseline=context.get("baseline"), support=support, scope="immediateClose",
                  status="fallback", total=None, selfGain=None, blockingGain=None, sensitivity=[])
    try:
        result.update(_run(post, card_id, round_no, context, history, support))
    except (KeyError, ValueError, IndexError, TypeError, AttributeError, ArithmeticError) as exc:
        result["reason"] = str(exc)
    return result
