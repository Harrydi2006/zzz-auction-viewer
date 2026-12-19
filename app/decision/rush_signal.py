"""A venue-local residual likelihood for an observed rival's early close."""

import numpy as np
from game_rules import CARDS, ROLES, WEALTHY as W, recorded_venue, current_match
from decision.auction_edge import posterior


def signal(rd, seat, hero, awards, cutoff):
    if rd not in (2, 3) or seat not in (2, 3, 4):
        return None
    roles = {x["name"] for x in ROLES.values()}
    cards = []
    for r in range(1, rd):
        rows = [
            a
            for a in awards
            if a.get("round") == r
            and a.get("seat") == seat
            and a.get("status") == "observed_zero"
            and a.get("cardId") in CARDS
            and type(a.get("confirmedAt")) is int
            and type(a.get("zeroEnd")) is int
            and 0 <= a["confirmedAt"] <= a["zeroEnd"] < cutoff
        ]
        if len(rows) == 1:
            cards.append(rows[0]["cardId"])
    return rd, hero if hero in roles else None, tuple(cards)


def recorded(g, s, stage):
    a = g.get("initiator") or {}
    rd = a.get("round")
    if (
        a.get("source") != "portrait_button"
        or stage != rd
        or (g.get("seatTracking") or {}).get("conflict")
    ):
        return None
    return signal(
        rd, a.get("seat"), a.get("hero"), g.get("lotAwards", ()), s.get("t", 0)
    )


def features(sig, h, level=5):
    r, hero, cards = sig
    f = {("round", r): 1.0}
    # A rush can carry a different surprise on boxes already estimated high.
    if level >= 4:
        f["mean", 0] = float(np.clip((h["mean"] - 6500000) / 2000000, -2, 2))
        f["uncertainty", 0] = float(np.clip(spread(h) / 1500000 - 1, -1, 1))
    if level in (2, 3, 5) and hero:
        f["hero", hero] = 0.75
    if level in (3, 5):
        for k in cards:
            f["family", CARDS[k]["f"]] = 0.5
            f["card", k] = 0.5
    return f


def spread(h):
    v, w = posterior(h)
    return float(np.sqrt(w @ ((v - h["mean"]) ** 2)))


def record(g):
    from market_log import closing

    if recorded_venue(g) != W.name or not current_match(g):
        return None
    a = g.get("initiator") or {}
    s = g.get("stages", {}).get(str(a.get("round")) + "/bid", {}).get("first") or {}
    sig = recorded(g, s, a.get("round"))
    rec = closing(g)
    h = s.get("rushBase") or s.get("hist")
    if (
        not sig
        or not rec
        or not h
        or not h.get("mass")
        or s.get("subsetNote")
        or s.get("unstable")
    ):
        return None
    sd = spread(h)
    if sd < 1:
        return None
    return (
        sig,
        {k: h[k] for k in ("mass", "start", "step", "mean")},
        float(np.clip((rec["value"] - h["mean"]) / max(sd, W.increment), -2, 2)),
    )


def train(rows, level=5):
    fs = [features(sig, h, level) for sig, h, y in rows]
    if not fs:
        return {}
    keys = sorted(set().union(*fs))
    x = np.array([[f.get(k, 0.0) for k in keys] for f in fs])
    y = np.array([y for sig, h, y in rows])
    b = np.linalg.solve(x.T @ x + 8 * np.eye(len(keys)), x.T @ y)
    return dict(zip(keys, map(float, b)))


def revise(hist, sig, coef):
    if not sig or not coef or not hist.get("mass") or "point" in hist:
        return hist
    shift = sum(coef.get(k, 0.0) * x for k, x in features(sig, hist, 5).items())
    if abs(shift) < 1e-8:
        return hist
    v, w = posterior(hist)
    scale = max(W.increment, spread(hist))
    m = w * np.exp(np.clip(shift * (v - hist["mean"]) / scale, -1, 1))
    m /= m.sum()
    return dict(hist, mass=m.tolist(), mean=round(float(v @ m)))


def live_signal(reader, rd):
    seat = reader.initiator
    if seat not in (2, 3, 4) or rd not in (2, 3):
        return None
    if reader.rush_frames:
        from seat_log import attach

        temp = {"bidHistory": []}
        attach(temp, reader.rush_frames)
        reader.rush_awards = temp.get("lotAwards", [])
        reader.rush_frames = []
    rivals = reader.rivals or ()
    role = rivals[seat - 2] if len(rivals) > seat - 2 else None
    hero = (ROLES.get(role) or {}).get("name")
    return signal(rd, seat, hero, reader.rush_awards, float("inf"))


def apply(reader, info, post):
    """Revise a display copy once, never feed a correction back into the sampler."""
    from valuation.posterior import distribution, quantiles

    trained = getattr(reader.opponents, "rush_model", None)
    if (
        not trained
        or not post
        or not info.get("hist")
        or post.get("_hist") is not info.get("hist")
        or info.get("partial")
        or info.get("subsetNote")
        or info.get("rushSignal")
        or reader.rules != W
        or post.get("cellPrice")
        or info["hist"].get("point") is not None
    ):
        return post
    sig = live_signal(reader, info.get("round") or reader.lastRound)
    if not sig:
        return post
    old = info["hist"]
    cache = reader.rush_cache
    if cache and cache[0] is old and cache[1] == sig and cache[2] is trained:
        adjusted, meta = cache[3:]
    else:
        coef, n = trained
        updated = revise(old, sig, coef)
        if updated is old:
            return post
        v, w = post["v"], post["w"]
        ix = (
            ((v - old["start"]) // old["step"])
            .astype(int)
            .clip(0, len(old["mass"]) - 1)
        )
        factor = np.asarray(updated["mass"]) / np.maximum(old["mass"], 1e-300)
        m = w * factor[ix]
        if not np.isfinite(m).all() or m.sum() <= 0:
            return post
        m /= m.sum()
        adjusted = dict(v=v, w=m, q=quantiles(v, m, (0.1, 0.25, 0.5, 0.9)))
        adjusted["_hist"] = distribution(adjusted)
        from .auction_edge import quote
        from .final import ceiling

        def cap(h):
            result = quote(reader.opponents, h, sig[0])
            return result["cap"] if result else ceiling(h["mean"], W)

        meta = dict(
            baseMean=old["mean"],
            adjustedMean=adjusted["_hist"]["mean"],
            baseCap=cap(old),
            adjustedCap=cap(adjusted["_hist"]),
            round=sig[0],
            seat=reader.initiator,
            hero=sig[1],
            cards=list(sig[2]),
            n=n,
            delta=adjusted["_hist"]["mean"] - old["mean"],
        )
        reader.rush_cache = old, sig, trained, adjusted, meta
    info["rushSignal"] = dict(
        meta, shadow=getattr(reader.opponents, "rush_mode", "shadow") == "shadow"
    )
    if info["rushSignal"]["shadow"]:
        return post
    info.update(
        hist=adjusted["_hist"],
        q=adjusted["q"],
        rushBase={k: old[k] for k in ("mean", "mass", "step", "start")},
    )
    reader.price_axis.remember(info, adjusted)
    return adjusted
