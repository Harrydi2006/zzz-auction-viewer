"""Historical wealthy-room proxies for offline lot scenarios only.

A repeated visible bid is a lower bound, not a revealed willingness to pay.
Shares condition on a *confirmed rival award*. No award or unread is missing,
not a fourth label. No causal behavioral coefficient is identified from these.
"""
from collections import Counter
import re

from game_rules import CARDS, WEALTHY, current_match

SEATS = (2, 3, 4)


def _stamp(key):
    if isinstance(key, str) and re.fullmatch(r"[0-9]{8}-[0-9]{6}-.+", key):
        return key[:15]


def awards(game, *, seats=SEATS):
    """Unique, time ordered badge observations only."""
    if (game.get("seatTracking") or {}).get("conflict"):
        return []
    valid = []
    for a in game.get("lotAwards", ()):
        if a.get("seat") not in seats or a.get("status") != "observed_zero":
            continue
        lo, t, hi = (a.get(k) for k in ("zeroStart", "confirmedAt", "zeroEnd"))
        if not all(type(x) is int for x in (lo, t, hi)) or not 0 <= lo <= t <= hi:
            continue
        if a.get("round") in (1, 2, 3, 4) and a.get("slot") in (1, 2, 3) and a.get("cardId") in CARDS:
            valid.append(a)
    counts = Counter((a["round"], field, a[field]) for a in valid for field in ("slot", "seat", "cardId"))
    return [a for a in valid if all(counts[a["round"], k, a[k]] == 1 for k in ("slot", "seat", "cardId"))]


def observe(game):
    """Reduce one completed round summary once, before repeated card queries."""
    from learning_gate import assess

    if not game or game.get("venue") != WEALTHY.name or not _stamp(game.get("id")) or not current_match(game):
        return None
    if (game.get("seatTracking") or {}).get("conflict"):
        return None
    slots, review = assess(game)
    ids = ()
    if review["status"] == "accepted" and slots and all(len(s) == 1 for s in slots):
        ids = tuple(next(iter(s)) for s in slots)
    maxima = {}
    for b in game.get("bidHistory", ()):
        seat, price = b.get("seat"), b.get("price")
        if (seat in SEATS and b.get("own") is False and b.get("seatStatus") == "repeated"
                and b.get("stage") in (2, 3, 4) and type(price) is int and WEALTHY.legal_price(price)
                and price >= WEALTHY.start and type(b.get("start")) is int):
            maxima[seat] = max(maxima.get(seat, (0, 0)), (price, b["start"]))
    return dict(_lotHistory=True, venue=game["venue"], id=game["id"], ids=ids, maxima=maxima, awards=awards(game))


def estimate(history, venue, before, stage, card_id):
    """Use strictly earlier independent games. Shrink sparse card shares to round,
    round to symmetric seats. Each game contributes one unit per level at most.
    """
    cutoff = _stamp(before)
    games = {}
    for g in history:
        if not g or venue != WEALTHY.name or g.get("venue") != venue:
            continue
        stamp = _stamp(g.get("id"))
        if not cutoff or not stamp or stamp >= cutoff or stamp in games:
            continue
        row = g if g.get("_lotHistory") else observe(g)
        if row:
            games[stamp] = row
    boxes, caps = [], {s: [] for s in SEATS}
    seats, exact = Counter(), Counter()
    rounds = bids = effects = 0
    for stamp in sorted(games):
        row = games[stamp]
        if row["ids"]:
            boxes.append(row["ids"])
        maxima = row["maxima"]
        bids += bool(maxima)
        for s, (price, _) in maxima.items():
            caps[s].append(price)
        observed = [a for a in row["awards"] if a["round"] == stage]
        if not observed:
            continue
        rounds += 1
        for a in observed:
            s = a["seat"]
            seats[s] += 1 / len(observed)
            if a["cardId"] == card_id:
                exact[s] += 1
                effects += s in maxima and maxima[s][1] > a["zeroEnd"]
    shares = {}
    for s in SEATS:
        base = (seats[s] + 4) / (rounds + 12)
        shares[s] = (exact[s] + 12 * base) / (sum(exact.values()) + 12)
    ok = card_id in CARDS and min(len(boxes), bids, rounds) >= 8
    return dict(status="scenario" if ok else "sparse", ids=boxes, caps=caps,
                # Shrunk shares lost to uniform in the held-out audit. Diagnostic only.
                shares={s: 1 / 3 for s in SEATS}, candidateShares=shares,
                games=len(games), awardGames=rounds, cardGames=sum(exact.values()), bidGames=bids,
                effectGames=effects, response=None)
