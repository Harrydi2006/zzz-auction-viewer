"""Reduce per-frame numbered badges into match-local evidence, never into price labels."""

from collections import Counter, defaultdict

from game_rules import CARDS, ROLES, VENUES


def stable(samples):
    """Two successive, distinct frames at the same price. Reject competing stable readings."""
    hits = {}
    for (t, a), (u, b) in zip(samples, samples[1:]):
        if a and a == b and 0 < u - t <= 1200:
            hits.setdefault(a, u)
    if len(hits) == 1:
        seat, t = next(iter(hits.items()))
        return seat, t, "repeated"
    return None, None, "conflict" if hits else "unread"


def award(r, slot, frames):
    # A purchased result may move from slot 2/3 to the top. Only the original
    # three-card menu participates. Never treat a green check or lock as a win.
    tokens = Counter(k for _, k, _, _ in frames if k in CARDS)
    keys = [k for k, n in tokens.items() if n >= 2]
    card = keys[0] if len(keys) == 1 else None
    row = dict(round=r, slot=slot, cardId=card, seat=None, status="unread")
    if card is None:
        if keys:
            row["status"] = "card_conflict"
        return row
    group = [(t, s, z) for t, k, s, z in frames if k == card]
    zeros = [i for i, (_, _, z) in enumerate(group) if z]
    if not zeros:
        row["status"] = "no_close"
        return row
    # Use only the last continuous zero countdown; a late bid can reset it.
    j = zeros[-1]
    i = j
    while i and group[i - 1][2] and group[i][0] - group[i - 1][0] <= 1200:
        i -= 1
    badge, t, why = stable([(t, s) for t, s, _ in group[i : j + 1]])
    row.update(zeroStart=group[i][0], zeroEnd=group[j][0], status=why)
    if badge:
        if any(s and s != badge for _, s, _ in group[j:]):
            row["status"] = "changed_after_zero"
        else:
            row.update(seat=badge, confirmedAt=t, status="observed_zero")
    return row


def attach(obj, rows, conflict=False):
    votes = defaultdict(set)
    bids = defaultdict(list)
    quotes = defaultdict(list)
    lots = defaultdict(list)
    seen = False
    errors = 0
    for row in rows:
        s = row.get("state", {})
        o = s.get("observed", {})
        if s.get("hero") in ROLES:
            votes[1].add(s["hero"])
        for seat, k in enumerate(o.get("opponent_skills") or [], 2):
            if k in ROLES:
                votes[seat].add(k)
        evidence = s.get("seatVision")
        if not evidence:
            continue
        seen = True
        errors += int("error" in evidence)
        t = row["t"]
        if s.get("phase") == "bid":
            # OCR is available before the valuation and fee gates. Keep a separate
            # visual trail, including prices that never became actionable.
            raw = o.get("price_read")
            if (
                type(raw) == int
                and raw > 0
                and (o.get("confidence") or {}).get("high", 0) >= 0.8
            ):
                quotes[raw].append((t, evidence.get("leader")))
            model = row.get("model", {})
            p = model.get("highest")
            if type(p) == int and p > 0 and o.get("accepted") and o.get("highest") == p:
                bids[p].append((t, evidence.get("leader")))
        elif s.get("phase") == "lot":
            r = o.get("round")
            offers = o.get("offers") or []
            if r not in (1, 2, 3, 4) or len(offers) != 3:
                continue
            if sum(bool(c.get("id")) for c in offers) < 2:
                continue
            for i, (seat, zero) in enumerate(
                zip(evidence.get("leaders", ()), evidence.get("zero", ()))
            ):
                lots[r, i + 1].append((t, offers[i].get("id"), seat, zero))
    if not seen:
        return
    roster = {i: next(iter(a)) for i, a in votes.items() if len(a) == 1}
    obj["seatTracking"] = dict(
        schema=1,
        errors=errors,
        roster={str(k): v for k, v in roster.items()},
        conflict=bool(conflict),
    )
    awards = [award(r, s, f) for (r, s), f in sorted(lots.items())]
    unique = Counter((a["round"], a["seat"]) for a in awards if a["seat"])
    for a in awards:
        if conflict or unique[a["round"], a["seat"]] > 1:
            a.update(
                seat=None, status="venue_conflict" if conflict else "duplicate_seat"
            )
            a.pop("confirmedAt", None)
        a["hero"] = roster.get(a["seat"])
    obj["lotAwards"] = awards
    obj["seatBids"] = []

    def owned(seat, start):
        return [
            dict(round=a["round"], cardId=a["cardId"])
            for a in awards
            if seat and a["seat"] == seat and a["confirmedAt"] <= start
        ]

    rules = VENUES.get(obj.get("venue"))
    for price, part in quotes.items():
        if rules and not rules.legal_price(price):
            continue
        seat, when, why = stable(part)
        if conflict or not seat:
            continue
        obj["seatBids"].append(
            dict(
                price=price,
                seat=seat,
                hero=roster.get(seat),
                seatAt=when,
                start=part[0][0],
                end=part[-1][0],
                source="visual_only",
                wonClues=owned(seat, part[0][0]),
            )
        )
    for b in obj["bidHistory"]:
        part = [(t, s) for t, s in bids[b["price"]] if b["start"] <= t <= b["end"]]
        seat, when, why = stable(part)
        if conflict or b.get("inferred") or (seat and (seat == 1) != b["own"]):
            seat, when, why = None, None, "inconsistent"
        b.update(
            seat=seat,
            seatStatus=why,
            seatAt=when,
            hero=roster.get(seat),
            wonClues=owned(seat, b["start"]),
        )


def restore_bids(rows, attempts, leaders=()):
    """Enrich only the detached training trace, never the displayed model."""
    for row in rows:
        state = row.get("state")
        if not state or state.get("phase") != "bid":
            continue
        vision = state.get("seatVision") or {}
        price, seat = vision.get("price"), vision.get("leader")
        if not price or price != row["model"].get("currentPrice"):
            continue
        rank = vision.get("ranksKey")
        if type(rank)==int and 0<=rank<len(leaders):
            seat=leaders[rank]
            state=dict(state,seatVision=dict(vision,leader=seat))
        observed = dict(state["observed"],price_read=price,confidence={"high":.82})
        row["state"] = dict(state, observed=observed)
        key = vision.get("attemptsKey")
        if type(key)!=int or not 0<=key<len(attempts) or seat not in (1,2,3,4):
            continue
        left = attempts[key]
        if type(left)!=int or not 0<=left<=5 or (seat==1 and left==5):
            continue
        # A single transitory OCR digit must not invalidate subsequent prices.
        observed.update(accepted=True,highest=price,remaining=left,leading=seat==1)
        row["model"] = dict(row["model"],highest=price,remaining=left,leading=seat==1)
