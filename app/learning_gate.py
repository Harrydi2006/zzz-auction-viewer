"""Read-only, post-close consistency checks for local learning.

The trust flags describe which observations may train each statistic. They
are not calibrated probabilities. Never use the receipt to repair a live ID.
"""
from collections import defaultdict
from itertools import product
from math import prod, isfinite

import numpy as np
from game_rules import CARDS, ITEMS, recorded_venue
from grid_geometry import rect
from stock import amount, validated

PEERS = defaultdict(list)
for i, (grade, _, width, height, value) in enumerate(ITEMS):
    PEERS[grade, width, height, value].append(i)


def footprint(t):
    return tuple(t.get(k) for k in ("x", "y", "w", "h"))


def references(game):
    """Use saved stable decisions. A missing outline is not negative evidence."""
    snapshots = list((game.get("lastRoundStates") or {}).values())
    for pair in (game.get("stages") or {}).values():
        snapshots.extend(pair[k] for k in ("first", "last") if k in pair)
    for s in snapshots:
        if not s.get("unstable") and not s.get("subsetNote"):
            yield s


def assess(game):
    """Recompute even for older summaries. Never trust a cached verdict."""
    try:
        return _assess(game)
    except (KeyError, ValueError, TypeError, AttributeError, IndexError, OverflowError):
        return None, {"status": "invalid", "conflicts": ["invalid"]}


def _assess(game):
    gross = amount(game)
    stock = game.get("stock")
    audit = dict(status="unverified", gross="full" if gross and game.get("receipt") else
                 "partial" if gross else "unknown", conflicts=[], fields=[], gradeCounts=False)
    if not stock:
        if game.get("inventory"):
            audit["status"] = "legacy-isolated"
        return None, audit
    if not gross or ("venue" in game and recorded_venue(game) != stock.get("room")):
        return None, audit
    slots = validated(stock, gross)
    if not slots:
        if stock.get("verified") or stock.get("reason")=="逐件合计与货值不符":
            audit.update(status="conflict",conflicts=["sum-or-inventory"])
        return None, audit
    rows = stock["items"]
    if not rows or any(any(type(j) != int or not 0 <= j < len(ITEMS) for j in ids) for ids in slots):
        raise ValueError("invalid inventory")
    by_shape = {footprint(t): i for i, t in enumerate(rows)}
    masks = [rect(*footprint(t)) for t in rows]
    conflicts = set()
    facts = {}
    categories = defaultdict(set)
    identities = defaultdict(set)
    bad_shape, bad_grade = set(), set()
    for snap in references(game):
        for key, value in snap.get("facts", {}).items():
            k = int(key)
            if k not in CARDS or CARDS[k]["f"] != 8:
                continue
            if k in facts and facts[k] != value:
                conflicts.add("changed-clue")
            facts[k] = value
        for t in snap.get("tiles", []):
            if t.get("region") or t.get("dashed") or not (t.get("w") and t.get("h")):
                continue
            loc = footprint(t)
            if loc not in by_shape:
                conflicts.add("shape")
                bits = rect(*loc)
                bad_shape.update(i for i, mask in enumerate(masks) if mask & bits)
                continue
            i = by_shape[loc]
            if t.get("q") and t["q"] != rows[i]["q"]:
                conflicts.add("grade")
                bad_grade.add(i)
            if t.get("c"):
                categories[i].add(t["c"])
            if t.get("itemId") is not None:
                identities[i].add(t["itemId"])
    # One assignment must satisfy ALL numeric clues and labels together.
    # Do not promote a tied candidate to an exact ID by this check.
    options = []
    for i, (row, ids) in enumerate(zip(rows, slots)):
        g, _, w, h, price = ITEMS[ids[0]]
        if row.get("price", price) != price:
            conflicts.add("price")
        candidates = PEERS[g, w, h, price]
        score = row.get("sim", 0)
        if not isfinite(score) or not 0 <= score <= 1:
            raise ValueError("invalid score")
        def compatible(j):
            return ((not categories[i] or categories[i] == {ITEMS[j][1]})
                    and (not identities[i] or identities[i] == {j}))
        allowed = [j for j in ids if compatible(j)]
        if not allowed:
            conflicts.add("identity")
        options.append(allowed)
        # For a weak icon, a unique price in a known shape or a separate
        # pre-sale ID can corroborate it. Otherwise keep same-price peers.
        certain = (len(ids) == 1 and bool(allowed) and
                   (len(candidates) == 1 or identities[i] == {ids[0]} or score >= .60))
        use = ids if certain else [j for j in candidates if compatible(j)]
        shape_ok = i not in bad_shape
        grade_ok = i not in bad_grade
        price_ok = shape_ok and grade_ok and bool(allowed)
        audit["fields"].append(dict(shape=shape_ok, grade=grade_ok, price=price_ok,
                                    identity=price_ok and len(use)==1, candidates=len(use)))
        if price_ok and len(use)>1:
            slots[i] = use
    if facts and all(options):
        if prod(map(len, options)) > 4096:
            conflicts.add("unresolved")
        else:
            from valuation.bank import Bank
            from valuation.constraints import Plan
            bank = Bank(np.array(list(product(*options))), room=stock["room"])
            if not Plan(facts).likelihood(bank, final=True).any():
                conflicts.add("numeric")
    audit.update(conflicts=sorted(conflicts), numeric=len(facts))
    # A phantom pre-sale rectangle cannot veto three agreeing settlement
    # grade counts, but neither the rectangle nor overlapping IDs are learned.
    if conflicts - {"shape"} or (conflicts and stock["agree"] < 3):
        audit["status"] = "conflict"
        return None, audit
    audit.update(status="restricted" if conflicts else "accepted", gradeCounts=True)
    return slots, audit
