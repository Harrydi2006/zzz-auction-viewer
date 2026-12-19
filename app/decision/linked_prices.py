"""Price dependence for wealthy buy menus only, with unchanged catalogue marginals."""

from collections import defaultdict
from functools import lru_cache
import os
import numpy as np
from game_rules import ITEMS, WEALTHY
from valuation.venue import venue_data
from valuation.work import checkpoint

MODE = os.getenv("AUCTION_LINKED_CLUES", "industrial")


@lru_cache(2)
def loadings(mode):
    freq = venue_data(WEALTHY.name)[1]
    groups = defaultdict(list)
    for i, (grade, category, width, height, _) in enumerate(ITEMS):
        if grade in "ASZ":
            groups[grade, category, width, height].append(i)
    table = np.zeros(len(ITEMS) + 1)
    for key, ix in groups.items():
        industrial = key[:2] == ("A", "工业物资")
        if mode == "industrial" and not industrial:
            continue
        price = np.array([ITEMS[i][-1] for i in ix], float)
        if freq[ix].sum() <= 0:
            continue
        # Center within each exact group. A single uncertain item cannot tilt a box.
        x = price - np.average(price, weights=freq[ix])
        table[ix] = (0.8 if industrial else 0.45) * x / max(100000.0, abs(x).max())
    table.setflags(write=False)
    return table


def linked_weights(ids, w, mode):
    # Average two equally likely latent price preferences before normalization.
    # Both conditional laws sum to one in every grade/category/shape group.
    t = loadings(mode)
    ratio = np.empty(len(w))
    for i in range(0, len(w), 2048):
        checkpoint()
        rows = slice(i, i + 2048)
        x = t[ids[rows]]
        ratio[rows] = ((1 + x).prod(1) + (1 - x).prod(1)) * 0.5
    candidate = w * np.clip(ratio, 0.4, 2.5)
    total = candidate.sum()
    if not np.isfinite(total) or total <= 0:
        return w
    candidate /= total
    if candidate @ candidate > (w @ w) / 0.75:
        return w
    return candidate


def for_purchase(p):
    if (
        p.get("boxLaw")
        or MODE not in ("shared", "industrial")
        or p.get("room") != WEALTHY.name
        or p.get("_menuPhase") != "buy"
        or p.get("cellPrice")
        or p.get("layouts", 0) < 12
        or p.get("ess", 0) < 24
    ):
        return p
    ids = getattr(p.get("source"), "ids", None)
    w = p["w"]
    if not isinstance(ids, np.ndarray) or ids.ndim != 2 or len(ids) != len(w):
        return p
    token = (
        id(ids),
        id(w),
        MODE,
        p.get("_drawSeed"),
        p.get("_detailCard"),
        p.get("_paired"),
    )
    cached = p.get("_linkedPurchase")
    if cached and cached[0] == token:
        return cached[1]
    weights = linked_weights(ids, w, MODE)
    if weights is w:
        return p
    # All weight-dependent caches belong to the menu copy. Never change bids.
    view = {
        k: v
        for k, v in p.items()
        if k
        not in (
            "_ceiling_payoffs",
            "_clue_future",
            "_precision",
            "_quotes",
            "_linkedPurchase",
            "_reveal",
            "_purchase",
        )
    }
    view.update(w=weights, ess=round(1 / (weights @ weights)))
    p["_linkedPurchase"] = token, view
    return view
