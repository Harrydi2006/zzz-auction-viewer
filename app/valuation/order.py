"""Learn a suffix occupancy probability from earlier complete Miyabi reveals."""

from functools import lru_cache
from math import sqrt

import numpy as np

from game_rules import ITEMS, VENUES, PUBLIC, NEWCOMER_RULES
from grid_geometry import FULL, W, free_mask, rect
from valuation.spatial import scan_gap


def usable(tiles):
    return bool(tiles) and all(
        t.get("w") and t.get("h") and not t.get("region") and t.get("q") in ("C", "B", "A", "S", "Z")
        for t in tiles
    )


def end_cell(tiles):
    return (FULL ^ free_mask(tiles)).bit_length()


def measurement(game):
    """The R3 skill is a label for the R2 geometry, never an online feature."""
    if game.get("end") not in ("round_reset", "settle"):
        return
    stages = game.get("stages", {})
    early = stages.get("2/buy", {}).get("first", {})
    if early.get("closed") != "CB" or early.get("hero") != 2:
        return

    def solid(s):
        return not s.get("unstable") and not s.get("subsetNote") and usable(s.get("tiles"))

    if not solid(early):
        return
    before = early["tiles"]
    end = end_cell(before)
    if end >= 120:
        return

    def geometry(items):
        return {(t["x"], t["y"], t["w"], t["h"], t["q"]) for t in items}

    for key in ("3/buy", "3/public", "3/lot", "4/buy", "4/bid"):
        late = stages.get(key, {}).get("first", {})
        if late.get("closed") != "CBA" or not solid(late):
            continue
        after = late["tiles"]
        if not geometry(before) <= geometry(after):
            continue
        if end_cell(after) < end:
            continue
        return any(t["q"] == "A" and t["y"] * W + t["x"] >= end for t in after)


class TailHistory:
    def __init__(self):
        self.games = {}

    def learn(self, g):
        try:
            label = measurement(g)
        except (ValueError, TypeError, KeyError, AttributeError):
            return
        if label is not None:
            self.games.setdefault(g["id"], label)

    def before(self, key):
        prior = [x for k, x in self.games.items() if k[:15] < key[:15]]
        return sum(prior), len(prior)


def adjust_tail(post, tiles, facts, history):
    if not history or post.get("closed") != "CB" or not usable(tiles):
        return
    if post.get("tailCalibration"):
        return
    # Do not replace an explicit count or area with the prior. Keep all
    # material facts and the native distribution within each hypothesis.
    if any(k in facts for k in (8201, 8204, 8103, 8303, 8502)):
        return
    yes, total = history
    if not total:
        return
    end = end_cell(tiles)
    at = post["at"]
    hit = ((post["source"].q == 3) & (at >= end)).any(1)
    w = post["w"]
    prob = float(w[hit].sum())
    if not w[hit].any() or not w[~hit].any():
        # A one-sided stratum is invariant under the same price-band tilt.
        # Mark the policy, without reporting a calibration that did not run.
        if post.get("room") == NEWCOMER_RULES.name:
            post["tailIdentity"] = True
        return
    if not 0 < prob < 1:
        return
    # Beta prior centred on this board's model, with sublinear strength.
    # Keep local geometry relevant as the pooled history grows.
    strength = sqrt(total)
    target = (yes + strength * prob) / (total + strength)
    # Order labels tell us where A was, not what the auction was worth.
    # Post-stratify by the existing bid intervals. Preserve the calibrated
    # probability of every price band and all exact value constraints.
    _, bucket = np.unique(post["v"] // VENUES[post.get("room", PUBLIC.name)].increment, return_inverse=True)
    bucket = bucket.reshape(-1)
    yes_mass = np.bincount(bucket, weights=w * hit)
    no_mass = np.bincount(bucket, weights=w * (~hit))
    overall = yes_mass + no_mass
    # The same odds adjustment in every stratum is the minimum KL tilt
    # satisfying the supported share and the original price-band masses.
    lo, hi = -24.0, 24.0
    for _ in range(40):
        mid = (lo + hi) / 2
        multiplier = np.exp(mid)
        total_mass = no_mass + multiplier * yes_mass
        ratio = overall / np.maximum(total_mass, 1e-300)
        if multiplier * (yes_mass @ ratio) > target:
            hi = mid
        else:
            lo = mid
    new = w * ratio[bucket] * np.where(hit, multiplier, 1.0)
    new /= new.sum()
    target = float(new[hit].sum())
    masses = new.reshape(-1, 12).sum(1)
    if 1 / (masses @ masses) < 5 or 1 / (new @ new) < 10:
        # A sparse component cannot sustain the full tilt. Back off toward
        # the input while retaining every price-band mass and ESS gate.
        if post.get("room") != NEWCOMER_RULES.name:
            return
        for _ in range(12):
            new = (new + w) * .5
            masses = new.reshape(-1, 12).sum(1)
            if 1 / (masses @ masses) >= 5 and 1 / (new @ new) >= 10:
                target = float(new[hit].sum())
                break
        else:
            return
    from valuation.posterior import quantiles

    post.update(
        w=new,
        q=quantiles(post["v"], new, (0.1, 0.25, 0.5, 0.9)),
        ess=round(1 / float(new @ new)),
        layouts=round(1 / float(masses @ masses)),
        tailCalibration=dict(n=total, yes=yes, base=prob, probability=target, tail=120 - end),
    )


@lru_cache(maxsize=512)
def minimum_cover(required, free, grades):
    """Exact lower bound conditional on filling the marked interior cells.

    An object may extend into adjacent optional space, but never through a
    known item. A timeout means unknown, never a fabricated lower bound.
    """
    if not required or required & ~free:
        return
    shapes = {(w, h) for g, _, w, h, _ in ITEMS if g in grades}
    if not shapes:
        return
    budget = 6000

    @lru_cache(None)
    def covering(index):
        # A search visits many subsets of the same hole. Its first cell
        # has the same candidate rectangles in every subset. Cache only
        # geometry that fits the original mask, in the original DFS order.
        y, x = divmod(index, W)
        choices = []
        for w, h in shapes:
            for j in range(max(0, y + 1 - h), min(y + 1, 11 - h)):
                for i in range(max(0, x + 1 - w), min(x + 1, W + 1 - w)):
                    piece = rect(i, j, w, h)
                    if not piece & ~free:
                        choices.append(piece)
        return choices

    @lru_cache(None)
    def search(remaining):
        nonlocal budget
        budget -= 1
        if budget < 0:
            raise OverflowError
        holes = remaining & required
        if not holes:
            return 0
        best = 121
        for piece in covering((holes & -holes).bit_length() - 1):
            if piece & ~remaining:
                continue
            best = min(best, 1 + search(remaining ^ piece))
            if best == 1:
                return 1
        return best

    try:
        result = search(free)
    except OverflowError:
        return
    finally:
        search.cache_clear()
        covering.cache_clear()
    if result <= 120:
        return result


def lower_bound(tiles, closed, facts):
    if closed not in ("CB", "CBA") or not usable(tiles):
        return
    gap = scan_gap(tiles, complete=closed=="CBA")
    if not gap or not gap[2]:
        return
    grades = "CBASZ"
    if facts.get(8001) in tuple(grades):
        grades = grades[: grades.index(facts[8001]) + 1]
    allowed = "".join(g for i, g in enumerate(grades) if g not in closed and facts.get(8202 + i) != 0)
    return minimum_cover(gap[2], free_mask(tiles), allowed)
