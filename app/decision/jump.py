"""Conditional distribution of the next observed rival raise. Display only."""

import math
import numpy as np
from game_rules import CARDS, WEALTHY as W
from selection_evidence import Reveal
from .auction_edge import posterior


# arena128 hybrid, 69 training games, 211 observed replies.
# Leader-specific award and roster columns were identically zero in training.
# The multi-tick tail uses Laplace smoothing, conditional on at least two ticks.
CUTOFF = "20261219-000000"
MU = np.array([
    4.559715639810, 3.066350710900, 0.260663507109, 7.465360402844,
    2.374407582938, 1.156398104265, 0.350710900474, 2.905644763033,
    1.173277124060, 2.715639810427, 1.095502937919,
])
SD = np.array([
    2.014059096045, 0.941590592469, 0.438996632300, 2.180664994836,
    2.368255503048, 1.403851949633, 0.653272452706, 2.339080320190,
    0.562797827206, 2.587738485129, 0.888514889196,
])
BETA = np.array([
    -1.866831287360, -0.491083882608, 0.041040193233, -0.143863776064,
    -0.038374178231, -0.095816260908, 0.051272559334, -0.162034361962,
    0.385560213178, -0.087616365545, 0.075118197618, -0.084881419297,
])
TAIL = 25 / 33


def context(hist, awards, stage, stamp):
    v, w = posterior(hist)
    mean = float(v @ w)
    sd = math.sqrt(w @ ((v - mean) ** 2))
    if not math.isfinite(mean + sd) or mean <= 0:
        raise ValueError("invalid opening estimate")
    count = sum(
        a.get("status") == "observed_zero" and a.get("seat") in (2, 3, 4)
        and a.get("cardId") in CARDS and a["round"] < stage
        and 0 <= a["confirmedAt"] <= a["zeroEnd"] < stamp
        for a in awards
    )
    return stage, mean / 1e6, sd / 1e6, count


def features(opening, price, own, stamp, previous, us, count):
    stage, mean, sd, awards = opening
    gap = (stamp - previous[1]) / 1000 if previous else 0
    jump = (price - previous[0]) // W.increment if previous else 0
    return np.array([
        price / 1e6, stage, own, mean, count, jump, us, mean - price / 1e6,
        sd, awards, math.log1p(min(20, gap)),
    ])


def predict(x, mu=MU, sd=SD, beta=BETA, tail=TAIL):
    z = np.clip((x - mu) / sd, -3, 3)
    double = 1 / (1 + math.exp(-float(beta[0] + z @ beta[1:])))
    return [1 - double, double * (1 - tail), double * tail]


class Live:
    """One match. Track only stable prices, without the post-game attempts OCR."""

    def __init__(self):
        self.opening = self.fingerprint = self.pending = self.last = None
        self.count = self.us = 0
        self.forecast = None

    def observe(self, stamp, state, model, seat, lot_frames, awards):
        stage = state["round"]
        price = model.get("currentPrice")
        q = model.get("q")
        if (stage not in (2, 3, 4) or not q or len(q) != 4 or list(q) != sorted(q)
                or state.get("issue") or model.get("partial") or model.get("error")
                or model.get("mode") in ("wait", "stop", "done") or not model.get("hist")):
            self.fingerprint = self.pending = None
            return
        if self.opening is not None and self.opening[0] != stage:
            return
        if self.opening is None:
            # Match the first repeated valuation in round_log.extract. Freeze it
            # even when the opening price hasn't appeared yet.
            fp = (stage, q, state["facts"], state["tiles"], Reveal.recorded(state))
            if fp == self.fingerprint:
                if lot_frames:
                    from seat_log import attach

                    temp = {"bidHistory": []}
                    attach(temp, lot_frames)
                    awards = temp.get("lotAwards", ())
                self.opening = context(model["hist"], awards, stage, stamp)
            self.fingerprint = fp

        if (type(price) is not int or price < W.start or not W.legal_price(price)
                or seat not in (1, 2, 3, 4) or model.get("subsetNote")):
            self.pending = None
            return
        key = price, seat, stage
        if not self.pending or self.pending[0] != key or not 0 < stamp - self.pending[1] <= 1200:
            self.pending = key, stamp
            return
        start = self.pending[1]
        self.pending = key, stamp
        if self.last and price <= self.last[0]:
            return self.forecast if key == (self.last[0], *self.last[2:]) else None
        own = seat == 1
        self.forecast = None
        if self.opening:
            x = features(self.opening, price, own, start, self.last, self.us, self.count)
            self.forecast = predict(x)
        self.last = price, start, seat, stage
        self.count += 1
        self.us += int(own)
        return self.forecast
