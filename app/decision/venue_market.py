"""Per-venue prior for the shared Bellman policy.

Dated post-adjustment last-visible bids are a proxy for a competing cap.
They are never recorded as individual replies, jumps, delays or local games.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from game_rules import NEWCOMER_RULES, WEALTHY

from .opponents import Model


@lru_cache(2)
def closes(rules=NEWCOMER_RULES):
    filename = {NEWCOMER_RULES: "newcomer_closes.json", WEALTHY: "wealthy_closes.json"}[
        rules
    ]
    data = json.loads(Path(__file__).with_name(filename).read_text(encoding="utf8"))
    return np.array(
        [
            (int(stage), int(price), n)
            for stage, prices in data.items()
            for price, n in prices.items()
        ]
    )


class NewcomerMarket:
    rules = NEWCOMER_RULES

    def __init__(self, rows):
        self.rows = rows
        self.local = Model(rows, self.rules) if rows else None
        self.maxprice = max(
            int(closes(self.rules)[:, 1].max()), self.local.maxprice if rows else 0
        )
        self.groups = {
            own: [b for _, b in rows if b["own"] == own] for own in (True, False)
        }

    def summary(self):
        stats = (
            self.local.summary()
            if self.local
            else dict(
                games=0, ownGames=0, observations=0, own=0, yes=0, steps=0, single=0
            )
        )
        return dict(
            stats,
            room=self.rules.name,
            publicCloses=int(closes(self.rules)[:, 2].sum()),
        )

    def detail(self, price, stage, mean):
        own = self.groups[True]
        same = [b for b in own if b["price"] == price]
        return dict(
            self.summary(),
            exact=len(same),
            exactYes=sum(b["reply"] for b in same),
            source="newcomer" if self.rules == NEWCOMER_RULES else "wealthy",
            extrapolated=not own or price > max(b["price"] for b in own),
        )

    def curves(self, prices, stage, mean, shock=0.0):
        # Reaching a tick is conditional evidence. Shrink sparse within-round
        # tails toward other rounds in THIS room. Virtual observations have
        # bounded weight so actual reply outcomes can override them.
        rd, close, n = closes(self.rules).T
        weight = n * ((rd == stage) + 1 / np.sqrt(n.sum()))
        reached = (prices[:, None] <= close) @ weight
        ahead = (prices[:, None] < close) @ weight
        # An observed rival offer proves their price was reached. Our own
        # hypothetical jump proves nothing about willingness to follow.
        # Conditioning on our own amount would discard all cheaper closes
        # and make an unsupported high jump appear almost certain to sell on.
        step = self.rules.increment
        result = []
        for own in (True, False):
            rows = self.groups[own]
            exposure = np.full_like(reached, weight.sum()) if own else reached
            prior = (ahead + 0.5) / (exposure + 1.0)
            strength = np.sqrt(np.maximum(1.0, exposure))
            yes = strength * prior
            total = strength.copy()
            # No observed jumps yet: a one-tick transition, never a low-room kernel.
            kernel = np.eye(len(prices), k=1)
            if rows:
                local = np.array([b["price"] for b in rows])
                same = np.array([b["stage"] == stage for b in rows])
                bandwidth = max(step, 1.06 * local.std() * len(rows) ** (-0.2))
                weights = np.exp(-0.5 * ((prices[:, None] - local) / bandwidth) ** 2)
                weights *= np.where(same, 1.0, 1 / np.sqrt(len(rows)))
                yes += weights @ np.array([float(b["reply"]) for b in rows])
                total += weights.sum(1)
                if len(self.local.jump[own]):
                    kernel = self.local.transitions(len(prices), own, stage)
            q = yes / total
            q = np.clip(q + shock * np.sqrt(q * (1 - q) / (total + 1)), 0.0, 1.0)
            q[0] = 1.0
            q[-1] = 0.0
            result.append((q, kernel))
        return result


class WealthyMarket(NewcomerMarket):
    rules = WEALTHY

    def curves(self, prices, stage, mean, shock=0.0):
        return self._split(tuple(prices),stage,shock)

    @lru_cache(maxsize=24)
    def _split(self, grid, stage, shock):
        # Local labels measure the next response, never the final value.
        # Give each side its own history. One game contributes at most
        # one unit per queried tick even on a long alternating price path.
        if not self.rows:
            return self._shared(grid,stage,shock)
        prices=np.asarray(grid)
        prior=self._shared_prior(grid,stage)
        step=np.eye(len(prices),k=1)
        result=[]
        for own in (True,False):
            rows=[(g,b) for g,b in self.rows if b["own"]==own]
            strength=4.
            yes=strength*prior
            total=np.full(len(prices),strength)
            if rows:
                keys,inv=np.unique([g for g,_ in rows],return_inverse=True)
                idx=inv.ravel()
                values=np.array([b["price"] for _,b in rows])
                same=np.array([b["stage"]==stage for _,b in rows])
                labels=np.array([float(b["reply"]) for _,b in rows])
                distance=(prices[:,None]-values)/(2*self.rules.increment)
                weights=np.exp(-.5*distance**2)*np.where(same,1.,.5)
                sums=np.stack([np.bincount(idx,row,minlength=len(keys)) for row in weights])
                weights/=np.maximum(1.,sums[:,idx])
                yes+=weights@labels
                total+=weights.sum(axis=1)
            q=yes/total
            q=np.clip(q+shock*np.sqrt(q*(1-q)/(total+1)),.001,.999)
            q[0],q[-1]=1.,0.
            result.append((q,step))
        return result

    @lru_cache(maxsize=24)
    def _shared_prior(self, grid, stage):
        prices=np.asarray(grid)
        rd,close,n=closes(self.rules).T
        weight=n*((rd==stage)+1/np.sqrt(n.sum()))
        reached=(prices[:,None]<=close)@weight
        ahead=(prices[:,None]<close)@weight
        return (ahead+.5)/(reached+1.)


    @lru_cache(maxsize=24)
    def _shared(self, grid, stage, shock):
        """One latent rival ceiling for both actions, conditional on reaching i.

        A jump is one observation of willingness to continue, not evidence
        that our participation changes the other seats' spending limits.
        The distribution of historical closing prices already includes jumps.
        """
        prices=np.asarray(grid)
        rd, close, n = closes(self.rules).T
        w = n * ((rd == stage) + 1 / np.sqrt(n.sum()))
        reached = (prices[:, None] <= close) @ w
        ahead = (prices[:, None] < close) @ w
        strength = np.sqrt(np.maximum(1., reached))
        yes = strength * (ahead + .5) / (reached + 1.)
        total = strength.copy()
        # Bound the influence of any single game at each price. Pool
        # replies to our bids and to rivals, retaining stage and price.
        for game in sorted({g for g,_ in self.rows}):
            rows = [b for g,b in self.rows if g==game]
            distance = (prices[:,None]-np.array([b["price"] for b in rows])) / self.rules.increment
            weights = np.exp(-.5*distance**2) * [1. if b["stage"]==stage else .25 for b in rows]
            weights /= np.maximum(1., weights.sum(1, keepdims=True))
            yes += weights @ np.array([b["reply"] for b in rows], float)
            total += weights.sum(1)
        q = yes / total
        q = np.clip(q + shock*np.sqrt(q*(1-q)/(total+1)), .001, .999)
        q[0],q[-1] = 1.,0.
        # Move through the ceiling grid one tick at a time. The observed
        # screen price may skip any number of ticks on the next frame.
        step = np.eye(len(q), k=1)
        return [(q,step),(q,step)]

    def purchase_values(self, prices, values, weights):
        """Approximate a winning offer by a historical visible close <= offer.

        Kernel regression on gross with Jeffreys smoothing. Do not use the
        current hammer, do not lift the board mean by bidding higher.
        """
        grid, prob = close_probability(tuple(prices))
        ix = np.searchsorted(grid, values).clip(1, len(grid) - 1)
        blend = np.clip((values - grid[ix - 1]) / (grid[ix] - grid[ix - 1]), 0, 1)

        def project(w):
            mass = np.bincount(ix, weights=w * blend, minlength=len(grid))
            mass += np.bincount(ix - 1, weights=w * (1 - blend), minlength=len(grid))
            return prob @ mass

        return np.minimum(
            values @ weights, project(values * weights) / project(weights)
        )


@lru_cache(4)
def close_probability(prices):
    from game_rules import P

    data = json.loads((P / "valuation/wealthy.json").read_text(encoding="utf8"))
    if data.get("trained"):
        params=json.loads((P.parent/"trained/priors.json").read_text(encoding="utf8"))["rooms"][WEALTHY.name]["closeKernel"]
        lookup=np.vstack([params["floor"],params["cdf"]])
        idx=np.searchsorted(params["prices"],prices,side="right")
        return np.arange(lookup.shape[1])*50000.,lookup[idx]
    pair = [
        (r[-1], p)
        for r, p in zip(data["jointRows"], data["visibleCloses"], strict=True)
        if p
    ]
    gross, close = np.asarray(pair).T
    bandwidth = max(WEALTHY.increment, 1.06 * gross.std() * len(gross) ** (-0.2))
    grid = np.arange(0, gross.max() + 4 * bandwidth, 50000.0)
    kernel = np.exp(-0.5 * ((gross[:, None] - grid) / bandwidth) ** 2)
    odds = (0.5 + (np.asarray(prices)[:, None] >= close) @ kernel) / (
        1.0 + kernel.sum(0)
    )
    return grid, odds
