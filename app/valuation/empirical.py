"""Wealthy E: exact opening gross and kernel transfer to feasible draws."""
import numpy as np

from game_rules import WEALTHY
from .posterior import quantiles, gap_estimate


class Empirical:
    def __init__(self, values, scale):
        self.v = np.asarray(values, dtype=np.int64)
        self.scale = np.asarray(scale, dtype=float)
        if (self.v.ndim != 1 or not len(self.v) or self.scale.shape != self.v.shape
                or not np.all(np.isfinite(self.scale)) or np.any(self.scale <= 0)
                or np.any(self.v <= 0) or np.any(np.diff(self.v) < 0)):
            raise ValueError("Invalid empirical prior")
        self.w = np.full(len(self.v), 1 / len(self.v))

    @staticmethod
    def kernel(history, draws):
        return np.exp(-0.5 * ((history[:, None] - draws[None, :]) / WEALTHY.increment) ** 2)

    @classmethod
    def prepare(cls, bank, prices, verified):
        """Once per match, after binding item and tail history, before any clues."""
        from .service import compute

        if bank.room != WEALTHY.name:
            raise ValueError("E requires the wealthy room")
        history = np.sort(np.array([*bank.total, *verified], dtype=np.int64))
        # Use the same simulator (including its normal recent-price correction)
        # on both sides of the likelihood ratio. Never include the current box.
        opening = [compute(bank, [], {}, "", (0, 0), prices, None, n=448, seed=s)
                   for s in (71007, 71008, 71009)]
        v = np.concatenate([p["v"] for p in opening])
        w = np.concatenate([p["w"] for p in opening]) / len(opening)
        norm = np.zeros(len(history))
        for i in range(0, len(v), 512):
            norm += cls.kernel(history, v[i:i+512]) @ w[i:i+512]
        if not np.all(norm > 0):
            raise ValueError("Insufficient opening support for E")
        return cls(history, np.full(len(history), 1 / len(history)) / norm)

    def opening(self):
        # Preserve duplicates and keep empirical prices separate from item draws.
        return dict(v=self.v, w=self.w, q=quantiles(self.v, self.w, (.1, .25, .5, .9)),
                    ess=len(self.v), room=WEALTHY.name, solver="empirical")

    def condition(self, post, evidence):
        """Transfer historical mass only to solver-supported candidates."""
        from .quality import effective

        if post.get("cellPrice") or post.get("empirical"):
            return post
        v, w = post["v"], post["w"].copy()
        take = w > 0
        vals, idx = np.unique(v[take], return_inverse=True)
        factor = np.concatenate([self.scale @ self.kernel(self.v, vals[i:i+512])
                                 for i in range(0, len(vals), 512)])
        w[take] *= factor[idx.ravel()]
        total = w.sum()
        if not np.isfinite(total) or total <= 0:
            return post
        w /= total
        ess = 1 / (w @ w)
        from .calibrate import pooled_price
        # Apply the transfer to each valid component before any downstream
        # model. Standalone estimates still need 32 draws and 12 layouts.
        minimum, shapes = (10, 5) if pooled_price.get() else (32, 12)
        if ess < minimum:
            return post
        new = dict(post, w=w, ess=round(ess), empirical=True,
                   q=quantiles(v, w, (.1, .25, .5, .9)))
        if "layouts" in post:
            a = w.reshape(-1, 12).sum(1)
            layouts = 1 / (a @ a)
            if layouts < shapes:
                return post
            new["layouts"] = round(layouts)
        if new.get("gradeGuide"):
            effective(new)
            if pooled_price.get() and (new["ess"] < minimum or new.get("layouts", shapes) < shapes):
                return post
        if "scanHits" in new:
            new["scanGap"] = dict(new["scanGap"], innerCovered=float(w[new["scanHits"]].sum()))
        if "packing" in new:
            new["packing"] = gap_estimate([dict(t) for t in evidence.tiles], new, dict(evidence.facts))
        return new
