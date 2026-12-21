"""Venue inputs. No OCR, bidding policy or recorded test-game prices."""

import json
from functools import lru_cache

import numpy as np
from game_rules import CURRENT_FROM, GRADES, ITEMS, PUBLIC, NEWCOMER_RULES, WEALTHY, P

NEWCOMER = NEWCOMER_RULES.name

GRADE = np.array([GRADES.index(r[0]) for r in ITEMS])
PRICE = np.array([r[-1] for r in ITEMS])
SHAPES = tuple(sorted({(r[2], r[3]) for r in ITEMS}))
SIZE = np.array([SHAPES.index(tuple(r[2:4])) for r in ITEMS])


@lru_cache(3)
def venue_data(room):
    frozen = json.loads((P/"initial_stock.json").read_text(encoding="utf8"))
    if frozen["cut"] != CURRENT_FROM or frozen["publicDay"] < CURRENT_FROM:
        raise ValueError("先验数据批次与版本不一致")
    ids = None
    if room == PUBLIC.name:
        with np.load(P/"low.npz", allow_pickle=False) as seed:
            if str(seed["cut"]) != CURRENT_FROM:
                raise ValueError("大众场先验日期不符")
            freq=seed["freq"]
            totals=seed["gross"]
            occupancy=tuple(seed["occupancy"])
    elif room in (NEWCOMER, WEALTHY.name):
        filename = "newcomer.json" if room == NEWCOMER else "wealthy.json"
        data=json.loads((P/"valuation"/filename).read_text(encoding="utf8"))
        if data["room"] != room or data["cut"]!=CURRENT_FROM or min(data["days"])<CURRENT_FROM:
            raise ValueError(room+"先验日期或场次不符")
        rows = np.array(data["jointRows"],int)
        if data.get("trained"):
            stats = fitted_room(room)
            freq = np.array(stats["freq"])
        else:
            freq = Catalogue(rows).weight
        totals = rows[:, 6]
        occupancy = (float(rows[:, 5].mean()), max(1.0, float(rows[:, 5].std())))
        if data.get("trained"):
            occupancy = tuple(stats["occupancy"])
        ids = None
    else:
        raise ValueError("未配置该场次的估值先验")
    profiles = frozen["profiles"][room]
    if room != PUBLIC.name and rows[:, :5].tolist() != profiles:
        raise ValueError("场次件数统计与价格统计不一致")
    freq.setflags(write=False)
    totals.setflags(write=False)
    return tuple(map(tuple, profiles)), freq, occupancy, totals, ids


class Catalogue:
    def __init__(self, rows):
        # A date-unknown historical popularity vector cannot be used as
        # evidence for the new economy. Start from catalogue support.
        base = np.ones(len(ITEMS))
        target = rows[:, 6].mean()
        counts = rows[:, :5].mean(0)

        def probabilities(beta):
            w = base * (PRICE / 1e5) ** (-beta)
            return w / np.bincount(GRADE, weights=w)[GRADE]

        # One nuisance parameter, determined by the venue mean alone.
        lo, hi = -2.0, 2.0
        for _ in range(55):
            mid = (lo + hi) * 0.5
            mu = counts @ np.bincount(GRADE, weights=probabilities(mid) * PRICE)
            if mu > target:
                lo = mid
            else:
                hi = mid
        self.beta = mid
        self.weight = probabilities(mid)
        self.refit(rows)

    def refit(self, rows):
        # Gross totals cannot reliably resolve cheap grades. Keep C and B
        # fixed and regularize the three expensive grade means towards the
        # catalogue, in units of their within-grade price deviations.
        x, y = rows[:, :5], rows[:, 6]
        mu = np.bincount(GRADE, weights=self.weight * PRICE)
        sd = np.sqrt(np.bincount(GRADE, weights=self.weight * (PRICE - mu[GRADE]) ** 2))
        design = x[:, 2:] * sd[2:]
        residual = y - x @ mu
        best = np.inf
        for strength in 2.0 ** np.arange(-3, 10):
            precision = design.T @ design + np.eye(3) * strength * max(
                1.0, np.mean(residual**2)
            )
            inv = np.linalg.solve(precision, design.T)
            coef = inv @ residual
            leverage = np.einsum("ij,ji->i", design, inv)
            errors = (residual - design @ coef) / np.maximum(1.0 - leverage, 1.0e-12)
            if np.mean(abs(errors)) < best:
                best = np.mean(abs(errors))
                self.strength = float(strength)
                target = mu + sd * np.r_[0.0, 0.0, coef]
        # Exponential tilting within each oriented shape preserves its
        # frequency and cannot introduce nonexistent catalogue prices.
        for k in range(2, 5):
            idx = GRADE == k
            val = PRICE[idx]
            base = self.weight[idx]
            size = SIZE[idx]
            mass = np.bincount(size, weights=base)
            lo, hi = -12.0, 12.0
            for _ in range(42):
                a = (lo + hi) / 2
                w = base * np.exp(a * val / val.max())
                w *= mass[size] / np.bincount(size, weights=w)[size]
                if w @ val > target[k]:
                    hi = a
                else:
                    lo = a
            self.weight[idx] = w
        self.means = np.bincount(GRADE, weights=self.weight * PRICE)

@lru_cache(1)
def wealthy_rows():
    return np.array(json.loads((P/"valuation/wealthy.json").read_text(encoding="utf8"))["jointRows"],int)


@lru_cache(3)
def fitted_room(room):
    return json.loads((P.parent/"trained/priors.json").read_text(encoding="utf8"))["rooms"][room]


@lru_cache(1)
def wide_kernel():
    data = json.loads((P/"valuation/wealthy.json").read_text(encoding="utf8"))
    if data.get("trained"):
        model = fitted_room(WEALTHY.name)["wideKernel"]
        hist = np.asarray(model["hist"])
        return hist[:, :3], hist[:, 4], hist[:, 3] * 50000, model["maxValue"], model["width"]
    ref = wealthy_rows()
    values = ref[:, 6]
    width = max(250000.0, 1.06 * values.std() * len(ref) ** (-0.2))
    return ref, 1, values, values.max(), width
