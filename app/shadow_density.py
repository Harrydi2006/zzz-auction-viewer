"""Venue-specific density models shared by live weighting and shadow evaluation."""

import collections, json
from functools import lru_cache
from game_rules import P, NEWCOMER_RULES, WEALTHY
from valuation.venue import venue_data
import numpy as np
from game_rules import ITEMS, GRADES


N = len(ITEMS)
G = np.array([GRADES.index(r[0]) for r in ITEMS] + [5])
V = np.array([r[-1] for r in ITEMS] + [0], float)
A = np.array([r[2] * r[3] for r in ITEMS] + [0])
M = np.column_stack([G[:, None] == np.arange(5), A, V])


def aggregate(ids):
    return np.column_stack([col[ids].sum(1) for col in M.T])


def terms(x):
    c, b, a, s, z, area = x[:, :6].T
    return np.column_stack(
        [
            c,
            b,
            a,
            s,
            z,
            area,
            np.sqrt((s + 0.5) * (z + 0.5)),
            (s + z) / (c + b + a + s + z),
            area / (c + b + a + s + z),
        ]
    )


class Conditional:
    """Calibrate log value conditional on all grade counts and occupied area.
    Denominator approximates independent catalogue draws at the same counts."""

    def __init__(self, rows, freq):
        self.n = len(rows)
        if len(rows) < 8:
            return
        v = V[:-1]
        g = G[:-1]
        self.mu = np.bincount(g, weights=freq * v) / np.bincount(g, weights=freq)
        self.var = np.bincount(g, weights=freq * (v - self.mu[g]) ** 2) / np.bincount(
            g, weights=freq
        )
        x = terms(rows)
        self.center = x.mean(0)
        self.sd = np.maximum(x.std(0), [1, 1, 1, 1, 0.5, 3, 0.5, 0.04, 0.25])
        x = (x - self.center) / self.sd
        y = np.log(rows[:, 6]) - self.reference(rows)[0]
        self.offset = y.mean() * len(rows) / (len(rows) + 16)
        self.beta = np.linalg.solve(
            x.T @ x + 24 * np.eye(x.shape[1]), x.T @ (y - self.offset)
        )
        self.sigma = max(0.18, np.std(y - x @ self.beta, ddof=1))

    @classmethod
    def fit_prior(cls, room, extra):
        from profile_mode import LOCAL
        if not LOCAL or room == "大众场":
            rows = list(extra) if room == "大众场" else prior(room) + list(extra)
            return cls(np.asarray(rows), venue_data(room)[1])
        # Merge the training scatter matrix with local observations. The final
        # column is log value relative to the independent-item baseline.
        state = fitted(room)["sufficient"]
        obj = cls.__new__(cls)
        obj.mu = np.asarray(state["mu"])
        obj.var = np.asarray(state["var"])
        n = state["n"]
        mean = np.asarray(state["mean"])
        scatter = np.asarray(state["scatter"])
        if len(extra):
            rows = np.asarray(extra, float)
            a = np.column_stack([terms(rows), np.log(rows[:,6])-obj.reference(rows)[0]])
            delta = a.mean(0)-mean
            centered = a-a.mean(0)
            scatter += centered.T @ centered + np.outer(delta,delta)*(n*len(a)/(n+len(a)))
            mean += delta*(len(a)/(n+len(a)))
            n += len(a)
        obj.n = n
        obj.center = mean[:-1]
        obj.sd = np.maximum(np.sqrt(scatter.diagonal()[:-1]/n),[1,1,1,1,.5,3,.5,.04,.25])
        obj.offset = mean[-1]*n/(n+16)
        gram = scatter[:-1,:-1]/np.outer(obj.sd,obj.sd)
        target = scatter[:-1,-1]/obj.sd
        obj.beta = np.linalg.solve(gram+24*np.eye(len(target)),target)
        residual = scatter[-1,-1] - 2*obj.beta@target + obj.beta@gram@obj.beta
        obj.sigma = max(.18, np.sqrt(max(0,residual)/(n-1)))
        return obj

    def reference(self, x):
        mu = x[:, :5] @ self.mu
        var = x[:, :5] @ self.var
        sig2 = np.log1p(var / (mu * mu))
        return np.log(mu) - 0.5 * sig2, np.maximum(0.18, np.sqrt(sig2))

    def score(self, rows):
        if self.n < 8:
            return np.zeros(len(rows))
        loc, width = self.reference(rows)
        cond = (
            self.offset
            + np.clip((terms(rows) - self.center) / self.sd, -3, 3) @ self.beta
        )
        y = np.log(rows[:, 6]) - loc
        ratio = np.log(width / self.sigma) + 0.5 * (
            (y / width) ** 2 - ((y - cond) / self.sigma) ** 2
        )
        return 0.55 * self.n / (self.n + 40) * np.clip(ratio, -2, 2)


def table(cat, sigma, room):
    freq = venue_data(room)[1] if room else np.ones(len(ITEMS))
    groups = collections.defaultdict(list)
    for j, (q, c, w, h, p) in enumerate(ITEMS):
        groups[q, w, h, c if cat else None].append(j)
    v = np.array([x[-1] / 1e4 for x in ITEMS])
    grid = np.arange(-3, 4)
    prior = np.exp(-0.5 * grid**2)
    prior /= prior.sum()
    means = np.zeros((len(v), 7))
    like = means.copy()
    for group in groups.values():
        marginal = freq[group] / freq[group].sum()
        a = np.log(v[group])
        z = (a - a.mean()) / max(a.std(), 1e-8)
        x = np.exp(sigma * grid[:, None] * z)
        for i in range(200):
            x *= marginal / (prior @ x)
            x /= x.sum(1, keepdims=True)
            if np.max(abs(prior @ x - marginal)) < 1e-11:
                break
        assert np.allclose(prior @ x, marginal, atol=1e-9)
        means[group] = x @ v[group]
        for j in group:
            like[j] = x[:, v[group] == v[j]].sum(1)
        assert np.allclose(means[group] @ prior, v[group] @ marginal)
    return prior, means, like, v


class Residual:
    """Train a tanh network for log-price residual location and log scale."""

    def __init__(self, room, local=None):
        if room not in ("新贵场", "富豪场") and (
            room != "大众场" or local is None or len(local) < 8
        ):
            raise ValueError(room)
        rows = np.asarray(prior(room) if local is None else local, float)
        self.base = Conditional(rows, venue_data(room)[1])
        x, r = self.features(rows)
        x = np.column_stack((x, np.ones(len(x))))
        rng = np.random.default_rng(8501)
        u = rng.normal(0, 0.25, (x.shape[1], 12))
        v = np.zeros((12, 2))
        for _ in range(140):
            h = np.tanh(x @ u)
            m, l = (h @ v).T
            inv = np.exp(-2 * l)
            grad = np.column_stack(((m - r) * inv, 1 - (r - m) ** 2 * inv))
            du = x.T @ ((grad @ v.T) * (1 - h * h)) + 4 * u
            dv = h.T @ grad + 16 * v
            u -= 0.04 * du / len(x)
            v -= 0.04 * dv / len(x)
        self.u, self.v = u, v

    def features(self, rows):
        c = self.base
        x = np.clip((terms(rows) - c.center) / c.sd, -3, 3)
        r = (
            np.log(rows[:, 6]) - c.reference(rows)[0] - c.offset - x @ c.beta
        ) / c.sigma
        return x, r

    def correction(self, rows):
        x, r = self.features(rows)
        m, l = (np.tanh(np.column_stack((x, np.ones(len(x)))) @ self.u) @ self.v).T
        gain = -l + 0.5 * (r * r - (r - m) ** 2 * np.exp(-2 * l))
        return np.clip(gain, -1, 1) * self.base.n / (self.base.n + 100)


@lru_cache(2)
def model(room):
    from profile_mode import LOCAL
    if not LOCAL:
        return Residual(room)
    result = Residual.__new__(Residual)
    result.base = Conditional.fit_prior(room, ())
    trained = fitted(room)["network"]
    result.u, result.v = np.array(trained["u"]), np.array(trained["v"])
    return result


@lru_cache(2)
def fitted(room):
    return json.loads((P.parent/"trained/priors.json").read_text(encoding="utf8"))["rooms"][room]


def pool(w, values, edges, prob):
    """Logarithmic opinion pool on shared bin support. One vote per model."""
    edges = np.asarray(edges, float)
    prob = np.asarray(prob, float)
    if (
        edges.shape != (31,)
        or prob.shape != (32,)
        or not np.all(np.diff(edges) > 0)
        or not np.all(np.isfinite(edges))
        or not np.isfinite(prob).all()
        or prob.min() < 0
        or not np.isclose(prob.sum(), 1)
    ):
        raise ValueError("invalid new-rich forecast")
    ix = np.searchsorted(edges, values, side="right")
    q = np.bincount(ix, weights=w, minlength=32)
    if prob[q > 0].sum() == 0:
        return w
    m = w * np.sqrt(np.maximum(prob[ix], 1e-12) / q[ix])
    return m / m.sum()


def reweight(room, rows, layout, w, a, b, forecast=None, residual=None):
    if forecast is not None and room != "新贵场":
        raise ValueError("wrong venue")

    def ess(p):
        z = np.bincount(layout, weights=p)
        return np.array([1 / (p @ p), 1 / (z @ z)])

    floor = np.minimum([32, 12], ess(w))

    def guard(p, backup):
        if not np.all(np.isfinite(p)) or p.min() <= 0:
            return backup
        p = p / p.sum()
        return p if np.all(ess(p) + 1e-9 >= floor) else backup

    def adjust(logratio, backup):
        return guard(w * np.exp(np.clip(logratio, -1.25, 1.25)), backup)

    counts = adjust(a, w)
    joint = adjust(a + b, w)
    density = adjust(a + b + (residual or model(room)).correction(rows), joint)
    out = dict(counts=counts, joint=joint, density=density)
    if forecast is not None:
        for k, src in [("network", w), ("hybrid", density)]:
            out[k] = guard(pool(src, rows[:, 6], *forecast), src)
    return out


@lru_cache(None)
def prior(room):
    if room not in (NEWCOMER_RULES.name, WEALTHY.name):
        raise ValueError(room)
    data = json.loads(
        (
            P / "valuation" / ("wealthy.json" if room == "富豪场" else "newcomer.json")
        ).read_bytes()
    )

    return data["jointRows"]


@lru_cache(None)
def latent(room, category):
    p, _, like, _ = table(category, 0.3, room)
    ratio = np.log(like / (like @ p)[:, None])
    return np.log(p), np.vstack([ratio, np.zeros((1, len(p)))])
