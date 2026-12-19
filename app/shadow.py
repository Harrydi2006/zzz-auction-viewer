"""Shared reweighting of verified candidates and paired, passive scoring."""

from functools import lru_cache
from game_rules import WEALTHY

from concurrent.futures import ThreadPoolExecutor
import json, time
from copy import deepcopy
import numpy as np
from game_rules import (
    PUBLIC,
    NEWCOMER_RULES,
    VENUES,
    current_match,
    recorded_venue,
)
from valuation.posterior import compress, quantiles
from valuation.service import supported
from viewer_version import VERSION

POOL = ThreadPoolExecutor(1, thread_name_prefix="shadow")


def history(folder, key, room):
    from stock import amount
    from learning_gate import assess
    import shadow_density as d

    rows = []
    for path in sorted((folder / "rounds").glob("*.json")):
        if path.stem[:15] >= key[:15] or path.is_symlink():
            continue
        try:
            g = json.loads(path.read_bytes())
            if (
                path.stem != g["id"]
                or recorded_venue(g) != room
                or not current_match(g)
            ):
                continue
            slots, review = assess(g)
            if not slots or review.get("status") != "accepted":
                continue
            items = g["stock"]["items"]
            rows.append(
                [sum(t["q"] == q for t in items) for q in d.GRADES]
                + [sum(t["w"] * t["h"] for t in items), amount(g)]
            )
        except (ValueError, KeyError, TypeError, OSError, AttributeError, IndexError):
            continue
    train = rows if room == PUBLIC.name else d.prior(room) + rows
    cond = d.Conditional(np.array(train), d.venue_data(room)[1])
    net = d.Residual(room, rows) if room == PUBLIC.name and len(rows) >= 8 else None
    return cond, net, len(rows)


def predict(room, frame, source, prior, layers=None):
    import shadow_density as d

    cond, residual, n = prior
    v, w, layout, ids = source
    w = w / w.sum()
    if np.ptp(v) == 0 or ids is None:
        return v, w, w, n, "shared_constraint"
    if room == PUBLIC.name and residual is None:
        return v, w, w, n, "cold_start"
    rows = d.aggregate(ids)
    if not np.array_equal(rows[:, 6], v):
        raise ValueError("candidate mismatch")
    lp, x = d.latent(room, False)
    # Avoid materializing a draws x items x latent-states temporary.
    b = np.logaddexp.reduce(
        lp + np.column_stack([col[ids].sum(1) for col in x.T]), axis=1
    )
    forecast = None
    if room == NEWCOMER_RULES.name:
        from shadow_net import forecast as read

        try:
            forecast = read(frame)
        except (FileNotFoundError, ValueError, IndexError, KeyError):
            # Unsupported clue or tile encoding. Keep the logic and residual model.
            forecast = None

    arms = d.reweight(room, rows, layout, w, cond.score(rows), b, forecast, residual)
    if layers is not None:
        layers.extend((w, arms["counts"], arms["joint"]))
    m = arms["hybrid" if forecast else "density"]
    kind = "now59a" if forecast else "residual"
    if np.array_equal(m, w):
        kind = "unchanged"
    elif room == WEALTHY.name and np.array_equal(m, arms["joint"]):
        # The support guard can accept the joint prior but reject the network.
        kind = "joint_only"
    return v, w, m, n, kind


@lru_cache(4)
def live_prior(rows):
    import shadow_density as d

    room = WEALTHY.name
    cond = d.Conditional(np.asarray(d.prior(room) + list(rows)), d.venue_data(room)[1])
    return cond, None, len(rows)


def live_estimate(bank, post, evidence):
    """Reweight once after all solver fallbacks. Preserve exact support and the matched control."""
    if bank.room != WEALTHY.name or "_control" in post:
        return post
    from valuation.posterior import gap_estimate
    from valuation.quality import effective

    control = post["w"]

    def fallback(reason):
        return dict(post, _control=control, hybridKind=reason)

    try:
        src = post.get("source")
        if not hasattr(src, "ids") or len(src.ids) != len(control) or len(control) % 12:
            return fallback("shared_constraint")
        if getattr(src, "room", bank.room) != bank.room:
            return fallback("venue_mismatch")
        mask = control > 0
        data = (
            post["v"][mask],
            control[mask],
            np.flatnonzero(mask) // 12,
            src.ids[mask],
        )
        layers = [] if getattr(bank, "joint_temperature", False) else None
        _, _, m, _, kind = predict(bank.room, {}, data, live_prior(bank.hybrid_rows), layers)
        if kind not in ("residual", "joint_only"):
            return fallback(kind)
        weights = np.zeros_like(control, dtype=float)
        weights[mask] = m
        if not np.isfinite(m).all() or m.min() <= 0 or abs(m.sum() - 1) > 1e-8:
            return fallback("invalid_weights")
        new = dict(
            post,
            w=weights,
            q=quantiles(post["v"], weights, (0.1, 0.25, 0.5, 0.9)),
            _control=control,
            hybridKind=kind,
        )
        # Match the solver's ESS definition. Only the grade-guide route
        # resamples ancestors. Unanchored layouts may all share placeholder coordinates.
        new["ess"] = min(post["ess"], round(1 / float(m @ m)))
        if "layouts" in new:
            mass = weights.reshape(-1, 12).sum(1)
            new["layouts"] = min(post["layouts"], round(1 / float(mass @ mass)))
        if new.get("gradeGuide"):
            effective(new)
        if not supported(new) or any(
            new.get(k, limit) < min(post.get(k, limit), limit)
            for k, limit in (("ess", 32), ("layouts", 12))
        ):
            return fallback("support_guard")
        if "scanHits" in new:
            new["scanGap"] = dict(
                new["scanGap"], innerCovered=float(weights[new["scanHits"]].sum())
            )
        if "packing" in new:
            new["packing"] = gap_estimate(
                [dict(t) for t in evidence.tiles], new, dict(evidence.facts)
            )
        if layers:
            new["_temperatureLayers"] = (mask, *layers)
        return new
    except (
        ValueError,
        ArithmeticError,
        IndexError,
        KeyError,
        TypeError,
        AssertionError,
        MemoryError,
    ) as err:
        return fallback("fallback_" + type(err).__name__)


RANK_EDGES = np.array([0.0, 0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975, 1.0])


def past_ranks(folder, key):
    from stock import amount
    # Only completed, independently verified wealthy games. A prior offline
    # replay may seed a game, but a live measurement always supersedes it.
    try:
        seed = json.loads((folder / "wealthy-ranks-v105.json").read_bytes())
        if not isinstance(seed, dict):
            seed = {}
    except (ValueError, OSError):
        seed = {}
    values = []
    for path in sorted((folder / "rounds").glob("*.json")):
        if path.is_symlink() or path.stem[:15] >= key[:15]:
            continue
        try:
            g = json.loads(path.read_bytes())
            if (
                g["id"] != path.stem
                or recorded_venue(g) != WEALTHY.name
                or not current_match(g)
                or not g.get("valueEligible")
            ):
                continue
            y = amount(g)
            if not y:
                continue
            c = g.get("comparison") or {}
            if c.get("livePolicy") == "E_joint_nn":
                if c.get("status") != "scored" or c.get("truth") != y:
                    continue
                rank = c["finalPair"]["hybrid"]["pit"]
            else:
                item = seed.get(path.stem)
                if not item or item["truth"] != y:
                    continue
                rank = item["pit"]
            if type(rank) in (int, float) and 0 <= rank <= 1:
                values.append(rank)
        except (OSError, TypeError, AttributeError, KeyError, ValueError):
            continue
    return tuple(values)


def rank_pair(post, n, future):
    ranks = future.result()
    result = paired(post, n)
    values, inverse = np.unique(post["v"], return_inverse=True)
    mass = np.bincount(inverse.ravel(), weights=post["w"])
    mass /= mass.sum()
    cdf = mass.cumsum().clip(0, 1)
    cdf[-1] = 1.0
    bins = np.histogram(ranks, RANK_EDGES)[0] + 40 * np.diff(RANK_EDGES)
    curve = np.r_[0.0, bins.cumsum() / bins.sum()]
    adjusted = np.diff(np.r_[0.0, np.interp(cdf, RANK_EDGES, curve)])
    result["calibrated"] = summary(values, adjusted)
    result["calibrationN"] = len(ranks)
    # Truth is not available until the journal has closed.
    result["_rank"] = (values, cdf)
    return result


def paired(post, n):
    return dict(
        kind=post["hybridKind"],
        history=n,
        original=summary(post["v"], post["_control"]),
        hybrid=summary(post["v"], post["w"]),
    )


def summary(v, w):
    return dict(
        mean=round(v @ w),
        q=[int(x) for x in quantiles(v, w)],
        samples=compress(v, w, 128),
    )


def evaluate(future):
    v, w, m, n, kind = future.result()
    result = dict(
        kind=kind,
        history=n,
        original=summary(v, w),
        hybrid=summary(v, m),
    )
    return result


class Match:
    def __init__(self, folder, key):
        self.folder = folder
        self.key = key
        self.room = None
        self.events = {}
        self.jobs = {}
        self.errors = 0
        self.ranks = None
        self.last_bid = None

    def observe(self, reader, out, state, seq, t):
        phase = state["phase"]
        room = state.get("venue")
        if (
            room not in VENUES
            or not state.get("room")
            or state.get("venueConflict")
            or state.get("issue")
            or out.get("error")
            or phase not in ("buy", "lot", "pub", "bid")
        ):
            return
        post = getattr(reader, "p", None)
        if not supported(post) or not out.get("q") or out.get("partial"):
            return
        r = state["round"]
        if r not in (1, 2, 3, 4):
            return
        if self.room is None:
            self.room = room
            self.live = room == WEALTHY.name and hasattr(
                getattr(reader, "bank", None), "hybrid_rows"
            )
            if self.live and hasattr(reader.bank, "empirical_prior"):
                self.ranks = POOL.submit(past_ranks, self.folder, self.key)
            if not self.live:
                self.prior = POOL.submit(history, self.folder, self.key, room)
        if self.room != room:
            return
        if self.live:
            box = getattr(reader, "box", None)
            selected = box if box and box.get("progress", {}).get("batches") else post
            if "_control" not in selected:
                if not selected.get("cellPrice"):
                    return
                selected = dict(
                    selected, _control=selected["w"], hybridKind="shared_constraint"
                )
            # Same samples, same publication, no independent solve or future evidence.
            batches = selected.get("progress", {}).get("batches", 0)
            if (
                phase == "bid"
                and self.ranks is not None
                and not selected.get("cellPrice")
            ):
                # Keep only the newest final publication. Never feed calibrated
                # weights to the reader, the sampling stream or the menu.
                self.last_bid = (
                    dict(
                        seq=seq,
                        t=t,
                        phase=phase,
                        round=r,
                        cap=out.get("cap"),
                        batches=batches,
                        displayedMean=(out.get("hist") or {}).get("mean"),
                        displayedQ=list(map(int, out["q"])),
                        finalPair=True,
                    ),
                    {k: selected[k] for k in ("w", "v", "_control", "hybridKind")},
                    len(reader.bank.hybrid_rows),
                )
            elif phase == "bid" and selected.get("cellPrice"):
                self.last_bid = None
            key = (phase, r, bool(batches))
            if key not in self.events:
                meta = dict(
                    seq=seq,
                    t=t,
                    phase=phase,
                    round=r,
                    cap=out.get("cap"),
                    batches=batches,
                    displayedMean=(out.get("hist") or {}).get("mean"),
                    displayedQ=list(map(int, out["q"])),
                )
                self.events[key] = (
                    meta,
                    POOL.submit(
                        paired,
                        {k: selected[k] for k in ("w", "v", "_control", "hybridKind")},
                        len(reader.bank.hybrid_rows),
                    ),
                )
            return
        key = (phase, r)
        if key in self.events:
            return
        if len(self.events) >= 64:
            return
        token = (id(post), reader.key, reader.hero)
        if token not in self.jobs:
            take = post["w"] > 0
            src = post.get("source")
            ids = None
            if (
                hasattr(src, "ids")
                and len(src.ids) == len(take)
                and post.get("solver") != "unit-price"
            ):
                ids = src.ids[take].astype(np.int32)
            data = (
                post["v"][take].copy(),
                post["w"][take].astype(float),
                np.flatnonzero(take) // 12,
                ids,
            )
            frame = dict(
                tiles=[dict(a) for a in state["tiles"]],
                numbers=dict(state["facts"]),
                closed=state["closed"],
                hero=reader.hero,
                cats=tuple(state["observed"].get("skill_categories") or ()),
            )
            prior = self.prior
            self.jobs[token] = POOL.submit(
                lambda f, s: predict(room, f, s, prior.result()), frame, data
            )
        meta = dict(
            seq=seq,
            t=t,
            phase=phase,
            round=r,
            cap=out.get("cap"),
            displayedMean=(out.get("hist") or {}).get("mean"),
            displayedQ=list(map(int, out["q"])),
        )
        self.events[key] = (
            meta,
            POOL.submit(evaluate, self.jobs[token]),
        )

    def finish(self, sample):
        from stock import amount
        result = dict(
            version=VERSION,
            id=self.key,
            venue=self.room,
            errors=self.errors,
            events=[],
            livePolicy="hybrid" if getattr(self, "live", False) else "original",
            netSource="settlementOnly",
        )
        y = (
            amount(sample)
            if self.room
            and recorded_venue(sample) == self.room
            and sample.get("valueEligible")
            else None
        )
        result["truth"] = y
        deadline = time.monotonic() + 3
        jobs = list(self.events.values())
        if self.ranks is not None:
            result.update(
                livePolicy="E_joint_nn", controlPolicy="E", shadowPolicy="rank_v1"
            )
            if self.last_bid:
                meta, post, n = self.last_bid
                jobs.append((meta, POOL.submit(rank_pair, post, n, self.ranks)))
        for meta, job in jobs:
            row = dict(meta)
            try:
                scores = job.result(timeout=max(0, deadline - time.monotonic()))
                row.update(deepcopy(scores))
                rank = row.pop("_rank", None)
                if y and rank is not None:
                    values, cdf = rank
                    lo, hi = (
                        np.searchsorted(values, y),
                        np.searchsorted(values, y, side="right"),
                    )
                    row["hybrid"]["pit"] = float(
                        ((cdf[lo - 1] if lo else 0) + (cdf[hi - 1] if hi else 0)) / 2
                    )
                for tag in (
                    ["original", "hybrid", "calibrated"]
                    if rank is not None
                    else ["original", "hybrid"]
                ):
                    a = row[tag]
                    v = a.pop("samples")
                    if y:
                        a.update(
                            absError=abs(a["mean"] - y),
                            bias=a["mean"] - y,
                            inside80=bool(a["q"][0] <= y <= a["q"][-1]),
                            crps=round(
                                np.mean(abs(v - y))
                                - np.mean(v * (2 * np.arange(len(v)) + 1 - len(v)))
                                / len(v)
                            ),
                        )
                if y:
                    row["errorGain"] = (
                        row["original"]["absError"] - row["hybrid"]["absError"]
                    )
                    if rank is not None:
                        row["calibrationGain"] = (
                            row["hybrid"]["absError"] - row["calibrated"]["absError"]
                        )
                        result["finalPair"] = row
                    if row["displayedMean"]:
                        row["displayedError"] = abs(row["displayedMean"] - y)
            except Exception as exc:
                result["errors"] += 1
                row = dict(
                    seq=meta["seq"],
                    phase=meta["phase"],
                    error=type(exc).__name__,
                    detail=str(exc)[:100],
                )
            result["events"].append(row)
        valid = [a for a in result["events"] if "errorGain" in a]
        if valid:
            result["primary"] = next(
                (a for a in valid if a["phase"] == "bid"), valid[-1]
            )
        result["status"] = (
            "scored" if valid else ("no_verified_value" if not y else "no_prediction")
        )
        return json.loads(
            json.dumps(result, allow_nan=False, default=lambda a: a.item())
        )
