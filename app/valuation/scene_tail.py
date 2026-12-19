"""Frozen wealthy-only level and spread calibration. Public price inputs are coins."""

import numpy as np
from game_rules import WEALTHY

# Rebuild offline with tools/export_scene_tail.py. Tuple fields are training count,
# intercept, spread, feature centers, inverse standard deviations and ridge weights.
# fmt: off
# BEGIN frozen fits
_FITS = {'open': (78,
          -0.07544968162451485,
          0.1,
          (6.476889406415236,
           0.27687730672296157,
           8.935897435897436,
           23.384615384615383,
           2.0,
           0.4230769230769231,
           0.8333333333333334),
          (4.12706805241162,
           18.74305310830208,
           0.23598147812020803,
           0.07049756088915984,
           0.5374838498865699,
           1.5852479782091997,
           1.4172451061785767),
          (-0.0668853901114182,
           -0.0002382708475716288,
           0.11423127878059108,
           0.07984996224460097,
           0.05568428306710645,
           -0.15402843300609237,
           -0.18062895246054345)),
 'r2': (76,
        -0.13351014190841629,
        0.06662907241963797,
        (6.505279964013754,
         0.2320057935844947,
         14.763157894736842,
         41.81578947368421,
         3.710526315789474,
         0.6710526315789473,
         1.013157894736842),
        (3.729956670864944,
         17.71503989088583,
         0.21009872157863077,
         0.06524848005204482,
         0.4462565915756933,
         1.3999854572903117,
         1.1976303065344795),
        (-0.04014900596948105,
         -0.1136471243132098,
         0.13160509643672105,
         0.04938244649926205,
         0.10347723056328495,
         -0.06384043402302536,
         -0.1556055660004392))}
# END frozen fits
# fmt: on

_LIMIT = float(np.log(2.0))


def _observed(evidence):
    seen = {}
    for raw in evidence.tiles:
        tile = dict(raw)
        if not tile.get("region"):
            seen[tile["x"], tile["y"]] = tile
    tiles = seen.values()
    return (
        len(seen),
        sum(t["w"] * t["h"] for t in tiles if t.get("w") and t.get("h") and not t.get("dashed")),
        sum(t.get("q") == "S" for t in tiles),
        sum(t.get("q") == "Z" for t in tiles),
        len(evidence.facts),
    )


def _weights(values, weights, context, fit):
    """Normalize once, then preserve each legal candidate and every structural zero."""
    v = np.asarray(values, dtype=float) / 1.0e4
    w = np.asarray(weights, dtype=float)
    if (
        v.ndim != 1
        or v.shape != w.shape
        or len(v) < 2
        or not np.isfinite(v).all()
        or not np.isfinite(w).all()
        or w.min() < 0
        or np.any((v <= 0) & (w > 0))
    ):
        return None
    mass = w.sum()
    if mass <= 0 or not np.isfinite(mass):
        return None
    w = w / mass
    mean = float(v @ w)
    sd = float(np.sqrt(w @ ((v - mean) ** 2)))
    if sd <= 1.0e-8:
        return None
    n, offset, b, center, inv, coef = fit
    x = np.asarray((np.log(mean), sd / mean, *context))
    a = float(np.clip(offset + np.clip((x - center) * inv, -2.0, 2.0) @ coef, -0.75, 0.75))
    z = np.clip((v - mean) / sd, -3.0, 3.0)
    new = w * np.exp(np.clip(a * z + b * (z * z - 1.0), -_LIMIT, _LIMIT))
    new /= new.sum()
    if not np.isfinite(new).all() or not np.array_equal(new > 0, w > 0):
        return None
    return (
        w,
        new,
        {
            "n": n,
            "shift": a,
            "tail": b,
            "baseMean": round(mean * 1.0e4),
            "mean": round(float(v @ new) * 1.0e4),
        },
    )


def _marginal(p, w, new):
    """After price coalescing the per-layout ancestors cannot be reconstructed.

    Carry the original support diagnostics down by the relative concentration
    change; a count-filter preview has already been gated before compression.
    """
    from .posterior import quantiles

    result = dict(p, w=new)
    ratio = min(1.0, float(w @ w) / float(new @ new))
    for name, limit in (("ess", 32), ("layouts", 12)):
        if name in p:
            count = round(p[name] * ratio)
            if count < min(p[name], limit):
                return p
            result[name] = count
    result["q"] = quantiles(p["v"], new, (0.1, 0.25, 0.5, 0.9))
    return result


def condition(bank, post, evidence, *, profile=None, marginal=False):
    """Apply once to a supported raw joint posterior OR its pooled price marginal.

    The caller explicitly selects open (first round) or r2 (second-round buy).
    Do not cascade the two paths. Shadow controls remain the original weights.
    """
    try:
        room = getattr(bank, "room", bank)
        if (
            room != WEALTHY.name
            or profile not in _FITS
            or not post
            or "sceneTail" in post
            or post.get("room", room) != room
            or post.get("cellPrice")
            or post.get("closed")
            or post.get("solver") in ("empirical", "unit-price")
            or evidence.closed
            or not (evidence.tiles or evidence.facts)
        ):
            return post
        source = post.get("source")
        if marginal:
            if source is not None:
                return post
        elif (
            getattr(source, "room", room) != room
            or getattr(source, "ids", None) is None
            or len(source.ids) != len(post["w"])
            or len(post["w"]) % 12
            or "ess" not in post
            or "layouts" not in post
        ):
            return post
        for k, bound in (("ess", 10), ("layouts", 5)):
            if k in post and (not np.isfinite(post[k]) or post[k] < bound):
                return post
        context = _observed(evidence)
        if not (context[0] or context[-1]):
            return post
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            proposed = _weights(post["v"], post["w"], context, _FITS[profile])
            if proposed is None:
                return post
            w, new, meta = proposed
            if marginal:
                result = _marginal(post, w, new)
            else:
                # Match the existing ESS floors, grade ancestry, scan and packing updates.
                from .box_law import _replace

                result = _replace(post, new, evidence, post)
        if result is post:
            return post
        result.pop("_gap_detail", None)
        result["sceneTail"] = dict(meta, profile=profile)
        return result
    except (ArithmeticError, ValueError, TypeError, IndexError, KeyError, AttributeError):
        return post
