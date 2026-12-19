"""Dependent A prices for newcomer CB boards. Never alter a constrained item."""

from functools import lru_cache
import numpy as np
from game_rules import ITEMS, NEWCOMER_RULES
from .venue import venue_data

# In a premium box draw more often from the upper catalogue quintile.
# The other boxes compensate exactly. All atoms retain support.
SHARE = 0.2
STRENGTH = 0.65


@lru_cache(1)
def tables():
    freq = venue_data(NEWCOMER_RULES.name)[1]
    groups = {}
    for i, (grade, cat, w, h, price) in enumerate(ITEMS):
        if grade == "A" and freq[i] > 0:
            groups.setdefault((cat, w, h), []).append(i)
    # Padding slot is the catalogue sentinel.
    eligible = np.zeros(len(ITEMS)+1, bool)
    odds = np.ones((len(ITEMS)+1, 2))
    offset = np.zeros(len(ITEMS)+1)
    values, edges = [], []
    for ids in groups.values():
        ids.sort(key=lambda i: ITEMS[i][-1])
        if ITEMS[ids[0]][-1] == ITEMS[ids[-1]][-1]:
            continue
        mass = freq[ids]/freq[ids].sum()
        ends = mass.cumsum()
        ends[-1] = 1.
        starts = np.r_[0., ends[:-1]]
        premium = np.maximum(0., ends-np.maximum(starts, 1-SHARE))
        eligible[ids] = True
        odds[ids, 1] += STRENGTH*(premium/mass/SHARE-1)
        odds[ids, 0] += STRENGTH*((1-premium/mass)/(1-SHARE)-1)
        offset[ids] = len(edges)
        edges.extend(ends + len(edges))
        values.extend(ids)
    return eligible, odds, offset, np.array(values), np.array(edges)


def draw(ids, weight, plan, seed):
    # Category constraints can reveal something about the shared price
    # preference. Keep their identities fixed and condition the latent state
    # on those atoms. Never resample across grade, category or orientation.
    eligible, odds, offset, values, edges = tables()
    fixed = np.zeros(len(ITEMS)+1, bool)
    for i, item in enumerate(ITEMS):
        fixed[i] = any(s.includes(item) for s in plan.scopes)
    high = np.full(len(ids), SHARE)
    low = np.full(len(ids), 1-SHARE)
    if fixed.any():
        row, col = np.nonzero(fixed[ids])
        k = ids[row, col]
        np.multiply.at(high, row, odds[k, 1])
        np.multiply.at(low, row, odds[k, 0])
    rng = np.random.default_rng([seed, 719])
    state = rng.random(len(ids)) < high/(high+low)
    out = ids.copy()
    # A single grouped inverse CDF to avoid scanning the full matrix per shape.
    row, col = np.nonzero((eligible & ~fixed)[ids])
    choose = rng.random(len(row)) < STRENGTH
    row, col = row[choose], col[choose]
    u = rng.random(len(row))
    u = np.where(state[row], 1-SHARE+SHARE*u, (1-SHARE)*u)
    original = ids[row, col]
    # Use the next interval at a group boundary, including an exact zero.
    key = np.maximum(offset[original] + u, np.nextafter(offset[original], np.inf))
    out[row, col] = values[np.searchsorted(edges, key)]
    return out, weight*(high+low)
