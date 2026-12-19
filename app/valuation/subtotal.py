"""Compatibility adapters for small catalogue likelihood experiments."""

import numpy as np
from game_rules import CATS
from .constraints import Slots, Scope, draw


def mean_given_shapes(layout, ids, at, tiles, cat, mean, total, rng, rep=12):
    scope = Scope(3, CATS.index(cat) + 1, total, mean)
    return draw(
        scope, Slots(layout, tiles), ids, at, np.zeros_like(ids, bool), np.ones(len(ids)), rng, rep
    )


def total_given_shapes(layout, ids, at, tiles, cat, total, rng, rep=12):
    return mean_given_shapes(layout, ids, at, tiles, cat, None, total, rng, rep)
