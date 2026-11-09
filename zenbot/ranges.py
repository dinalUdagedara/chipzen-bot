"""Opponent range narrowing.

Every opponent starts each hand with a uniform weight on all 1,326 combos.
Each action they take multiplies those weights by a soft keep-curve over a
strength score (preflop: hand-class ranking; postflop: equity vs a random
hand on the current board). Cut-offs are weighted quantiles of the CURRENT
range, so "they bet with their top 40%" means 40% of what they still hold.
"""

from __future__ import annotations

import numpy as np

from .cards import COMBO_CLASS, N_COMBOS
from .preflop_data import CLASS_EQUITY


def _preflop_strength():
    """Per-combo preflop score in [0, 1]: share of combos it beats in the ranking."""
    eq = np.array(CLASS_EQUITY)[COMBO_CLASS]
    order = np.argsort(eq, kind="stable")
    ranks = np.empty(N_COMBOS)
    ranks[order] = np.arange(N_COMBOS)
    return ranks / (N_COMBOS - 1)


PREFLOP_STRENGTH = _preflop_strength()  # 1.0 = AA, 0.0 = 32o


def preflop_top_fraction(cls: int) -> float:
    """Share of all combos at least as strong as this class (AA ~ 0.005, 32o = 1.0)."""
    i = np.flatnonzero(COMBO_CLASS == cls)
    return float(1.0 - PREFLOP_STRENGTH[i].min())


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def weighted_quantile(values, weights, q):
    """Value v such that weight(values < v) ~= q * total weight."""
    w = np.asarray(weights, dtype=np.float64)
    if w.sum() <= 0:
        return float(np.quantile(values, q))
    order = np.argsort(values)
    cw = np.cumsum(w[order])
    cw /= cw[-1]
    k = int(np.searchsorted(cw, q, side="left"))
    k = min(max(k, 0), len(order) - 1)
    return float(values[order[k]])


def keep_top(weights, strength, frac, temp=0.04, floor=0.0):
    """Keep roughly the top `frac` of the current range (by strength), softly.

    `floor` keeps some weight on everything else (bluffs, odd plays).
    """
    frac = float(np.clip(frac, 0.02, 1.0))
    if frac >= 0.999:
        return weights
    cut = weighted_quantile(strength, weights, 1.0 - frac)
    keep = _sigmoid((strength - cut) / temp)
    return weights * (floor + (1.0 - floor) * keep)


def polar(weights, strength, value_frac, bluff_frac, temp=0.04):
    """A betting range: the top `value_frac` plus the bottom `bluff_frac` of the range."""
    value_frac = float(np.clip(value_frac, 0.02, 1.0))
    hi_cut = weighted_quantile(strength, weights, 1.0 - value_frac)
    keep = _sigmoid((strength - hi_cut) / temp)
    if bluff_frac > 0:
        lo_cut = weighted_quantile(strength, weights, min(bluff_frac, 1.0 - value_frac))
        keep = np.maximum(keep, _sigmoid((lo_cut - strength) / temp))
    return weights * (0.02 + 0.98 * keep)


def cap(weights, strength, top_frac, keep_share, temp=0.04):
    """Remove part of the top `top_frac` (hands that would usually have raised)."""
    cut = weighted_quantile(strength, weights, 1.0 - top_frac)
    strong = _sigmoid((strength - cut) / temp)
    return weights * (1.0 - (1.0 - keep_share) * strong)


def middle(weights, strength, fold_frac, raise_frac, raise_keep=0.4, temp=0.04):
    """A calling range: drop the weakest `fold_frac`, thin out the top `raise_frac`."""
    w = keep_top(weights, strength, 1.0 - fold_frac, temp)
    if raise_frac > 0:
        w = cap(w, strength, raise_frac, raise_keep, temp)
    return w


def uniform():
    return np.ones(N_COMBOS)
