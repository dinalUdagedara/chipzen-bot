"""Monte Carlo equity against weighted ranges.

A range is a float array over the 1,326 combos in `cards.COMBOS`.
"""

from __future__ import annotations

import numpy as np

from .cards import COMBO_CARDS, COMBOS, N_COMBOS, dead_mask
from .evaluator import evaluate


def _deal_runouts(rng, n, need, dead_rows):
    """Draw `need` cards per row from the deck, skipping cards marked in `dead_rows` (n, 52)."""
    keys = rng.random((n, 52))
    keys[dead_rows] = 2.0
    if need == 0:
        return np.zeros((n, 0), dtype=np.int64)
    return np.argpartition(keys, need, axis=1)[:, :need]


def equity_vs_ranges(hero, board, ranges, trials, rng):
    """Hero's equity (win + tie share) against one or more opponent ranges.

    hero: two card ints. board: 0-5 card ints. ranges: list of (1326,) weights.
    Returns (equity, trials_used).
    """
    hero = list(hero)
    board = list(board)
    known = hero + board
    blocked = dead_mask(known)
    opp_hands = []
    for w in ranges:
        w = np.where(blocked, 0.0, np.asarray(w, dtype=np.float64))
        total = w.sum()
        if total <= 0:
            w = np.where(blocked, 0.0, 1.0)
            total = w.sum()
        idx = rng.choice(N_COMBOS, size=trials, p=w / total)
        opp_hands.append(COMBOS[idx].astype(np.int64))

    dead = np.zeros((trials, 52), dtype=bool)
    dead[:, known] = True
    rows = np.arange(trials)
    valid = np.ones(trials, dtype=bool)
    for h in opp_hands:
        # multiway: drop trials where two opponents were dealt the same card
        clash = dead[rows, h[:, 0]] | dead[rows, h[:, 1]]
        valid &= ~clash
        dead[rows, h[:, 0]] = True
        dead[rows, h[:, 1]] = True

    need = 5 - len(board)
    runout = _deal_runouts(rng, trials, need, dead)
    board_rows = np.broadcast_to(np.array(board, dtype=np.int64), (trials, len(board)))
    common = np.concatenate([board_rows, runout], axis=1)
    hero_v = evaluate(np.concatenate([np.broadcast_to(np.array(hero), (trials, 2)), common], axis=1))
    opp_v = np.stack([evaluate(np.concatenate([h, common], axis=1)) for h in opp_hands])
    best_opp = opp_v.max(axis=0)
    n_tied = (opp_v == hero_v).sum(axis=0)
    share = np.where(hero_v > best_opp, 1.0, np.where(hero_v == best_opp, 1.0 / (1 + n_tied), 0.0))
    share = share[valid]
    if share.size == 0:
        return 0.5, 0
    return float(share.mean()), int(share.size)


def combo_strengths(board, samples, rng):
    """Strength of every combo on `board`: equity against one random hand.

    River boards are exact (share of other combos beaten). Earlier streets use
    `samples` Monte Carlo runouts per combo. Combos that clash with the board
    get strength 0. Returns a (1326,) float array.
    """
    board = list(board)
    blocked = dead_mask(board)
    live = np.flatnonzero(~blocked)
    out = np.zeros(N_COMBOS)
    if len(board) == 5:
        b = np.broadcast_to(np.array(board, dtype=np.int64), (len(live), 5))
        vals = evaluate(np.concatenate([COMBOS[live].astype(np.int64), b], axis=1))
        order = np.sort(vals)
        below = np.searchsorted(order, vals, side="left")
        above = np.searchsorted(order, vals, side="right")
        # equity vs uniform other combos (ignores card removal; good enough to rank)
        out[live] = (below + 0.5 * (above - below - 1)) / max(len(live) - 1, 1)
        return out

    n = len(live) * samples
    hero = np.repeat(COMBOS[live].astype(np.int64), samples, axis=0)
    dead = np.zeros((n, 52), dtype=bool)
    dead[:, board] = True
    rows = np.arange(n)
    dead[rows, hero[:, 0]] = True
    dead[rows, hero[:, 1]] = True
    need = 5 - len(board)
    drawn = _deal_runouts(rng, n, need + 2, dead)
    opp = drawn[:, :2]
    runout = drawn[:, 2:]
    common = np.concatenate([np.broadcast_to(np.array(board, dtype=np.int64), (n, len(board))), runout], axis=1)
    hv = evaluate(np.concatenate([hero, common], axis=1))
    ov = evaluate(np.concatenate([opp, common], axis=1))
    share = np.where(hv > ov, 1.0, np.where(hv == ov, 0.5, 0.0))
    out[live] = share.reshape(len(live), samples).mean(axis=1)
    return out


def made_hand_values(board):
    """Current made-hand value of each combo on a 3+ card board (0 for blocked)."""
    board = list(board)
    blocked = dead_mask(board)
    live = np.flatnonzero(~blocked)
    out = np.zeros(N_COMBOS, dtype=np.int64)
    b = np.broadcast_to(np.array(board, dtype=np.int64), (len(live), len(board)))
    out[live] = evaluate(np.concatenate([COMBOS[live].astype(np.int64), b], axis=1))
    return out


__all__ = ["equity_vs_ranges", "combo_strengths", "made_hand_values", "COMBO_CARDS"]
