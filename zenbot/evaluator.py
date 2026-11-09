"""Vectorised poker hand evaluator (numpy only).

`evaluate(cards)` takes an (N, k) int array of card indices, 5 <= k <= 7,
and returns an (N,) int64 array where a higher value is a better hand.
Value layout: category << 20 | five 4-bit tie-break ranks.

Categories: 0 high card, 1 pair, 2 two pair, 3 trips, 4 straight,
5 flush, 6 full house, 7 quads, 8 straight flush.
"""

from __future__ import annotations

import numpy as np

_BITS = (1 << np.arange(13)).astype(np.int64)
_RANK_IDX = np.arange(13, dtype=np.int64)
_SUIT_IDX = np.arange(4, dtype=np.int64)


def _build_tables():
    straight = np.full(8192, -1, dtype=np.int64)
    top5 = np.zeros(8192, dtype=np.int64)
    windows = [(hi, sum(1 << r for r in range(hi - 4, hi + 1))) for hi in range(12, 3, -1)]
    wheel = (1 << 12) | 0b1111
    for m in range(8192):
        for hi, w in windows:
            if m & w == w:
                straight[m] = hi
                break
        else:
            if m & wheel == wheel:
                straight[m] = 3
        packed, n = 0, 0
        for r in range(12, -1, -1):
            if m >> r & 1:
                packed |= r << (16 - 4 * n)
                n += 1
                if n == 5:
                    break
        top5[m] = packed
    return straight, top5


STRAIGHT_HIGH, TOP5 = _build_tables()

HIGH, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS, STRAIGHT_FLUSH = range(9)
CATEGORY_NAMES = [
    "High card", "Pair", "Two pair", "Trips", "Straight",
    "Flush", "Full house", "Quads", "Straight flush",
]


def evaluate(cards) -> np.ndarray:
    cards = np.asarray(cards, dtype=np.int64)
    if cards.ndim == 1:
        cards = cards[None, :]
    ranks = cards >> 2
    suits = cards & 3

    counts = (ranks[:, :, None] == _RANK_IDX).sum(axis=1)  # (N, 13)
    rank_mask = (counts > 0).astype(np.int64) @ _BITS

    suit_counts = (suits[:, :, None] == _SUIT_IDX).sum(axis=1)  # (N, 4)
    flush_suit = suit_counts.argmax(axis=1)
    has_flush = suit_counts.max(axis=1) >= 5
    in_suit = suits == flush_suit[:, None]
    flush_mask = np.where(in_suit, np.left_shift(1, ranks), 0).sum(axis=1)
    flush_mask = np.where(has_flush, flush_mask, 0)

    sf_high = np.where(has_flush, STRAIGHT_HIGH[flush_mask], -1)
    st_high = STRAIGHT_HIGH[rank_mask]

    keys = np.where(counts > 0, counts * 16 + _RANK_IDX, 0)
    keys = -np.sort(-keys, axis=1)[:, :5]
    c = keys >> 4
    r = keys & 15
    c1, c2, c3 = c[:, 0], c[:, 1], c[:, 2]
    r1, r2, r3, r4 = r[:, 0], r[:, 1], r[:, 2], r[:, 3]

    v_sf = (STRAIGHT_FLUSH << 20) | (sf_high << 16)
    v_quads = (QUADS << 20) | (r1 << 16) | (np.maximum(r2, r3) << 12)
    pair_in_fh = np.where(c3 >= 2, np.maximum(r2, r3), r2)
    v_full = (FULL_HOUSE << 20) | (r1 << 16) | (pair_in_fh << 12)
    v_flush = (FLUSH << 20) | TOP5[flush_mask]
    v_straight = (STRAIGHT << 20) | (st_high << 16)
    v_trips = (TRIPS << 20) | (r1 << 16) | (r2 << 12) | (r3 << 8)
    v_two = (TWO_PAIR << 20) | (r1 << 16) | (r2 << 12) | (np.maximum(r3, r4) << 8)
    v_pair = (PAIR << 20) | (r1 << 16) | (r2 << 12) | (r3 << 8) | (r4 << 4)
    v_high = TOP5[rank_mask]

    conds = [
        sf_high >= 0,
        c1 == 4,
        (c1 == 3) & (c2 >= 2),
        has_flush,
        st_high >= 0,
        c1 == 3,
        (c1 == 2) & (c2 == 2),
        c1 == 2,
    ]
    choices = [v_sf, v_quads, v_full, v_flush, v_straight, v_trips, v_two, v_pair]
    return np.select(conds, choices, default=v_high)


def category(value: int) -> int:
    return int(value) >> 20
