"""Card indexing and the 1,326 two-card combos.

A card is an int 0..51: rank * 4 + suit, with rank 0 = deuce .. 12 = ace.
"""

from __future__ import annotations

import numpy as np

RANKS = "23456789TJQKA"
SUITS = "hdcs"


def card_index(rank: str, suit: str) -> int:
    return RANKS.index(rank.upper()) * 4 + SUITS.index(suit.lower())


def parse(card) -> int:
    """Accept an SDK Card, a 'Ah' string or an int."""
    if isinstance(card, (int, np.integer)):
        return int(card)
    if isinstance(card, str):
        return card_index(card[0], card[1])
    return card_index(card.rank, card.suit)


def to_str(idx: int) -> str:
    return RANKS[idx >> 2] + SUITS[idx & 3]


def _build_combos():
    combos = []
    for a in range(52):
        for b in range(a + 1, 52):
            combos.append((b, a))  # higher card first
    return np.array(combos, dtype=np.int16)


COMBOS = _build_combos()  # (1326, 2)
N_COMBOS = len(COMBOS)

# COMBO_CARDS[i, c] is True when combo i holds card c.
COMBO_CARDS = np.zeros((N_COMBOS, 52), dtype=bool)
COMBO_CARDS[np.arange(N_COMBOS), COMBOS[:, 0]] = True
COMBO_CARDS[np.arange(N_COMBOS), COMBOS[:, 1]] = True


def class_of(c1: int, c2: int) -> int:
    """Index 0..168 of a starting-hand class.

    Pairs are r*13+r; suited hands use (hi*13+lo); offsuit hands use (lo*13+hi).
    """
    r1, r2 = c1 >> 2, c2 >> 2
    hi, lo = max(r1, r2), min(r1, r2)
    if r1 == r2:
        return hi * 13 + hi
    if (c1 & 3) == (c2 & 3):
        return hi * 13 + lo
    return lo * 13 + hi


def class_name(cls: int) -> str:
    a, b = divmod(cls, 13)
    if a == b:
        return RANKS[a] * 2
    if a > b:
        return RANKS[a] + RANKS[b] + "s"
    return RANKS[b] + RANKS[a] + "o"


COMBO_CLASS = np.array([class_of(int(a), int(b)) for a, b in COMBOS], dtype=np.int16)


def combo_index(c1: int, c2: int) -> int:
    hi, lo = max(c1, c2), min(c1, c2)
    # combos are enumerated as (b, a) with a < b, a-major order
    # index = sum_{x<lo} (51 - x) + (hi - lo - 1)
    return lo * 51 - lo * (lo - 1) // 2 + (hi - lo - 1)


def dead_mask(cards) -> np.ndarray:
    """Boolean mask over combos: True if the combo shares a card with `cards`."""
    if not len(cards):
        return np.zeros(N_COMBOS, dtype=bool)
    return COMBO_CARDS[:, list(cards)].any(axis=1)
