"""Per-opponent tendency tracking with Bayesian priors.

Frequencies start at a sensible prior and move toward what the opponent
actually does as hands accumulate (PSEUDO hands of prior weight).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from . import cards as C
from .equity import combo_strengths
from .replay import replay

PSEUDO = 8.0

PRIORS = {
    "open": {"raise": 0.65, "call": 0.10, "fold": 0.25},
    "vs_limp": {"raise": 0.30, "check": 0.70, "call": 0.0, "fold": 0.0},
    "vs_open": {"raise": 0.12, "call": 0.50, "fold": 0.38},
    "vs_3bet": {"raise": 0.12, "call": 0.40, "fold": 0.48},
    "vs_4bet": {"raise": 0.25, "call": 0.30, "fold": 0.45},
    "bet_opp": {"raise": 0.40, "check": 0.60},
    "vs_bet": {"raise": 0.10, "call": 0.48, "fold": 0.42},
    "vs_raise": {"raise": 0.08, "call": 0.45, "fold": 0.47},
}

# Share of aggressive postflop actions that turned out to be weak at showdown.
BLUFF_PRIOR, BLUFF_PSEUDO = 0.30, 4.0


class OpponentModel:
    def __init__(self):
        self.counts = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        self.agg_shown = defaultdict(lambda: [0.0, 0.0])  # seat -> [weak, total]
        self.hands = defaultdict(int)

    # ------------------------------------------------------------------ reads
    def freq(self, seat: int, kind: str, act: str) -> float:
        prior = PRIORS.get(kind, {}).get(act, 0.0)
        c = self.counts[seat][kind]
        n = sum(c.values())
        return (c.get(act, 0.0) + PSEUDO * prior) / (n + PSEUDO)

    def freqs(self, seat: int, kind: str) -> dict:
        acts = PRIORS.get(kind, {"raise": 0.3, "call": 0.4, "fold": 0.3})
        return {a: self.freq(seat, kind, a) for a in acts}

    def samples(self, seat: int, kind: str) -> float:
        return sum(self.counts[seat][kind].values())

    def bluff_share(self, seat: int) -> float:
        weak, total = self.agg_shown[seat]
        return (weak + BLUFF_PSEUDO * BLUFF_PRIOR) / (total + BLUFF_PSEUDO)

    def fold_to_bet(self, seat: int) -> float:
        return self.freq(seat, "vs_bet", "fold")

    # ---------------------------------------------------------------- updates
    def observe_hand(self, result: dict, my_seat: int) -> None:
        history = result.get("action_history") or []
        hs = replay(history)
        seen = set()
        for ev in hs.events:
            if ev.seat == my_seat:
                continue
            seen.add(ev.seat)
            act = ev.act
            if ev.kind in ("bet_opp",) and act == "call":
                act = "check"
            self.counts[ev.seat][ev.kind][act] += 1.0
        for s in seen:
            self.hands[s] += 1

        showdown = result.get("showdown") or []
        board = _final_board(result)
        if len(board) == 5 and showdown:
            strength = None
            for entry in showdown:
                seat = int(entry.get("seat", -1))
                if seat == my_seat:
                    continue
                hole = entry.get("hole_cards") or []
                if len(hole) != 2:
                    continue
                aggressive = [ev for ev in hs.events
                              if ev.seat == seat and ev.street != "preflop" and ev.act == "raise"]
                if not aggressive:
                    continue
                if strength is None:
                    strength = combo_strengths(board, 0, np.random.default_rng(0))
                ci = C.combo_index(C.parse(hole[0]), C.parse(hole[1]))
                weak = strength[ci] < 0.55
                rec = self.agg_shown[seat]
                rec[0] += float(weak) * len(aggressive)
                rec[1] += len(aggressive)


def _final_board(result: dict):
    board = result.get("board")
    if board:
        try:
            return [C.parse(c) for c in board]
        except Exception:
            return []
    # The round result has no board field: rebuild it from a showdown best_hand
    # is not reliable, so fall back to the caller-provided board if present.
    return [C.parse(c) for c in result.get("_board", [])]
