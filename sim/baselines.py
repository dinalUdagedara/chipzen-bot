"""Opponents for local testing."""

from __future__ import annotations

import random

import numpy as np
from chipzen import Action, Bot

from zenbot import cards as C
from zenbot.equity import equity_vs_ranges
from zenbot.evaluator import evaluate

FULL = np.ones(C.N_COMBOS)


def _raise_or(state, amount, fallback="call"):
    if "raise" in state.valid_actions:
        lo, hi = state.min_raise, state.max_raise
        return Action.raise_to(int(max(min(lo, hi), min(amount, hi))))
    if fallback == "call" and "call" in state.valid_actions:
        return Action.call()
    return Action.check() if "check" in state.valid_actions else Action.call()


def _passive(state, call=True):
    if "check" in state.valid_actions:
        return Action.check()
    return Action.call() if call else Action.fold()


class CallingStation(Bot):
    def decide(self, state):
        return _passive(state, call=True)


class Maniac(Bot):
    def __init__(self, seed=None):
        self.r = random.Random(seed)

    def decide(self, state):
        if self.r.random() < 0.6:
            return _raise_or(state, state.to_call + state.pot + (state.max_raise - state.your_stack))
        return _passive(state, call=True)


class RandomBot(Bot):
    def __init__(self, seed=None):
        self.r = random.Random(seed)

    def decide(self, state):
        a = self.r.choice(state.valid_actions)
        if a == "raise":
            lo, hi = min(state.min_raise, state.max_raise), state.max_raise
            return Action.raise_to(self.r.randint(lo, hi))
        return {"fold": Action.fold, "check": Action.check, "call": Action.call}[a]()


def chen(c1, c2):
    """Bill Chen's starting-hand score."""
    pts = {12: 10, 11: 8, 10: 7, 9: 6}
    r1, r2 = c1 >> 2, c2 >> 2
    hi, lo = max(r1, r2), min(r1, r2)
    score = pts.get(hi, (hi + 2) / 2)
    if r1 == r2:
        return max(score * 2, 5)
    if (c1 & 3) == (c2 & 3):
        score += 2
    gap = hi - lo - 1
    score -= [0, 1, 2, 4][gap] if gap < 4 else 5
    if gap <= 1 and hi < 10:
        score += 1
    return score


class Nit(Bot):
    """Plays the top ~15%, bets only with a made pair or better."""

    def decide(self, state):
        h = [C.parse(c) for c in state.hole_cards]
        if state.phase == "preflop":
            if chen(*h) >= 9:
                return _raise_or(state, 3 * max(state.to_call, 1) + state.pot)
            return _passive(state, call=False)
        b = [C.parse(c) for c in state.board]
        v = int(evaluate([h + b])[0]) >> 20
        board_v = int(evaluate([b + b[:2]])[0]) >> 20 if len(b) < 5 else int(evaluate([b])[0]) >> 20
        if v >= 2 or (v == 1 and board_v == 0):
            if state.to_call == 0:
                return _raise_or(state, state.pot * 2 // 3, fallback="check")
            return Action.call()
        return _passive(state, call=False)


class OldPotOdds(Bot):
    """A stand-in for the old PotOddsDinal: Chen chart preflop, equity vs RANDOM hands postflop."""

    def __init__(self, seed=None, trials=1500):
        self.rng = np.random.default_rng(seed)
        self.trials = trials

    def decide(self, state):
        h = [C.parse(c) for c in state.hole_cards]
        if state.phase == "preflop":
            s = chen(*h)
            if s >= 10:
                return _raise_or(state, 3 * (state.to_call + state.pot))
            if s >= 6:
                return _passive(state, call=True)
            return _passive(state, call=state.to_call == 0)
        b = [C.parse(c) for c in state.board]
        eq, _ = equity_vs_ranges(h, b, [FULL], self.trials, self.rng)
        if state.to_call == 0:
            if eq > 0.6:
                return _raise_or(state, state.pot // 2, fallback="check")
            return Action.check()
        need = state.to_call / (state.pot + state.to_call)
        if eq > 0.8:
            return _raise_or(state, 3 * state.to_call + state.pot)
        return Action.call() if eq >= need else Action.fold()


class TAG(Bot):
    """A competent tight-aggressive equity bot (stronger than the old one)."""

    def __init__(self, seed=None, trials=1500):
        self.rng = np.random.default_rng(seed)
        self.trials = trials
        self.r = random.Random(seed)

    def decide(self, state):
        h = [C.parse(c) for c in state.hole_cards]
        if state.phase == "preflop":
            s = chen(*h)
            if state.to_call <= state.pot // 3 and s >= 6:
                return _raise_or(state, int(2.5 * state.pot))
            if s >= 11:
                return _raise_or(state, 3 * (state.to_call + state.pot))
            if s >= 7:
                return _passive(state, call=True)
            return _passive(state, call=False)
        b = [C.parse(c) for c in state.board]
        eq, _ = equity_vs_ranges(h, b, [FULL], self.trials, self.rng)
        if state.to_call == 0:
            if eq > 0.65 or self.r.random() < 0.3:
                return _raise_or(state, state.pot * 2 // 3, fallback="check")
            return Action.check()
        need = state.to_call / (state.pot + state.to_call)
        if eq > 0.85:
            return _raise_or(state, 3 * state.to_call + state.pot)
        return Action.call() if eq >= need + 0.1 else Action.fold()


class ShoveBot(Bot):
    """All-in every hand: tests the call-vs-shove logic."""

    def decide(self, state):
        if "raise" in state.valid_actions:
            return Action.raise_to(state.max_raise)
        return _passive(state, call=True)


class MinRaiser(Bot):
    """Min-raises at every chance: tests whether small raises push the bot off hands."""

    def decide(self, state):
        if "raise" in state.valid_actions:
            return Action.raise_to(min(state.min_raise, state.max_raise))
        return _passive(state, call=True)


class OverbetBluffer(Bot):
    """Strong-equity value bets AND frequent 1.5x-pot bluffs with air: a polar exploiter."""

    def __init__(self, seed=None, trials=1200):
        self.rng = np.random.default_rng(seed)
        self.trials = trials
        self.r = random.Random(seed)

    def decide(self, state):
        h = [C.parse(c) for c in state.hole_cards]
        if state.phase == "preflop":
            if "raise" in state.valid_actions and self.r.random() < 0.8:
                return Action.raise_to(int(min(max(state.min_raise, 3 * state.pot), state.max_raise)))
            return _passive(state, call=True)
        b = [C.parse(c) for c in state.board]
        eq, _ = equity_vs_ranges(h, b, [FULL], self.trials, self.rng)
        big = state.to_call + int(1.5 * (state.pot + state.to_call)) + (state.max_raise - state.your_stack)
        if eq > 0.7 or (eq < 0.35 and self.r.random() < 0.55):
            return _raise_or(state, big)
        if state.to_call == 0:
            return Action.check()
        need = state.to_call / (state.pot + state.to_call)
        return Action.call() if eq >= need else Action.fold()
