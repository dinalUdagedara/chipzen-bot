"""Safety and speed checks for the live bot."""

import random
import time

from chipzen import Card, GameState

from bot import ZenBot, legalise
from sim import baselines as B
from sim.engine import play_hand


def _state(**kw):
    base = dict(hand_number=1, phase="preflop", hole_cards=[Card.from_str("Ah"), Card.from_str("Kd")],
                board=[], pot=150, your_stack=9950, opponent_stacks=[9900], your_seat=0, dealer_seat=0,
                to_call=50, min_raise=200, max_raise=10000, valid_actions=["fold", "call", "raise"],
                action_history=[{"seat": 0, "action": "post_small_blind", "amount": 50, "phase": "preflop"},
                                {"seat": 1, "action": "post_big_blind", "amount": 100, "phase": "preflop"}])
    base.update(kw)
    return GameState(**base)


def test_legalise_clamps_and_never_folds_for_free():
    s = _state(valid_actions=["check", "raise"], to_call=0, min_raise=200, max_raise=1000)
    assert legalise(s, "fold").action == "check"
    assert legalise(s, "raise", 50).amount == 200
    assert legalise(s, "raise", 900).amount == 1000  # near all-in becomes all-in
    short = _state(valid_actions=["fold", "call", "raise"], min_raise=400, max_raise=300)
    assert legalise(short, "raise", 400).amount == 300
    no_raise = _state(valid_actions=["fold", "call"])
    assert legalise(no_raise, "raise", 500).action == "call"


def test_garbage_state_falls_back_safely():
    bot = ZenBot(seed=1)
    s = _state(action_history=[{"nonsense": True}], hole_cards=[], valid_actions=["fold", "check"])
    assert bot.decide(s).action == "check"


def test_live_budget_decisions_are_fast_and_legal():
    bot = ZenBot(seed=3)
    opp = B.OverbetBluffer(seed=4)
    rng = random.Random(5)
    slowest = 0.0
    original = bot.decide

    def timed(state):
        nonlocal slowest
        t = time.monotonic()
        a = original(state)
        slowest = max(slowest, time.monotonic() - t)
        return a

    bot.decide = timed
    for i in range(60):
        deck = rng.sample(range(52), 9)
        play_hand([bot, opp] if i % 2 else [opp, bot], [10000, 10000], i % 2, deck, i + 1, 50, 100, strict=True)
    assert bot.errors == 0
    assert slowest < 2.0, slowest
    print("slowest decision", slowest)
