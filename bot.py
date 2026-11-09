# cython: language_level=3str
"""ZenBot: a Chipzen heads-up NLHE bot.

The strategy lives in the `zenbot` package (see zenbot/strategy.py). This file
is the safety layer around it: every decision is time-boxed and wrapped, and
whatever comes back is forced into a legal action before it is sent. If any
part of the strategy fails, the bot checks when it can and folds otherwise.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
import traceback

from chipzen import Action, Bot, GameState
from chipzen.client import run_bot

from zenbot import cards as C
from zenbot.opponent import OpponentModel
from zenbot.strategy import Budget, Strategy

DECISION_DEADLINE_S = 3.0  # the platform allows 5s end to end
VERBOSE = os.environ.get("ZENBOT_VERBOSE", "") == "1"


def legalise(state: GameState, action: str, amount: int = 0) -> Action:
    """Turn a wanted action into one the server will accept."""
    valid = set(state.valid_actions or ())
    if action == "raise":
        lo, hi = int(state.min_raise or 0), int(state.max_raise or 0)
        if "raise" in valid and hi > 0:
            amount = int(amount)
            if lo > hi:  # short stack: the only legal raise is all-in
                amount = hi
            amount = max(lo, min(amount, hi))
            if amount >= 0.85 * hi:  # don't leave a sliver behind
                amount = hi
            return Action.raise_to(amount)
        if "all_in" in valid:
            return Action.all_in()
        action = "call"
    if action == "call":
        if "call" in valid:
            return Action.call()
        if "check" in valid:
            return Action.check()
        return Action.fold() if "fold" in valid else _fallback(state)
    if action == "check":
        if "check" in valid:
            return Action.check()
        return Action.fold() if "fold" in valid else _fallback(state)
    # fold: never fold when checking is free
    if "check" in valid:
        return Action.check()
    if "fold" in valid:
        return Action.fold()
    return _fallback(state)


def _fallback(state: GameState) -> Action:
    valid = state.valid_actions or ()
    for name, make in (("check", Action.check), ("fold", Action.fold), ("call", Action.call)):
        if name in valid:
            return make()
    return Action.fold()


class ZenBot(Bot):
    def __init__(self, budget=None, seed=None) -> None:
        self.model = OpponentModel()
        self.strategy = Strategy(self.model, budget or Budget(), seed=seed)
        self.my_seat = None
        self.board = []
        self.errors = 0

    # ------------------------------------------------------------- decisions
    def decide(self, state: GameState) -> Action:
        started = time.monotonic()
        try:
            self.my_seat = state.your_seat
            self.board = [str(c) for c in state.board]
            d = self.strategy.decide(state, deadline=started + DECISION_DEADLINE_S)
            act = legalise(state, d.action, d.amount)
            if VERBOSE:
                hole = "".join(str(c) for c in state.hole_cards)
                board = "".join(self.board)
                ms = (time.monotonic() - started) * 1000
                print(f"[zen] h{state.hand_number} {state.phase} {hole} |{board}| "
                      f"pot={state.pot} call={state.to_call} -> {act.action} {act.amount or ''} "
                      f"({d.note}) {ms:.0f}ms", file=sys.stderr)
            return act
        except Exception:
            self.errors += 1
            if self.errors <= 5:
                traceback.print_exc(file=sys.stderr)
            return _fallback(state)

    # ------------------------------------------------------------------ hooks
    def on_match_start(self, match_info: dict) -> None:
        try:
            seat = match_info.get("your_seat")
            if seat is None:
                for s in match_info.get("seats", []) or []:
                    if s.get("is_self"):
                        seat = s.get("seat")
            if seat is not None:
                self.my_seat = int(seat)
        except Exception:
            pass

    def on_round_start(self, message: dict) -> None:
        self.board = []
        try:
            super().on_round_start(message)
        except Exception:
            pass

    def on_phase_change(self, message: dict) -> None:
        try:
            state = message.get("state", message) or {}
            board = state.get("board")
            if board:
                self.board = [str(c) for c in board]
        except Exception:
            pass

    def on_hand_result(self, result: dict) -> None:
        try:
            if self.my_seat is None:
                return
            result = dict(result)
            if not result.get("board") and self.board:
                result["_board"] = list(self.board)
            if not result.get("board") and len(self.board) < 5 and result.get("showdown"):
                result["_board"] = _board_from_showdown(result["showdown"], self.board)
            self.model.observe_hand(result, self.my_seat)
        except Exception:
            if self.errors <= 5:
                traceback.print_exc(file=sys.stderr)
            self.errors += 1


def _board_from_showdown(showdown, known):
    """Rebuild the full board after an all-in run-out from the shown best hands."""
    board = list(known)
    for entry in showdown:
        hole = set(entry.get("hole_cards") or [])
        for card in entry.get("best_hand") or []:
            if card not in hole and card not in board:
                board.append(card)
    return board if len(board) == 5 else list(known)


def main() -> None:
    url = os.environ.get("CHIPZEN_WS_URL") or (sys.argv[1] if len(sys.argv) > 1 else None)
    if not url:
        print("error: CHIPZEN_WS_URL not set and no URL passed on the command line", file=sys.stderr)
        sys.exit(1)
    asyncio.run(
        run_bot(
            url,
            ZenBot(),
            token=os.environ.get("CHIPZEN_TOKEN"),
            ticket=os.environ.get("CHIPZEN_TICKET"),
        )
    )


if __name__ == "__main__":
    main()


# Keep the card helpers importable from the entry module for quick debugging.
__all__ = ["ZenBot", "legalise", "main", "C"]
