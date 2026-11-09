"""Walk a hand's action_history and describe every voluntary action.

Each action is tagged with the situation it was taken in (`kind`), so the
opponent model can count frequencies and the range model can narrow.

Wire rules (POKER-GAME-STATE-PROTOCOL.md): `raise` amounts are the street
total ("raise to"), `call` amounts are chips added, blinds/antes are
synthetic `post_*` entries.
"""

from __future__ import annotations

from dataclasses import dataclass, field

STREETS = ("preflop", "flop", "turn", "river")


@dataclass
class Event:
    seat: int
    street: str
    kind: str  # open, vs_limp, vs_open, vs_3bet, vs_4bet, bet_opp, vs_bet, vs_raise
    act: str  # fold, check, call, raise
    to_call: int  # chips owed before acting
    pot_before: int  # pot before acting (all streets)
    raise_to: int = 0  # street total after a raise
    added: int = 0  # chips put in by this action
    size_frac: float = 0.0  # call: to_call/pot ; raise: raise increment/(pot+to_call)
    all_in: bool = False


@dataclass
class HandState:
    events: list = field(default_factory=list)
    contrib: dict = field(default_factory=dict)  # seat -> chips this hand
    street_contrib: dict = field(default_factory=dict)
    folded: set = field(default_factory=set)
    pot: int = 0
    cur_bet: int = 0
    street: str = "preflop"
    raises: int = 0  # voluntary raises this street
    limpers: int = 0
    last_raise_inc: int = 0
    bb: int = 0
    preflop_aggressor: int | None = None
    street_aggressor: int | None = None
    acted_this_street: set = field(default_factory=set)


def _kind(hs: HandState, to_call: int) -> str:
    if hs.street == "preflop":
        if hs.raises == 0:
            return "vs_limp" if hs.limpers else "open"
        return ("vs_open", "vs_3bet")[min(hs.raises - 1, 1)] if hs.raises < 3 else "vs_4bet"
    if hs.raises == 0:
        return "bet_opp"
    return "vs_bet" if hs.raises == 1 else "vs_raise"


def replay(history, start_stacks=None) -> HandState:
    """Replay `history`. `start_stacks` (seat -> stack at hand start) marks all-ins."""
    hs = HandState()
    for e in history or ():
        seat = int(e.get("seat", -1))
        action = str(e.get("action", ""))
        amount = int(e.get("amount", 0) or 0)
        phase = str(e.get("phase", hs.street) or hs.street)
        if phase != hs.street and phase in STREETS:
            hs.street = phase
            hs.street_contrib = {}
            hs.cur_bet = 0
            hs.raises = 0
            hs.street_aggressor = None
            hs.acted_this_street = set()
            hs.last_raise_inc = hs.bb
        hs.contrib.setdefault(seat, 0)
        sc = hs.street_contrib.get(seat, 0)

        if action.startswith("post_"):
            hs.contrib[seat] += amount
            hs.street_contrib[seat] = sc + amount
            hs.pot += amount
            if action == "post_big_blind":
                hs.bb = max(hs.bb, amount)
                hs.last_raise_inc = hs.bb
            if action in ("post_small_blind", "post_big_blind"):
                hs.cur_bet = max(hs.cur_bet, hs.street_contrib[seat])
            continue

        to_call = max(hs.cur_bet - sc, 0)
        ev = Event(seat=seat, street=hs.street, kind=_kind(hs, to_call), act="check",
                   to_call=to_call, pot_before=hs.pot)
        if action == "fold":
            ev.act = "fold"
            hs.folded.add(seat)
        elif action == "check":
            ev.act = "check"
        elif action == "call":
            ev.act = "call"
            added = amount if amount > 0 else to_call
            ev.added = added
            ev.size_frac = to_call / max(hs.pot, 1)
            if hs.street == "preflop" and hs.raises == 0 and to_call > 0:
                hs.limpers += 1
        elif action in ("raise", "bet", "all_in"):
            if action == "all_in" and amount <= hs.cur_bet - sc:
                raise_to = sc + amount  # an all-in reported as chips added
            else:
                raise_to = amount
            added = max(raise_to - sc, 0)
            if raise_to <= hs.cur_bet:  # all-in call for less
                ev.act = "call"
                ev.added = added
                ev.size_frac = to_call / max(hs.pot, 1)
            else:
                ev.act = "raise"
                ev.raise_to = raise_to
                ev.added = added
                inc = raise_to - hs.cur_bet
                ev.size_frac = inc / max(hs.pot + to_call, 1)
                if inc >= hs.last_raise_inc:
                    hs.last_raise_inc = inc
                hs.cur_bet = raise_to
                hs.raises += 1
                hs.street_aggressor = seat
                if hs.street == "preflop":
                    hs.preflop_aggressor = seat
        else:
            continue  # unknown action names are ignored, not fatal

        if ev.added:
            hs.contrib[seat] += ev.added
            hs.street_contrib[seat] = sc + ev.added
            hs.pot += ev.added
        if start_stacks is not None and seat in start_stacks:
            ev.all_in = hs.contrib[seat] >= start_stacks[seat] > 0
        hs.acted_this_street.add(seat)
        hs.events.append(ev)
    return hs


def current_kind(hs: HandState, to_call: int) -> str:
    """The situation the player to act is in now."""
    return _kind(hs, to_call)
