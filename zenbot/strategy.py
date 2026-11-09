"""Decision logic.

Preflop
  - Short stacks (<= 13bb effective, heads-up) play push/fold from a chart
    shaped like the heads-up Nash shove ranges.
  - Deeper, the button opens wide (~80%), the big blind defends by price, and
    every decision against a raise compares equity against the opponent's
    estimated raising range, adjusted for how well we realise equity.
Postflop
  - Opponent ranges are narrowed through every action of the hand, so equity
    is measured against what they plausibly hold, not against random hands.
    This is what stops the bot paying off big bets with one pair.
  - Facing a bet: raise for value when well ahead, otherwise call when
    equity x realisation beats the price, else fold.
  - Checked to: value-bet when ahead of their range, bluff at a frequency
    tied to how often this opponent folds (no bluffs into calling stations),
    shove when stacks are shallow relative to the pot.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from . import cards as C
from . import ranges as R
from .equity import combo_strengths, equity_vs_ranges
from .opponent import OpponentModel
from .replay import HandState, current_kind, replay


@dataclass
class Budget:
    """Monte Carlo sizes. Live play uses the defaults; the simulator uses less."""
    pre_trials: int = 10000
    post_trials: int = 20000
    flop_samples: int = 140
    turn_samples: int = 100


@dataclass
class Decision:
    action: str  # fold, check, call, raise
    amount: int = 0
    note: str = ""


# Heads-up small-blind shove range (share of hands) by effective stack in bb.
_PUSH = [(2, 1.0), (3, 0.92), (4, 0.82), (5, 0.74), (6, 0.67), (7, 0.62), (8, 0.58),
         (9, 0.54), (10, 0.50), (11, 0.46), (12, 0.43), (13, 0.40)]
# Heads-up big-blind call-vs-shove is decided by equity, not a chart.

_OPEN_6MAX = {"early": 0.15, "middle": 0.19, "cutoff": 0.27, "button": 0.44, "small_blind": 0.36}


def _interp(table, x):
    if x <= table[0][0]:
        return table[0][1]
    for (x0, y0), (x1, y1) in zip(table, table[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return table[-1][1]


class Strategy:
    def __init__(self, model: OpponentModel | None = None, budget: Budget | None = None, seed=None):
        self.model = model or OpponentModel()
        self.budget = budget or Budget()
        self.rng = np.random.default_rng(seed)
        self._strength_cache = {}

    # ----------------------------------------------------------------- helpers
    def strengths(self, board):
        key = tuple(board)
        if key not in self._strength_cache:
            if len(self._strength_cache) > 16:
                self._strength_cache.clear()
            n = len(board)
            samples = self.budget.flop_samples if n == 3 else self.budget.turn_samples
            self._strength_cache[key] = combo_strengths(board, samples, self.rng)
        return self._strength_cache[key]

    def build_ranges(self, hs: HandState, board, opp_seats, my_seat, hero_cards):
        """Narrow each opponent's range through the hand's events."""
        dead = C.dead_mask(hero_cards)
        out = {}
        for s in opp_seats:
            w = np.where(dead, 0.0, 1.0)
            for ev in hs.events:
                if ev.seat != s or ev.act == "fold":
                    continue
                if ev.street == "preflop":
                    strength = R.PREFLOP_STRENGTH
                else:
                    n = {"flop": 3, "turn": 4, "river": 5}[ev.street]
                    if len(board) < n:
                        continue
                    strength = self.strengths(board[:n])
                w = self._narrow(w, strength, ev, s)
                if w.sum() <= 1e-9:
                    w = np.where(dead, 0.0, 1.0)
            out[s] = w
        return out

    def _narrow(self, w, strength, ev, seat):
        f = self.model.freqs(seat, ev.kind)
        m = self.model
        if ev.street == "preflop":
            if ev.act == "raise":
                frac = f.get("raise", 0.2)
                if ev.all_in and ev.kind in ("open", "vs_limp"):
                    frac = max(frac, 0.3)
                return R.keep_top(w, strength, frac, temp=0.03, floor=0.03)
            if ev.act == "call":
                fold = f.get("fold", 0.0)
                rz = f.get("raise", 0.0)
                cont = max(1.0 - fold, 0.05)
                return R.middle(w, strength, fold, rz / cont, raise_keep=0.35, temp=0.03)
            if ev.act == "check":  # big blind checks the option
                return R.cap(w, strength, f.get("raise", 0.3), keep_share=0.3, temp=0.03)
            return w

        bluff = m.bluff_share(seat)
        if ev.act == "raise":
            freq = f.get("raise", 0.4)
            size = ev.size_frac
            # bigger bets are more polar: fewer medium hands, same bluffs
            value = freq * (1.0 - bluff) * (1.0 if size <= 0.8 else 0.8 if size <= 1.3 else 0.65)
            if ev.kind == "vs_raise":
                value *= 0.7
            return R.polar(w, strength, value, freq * bluff, temp=0.035)
        if ev.act == "call":
            fold = f.get("fold", 0.4)
            # small bets get called wider
            fold *= float(np.clip((ev.size_frac / 0.6) ** 0.5, 0.4, 1.4))
            fold = min(fold, 0.85)
            rz = f.get("raise", 0.1)
            return R.middle(w, strength, fold, rz / max(1 - fold, 0.1), raise_keep=0.4, temp=0.035)
        if ev.act == "check":
            return R.cap(w, strength, 0.15, keep_share=0.45, temp=0.035)
        return w

    # ----------------------------------------------------------------- decide
    def decide(self, st, deadline: float | None = None) -> Decision:
        """`st` is a chipzen GameState (or anything with the same fields)."""
        hero = [C.parse(c) for c in st.hole_cards]
        board = [C.parse(c) for c in st.board]
        my = st.your_seat
        n_seats = len(st.opponent_stacks) + 1
        others = [s for s in range(n_seats) if s != my]
        stacks_now = {my: st.your_stack}
        for s, stack in zip(others, st.opponent_stacks):
            stacks_now[s] = stack

        hs = replay(st.action_history)
        start = {s: stacks_now.get(s, 0) + hs.contrib.get(s, 0) for s in stacks_now}
        hs = replay(st.action_history, start)
        bb = hs.bb or max(1, st.min_raise // 2 if st.phase == "preflop" else 1)

        live_opps = [s for s in others
                     if s not in hs.folded and (start.get(s, 0) > 0 or s in hs.contrib)]
        if not live_opps:
            return Decision("check" if st.to_call == 0 else "call", note="no live opponents")
        acting_opps = [s for s in live_opps if stacks_now.get(s, 0) > 0]

        my_total = start[my]
        opp_max = max(start[s] for s in live_opps)
        eff_start_bb = min(my_total, opp_max) / bb
        my_street = hs.street_contrib.get(my, 0)
        cur_bet = my_street + st.to_call

        ctx = _Ctx(st=st, hero=hero, board=board, my=my, others=others, live=live_opps,
                   acting=acting_opps, hs=hs, bb=bb, start=start, stacks=stacks_now,
                   eff_bb=eff_start_bb, cur_bet=cur_bet, my_street=my_street,
                   deadline=deadline, n_seats=n_seats)
        if st.phase == "preflop":
            return self._preflop(ctx)
        return self._postflop(ctx)

    # ---------------------------------------------------------------- preflop
    def _preflop(self, c):
        st = c.st
        cls = C.class_of(c.hero[0], c.hero[1])
        pct = R.preflop_top_fraction(cls)  # 0.005 = AA ... 1.0 = 32o
        kind = current_kind(c.hs, st.to_call)
        heads_up = len(c.live) == 1 and c.n_seats_live() == 2
        bb = c.bb
        rnd = self.rng.random()

        if kind == "open":
            if heads_up:
                if c.eff_bb <= 13:
                    push = _interp(_PUSH, c.eff_bb)
                    # widen against opponents who rarely call
                    opp = c.live[0]
                    if self.model.samples(opp, "vs_open") >= 10:
                        fold = self.model.freq(opp, "vs_open", "fold")
                        push = min(1.0, push * (0.85 + 0.6 * fold))
                    return Decision("raise", st.max_raise, "push") if pct <= push else Decision("fold")
                open_pct = 0.80 if c.eff_bb > 25 else 0.70
                opp = c.live[0]
                if self.model.samples(opp, "vs_open") >= 10:
                    fold = self.model.freq(opp, "vs_open", "fold")
                    three = self.model.freq(opp, "vs_open", "raise")
                    open_pct += 0.25 * (fold - 0.38) - 0.6 * max(three - 0.15, 0)
                open_pct = float(np.clip(open_pct, 0.55, 0.98))
                size = 2.5 if c.eff_bb > 30 else 2.2
                if pct <= open_pct:
                    return Decision("raise", int(round(size * bb)), "open")
                return Decision("check" if st.to_call == 0 else "fold")
            pos = c.position()
            base = _OPEN_6MAX.get(pos, 0.2)
            if c.eff_bb <= 12:
                if pct <= min(1.0, base * 1.4 + 0.05):
                    return Decision("raise", st.max_raise, "push")
                return Decision("check" if st.to_call == 0 else "fold")
            if pct <= base:
                return Decision("raise", int(round((2.5 if pos != "small_blind" else 3.0) * bb)), "open")
            return Decision("check" if st.to_call == 0 else "fold")

        if kind == "vs_limp" and st.to_call == 0:
            if c.eff_bb <= 12:
                if pct <= 0.35:
                    return Decision("raise", st.max_raise, "iso-push")
                return Decision("check")
            if pct <= 0.28 or (pct >= 0.75 and rnd < 0.10):
                return Decision("raise", int(round((3 + c.hs.limpers) * bb)), "iso")
            return Decision("check")

        # Facing a raise (or a limp we must complete in multiway pots)
        ranges = self.build_ranges(c.hs, c.board, c.live, c.my, c.hero)
        eq, _ = equity_vs_ranges(c.hero, [], [ranges[s] for s in c.live], self.budget.pre_trials, self.rng)
        to_call = st.to_call
        pot_after = st.pot + to_call
        need = to_call / max(pot_after, 1)
        my_stack = st.your_stack
        opp_all_in = not c.acting or all(c.stacks.get(s, 0) == 0 for s in c.live)
        if to_call >= my_stack or opp_all_in:
            return Decision("call" if eq >= need else "fold", note=f"allin eq={eq:.2f} need={need:.2f}")

        spr = (my_stack - to_call) / max(pot_after, 1)
        ip = c.in_position()
        realise = 1.0 if spr < 1 else (0.95 if ip else 0.82)
        if len(c.live) > 1:
            realise -= 0.05
        thr = {"vs_open": 0.62, "vs_3bet": 0.57, "vs_4bet": 0.53, "vs_limp": 0.62}.get(kind, 0.55)

        can_raise = "raise" in st.valid_actions and c.acting
        if can_raise and eq >= thr:
            return self._preflop_raise(c, kind, f"value eq={eq:.2f}")
        if (can_raise and kind == "vs_open" and heads_up and c.eff_bb > 35
                and 0.18 <= pct <= 0.45 and rnd < 0.10 * self._fold_factor(c.live[0], "vs_3bet")):
            return self._preflop_raise(c, kind, "3bet bluff")
        if eq * realise >= need + 0.01:
            return Decision("call", note=f"eq={eq:.2f} need={need:.2f}")
        return Decision("fold", note=f"eq={eq:.2f} need={need:.2f}")

    def _preflop_raise(self, c, kind, note):
        st = c.st
        if c.eff_bb <= 25:
            return Decision("raise", st.max_raise, note + " shove")
        mult = {"vs_open": 3.0 if c.in_position() else 3.6, "vs_limp": 4.0}.get(kind, 2.3)
        amount = int(c.cur_bet * mult)
        return Decision("raise", amount, note)

    def _fold_factor(self, seat, kind):
        fold = self.model.freq(seat, kind, "fold")
        return float(np.clip((fold - 0.2) / 0.3, 0.0, 1.8))

    # --------------------------------------------------------------- postflop
    def _postflop(self, c):
        st = c.st
        street = st.phase
        ranges = self.build_ranges(c.hs, c.board, c.live, c.my, c.hero)
        trials = self.budget.post_trials
        if c.deadline is not None and time.monotonic() > c.deadline - 1.0:
            trials = max(trials // 4, 500)
        eq, _ = equity_vs_ranges(c.hero, c.board, [ranges[s] for s in c.live], trials, self.rng)
        ip = c.in_position()
        multi = len(c.live) > 1
        rnd = self.rng.random()
        my_stack = st.your_stack
        pot = st.pot

        if st.to_call > 0:
            to_call = st.to_call
            need = to_call / max(pot + to_call, 1)
            opp_all_in = all(c.stacks.get(s, 0) == 0 for s in c.live) or not c.acting
            if to_call >= my_stack or opp_all_in:
                return Decision("call" if eq >= need else "fold", note=f"allin eq={eq:.2f} need={need:.2f}")
            realise = {"flop": 0.97 if ip else 0.9, "turn": 0.98 if ip else 0.94}.get(street, 1.0)
            raise_thr = {"flop": 0.72, "turn": 0.75, "river": 0.80}[street]
            if multi:
                raise_thr += 0.06
            can_raise = "raise" in st.valid_actions and c.acting
            if can_raise and eq >= raise_thr:
                return self._postflop_raise(c, f"value-raise eq={eq:.2f}")
            if (can_raise and street != "river" and not multi and 0.30 <= eq < 0.52
                    and rnd < 0.10 * self._fold_factor(c.live[0], "vs_raise")):
                return self._postflop_raise(c, f"semibluff eq={eq:.2f}")
            if eq * realise >= need:
                # shallow: get it in rather than call off most of the stack
                if can_raise and eq >= 0.55 and (my_stack - to_call) < 0.6 * (pot + to_call):
                    return Decision("raise", st.max_raise, f"commit eq={eq:.2f}")
                return Decision("call", note=f"eq={eq:.2f} need={need:.2f}")
            return Decision("fold", note=f"eq={eq:.2f} need={need:.2f}")

        # Nobody has bet: check or bet.
        if "raise" not in st.valid_actions or not c.acting:
            return Decision("check", note=f"eq={eq:.2f}")
        spr = my_stack / max(pot, 1)
        thr = {"flop": 0.58, "turn": 0.60, "river": 0.62}[street] + (0.0 if ip else 0.04)
        if multi:
            thr += 0.08
        if spr <= 1.3 and eq >= 0.55:
            return Decision("raise", st.max_raise, f"shove-spr eq={eq:.2f}")
        if eq >= thr:
            frac = ({"flop": 0.66, "turn": 0.75, "river": 0.9} if eq >= 0.82
                    else {"flop": 0.5, "turn": 0.6, "river": 0.66})[street]
            return self._bet(c, frac, f"value eq={eq:.2f}")

        fold_factor = 0.0 if multi else self._fold_factor(c.live[0], "vs_bet")
        if multi:
            fold_factor = 0.3 ** (len(c.live) - 1) * self._fold_factor(c.live[0], "vs_bet")
        pfa = c.hs.preflop_aggressor == c.my
        p = 0.0
        frac = 0.5
        if street == "flop":
            if pfa:
                p, frac = 0.55, 0.33
            elif eq >= 0.30:
                p = 0.22
            else:
                p = 0.10
        elif street == "turn":
            p = 0.22 if eq >= 0.25 else 0.10
            frac = 0.6
        else:  # river: bluff only with the bottom; medium hands take the showdown
            p = 0.28 if eq < 0.22 else 0.0
            frac = 0.75
        if rnd < p * fold_factor:
            return self._bet(c, frac, f"bluff eq={eq:.2f}")
        return Decision("check", note=f"eq={eq:.2f}")

    def _bet(self, c, frac, note):
        st = c.st
        amount = c.my_street + int(round(st.pot * frac))
        return Decision("raise", amount, note)

    def _postflop_raise(self, c, note):
        st = c.st
        amount = int(c.cur_bet * 3 + (st.pot - c.cur_bet - c.my_street) * 0.25)
        return Decision("raise", amount, note)


@dataclass
class _Ctx:
    st: object
    hero: list
    board: list
    my: int
    others: list
    live: list
    acting: list
    hs: HandState
    bb: int
    start: dict
    stacks: dict
    eff_bb: float
    cur_bet: int
    my_street: int
    deadline: float | None
    n_seats: int

    def n_seats_live(self):
        return len(self.live) + 1

    def _order(self):
        """Seats still in the hand in postflop acting order (first to act first)."""
        n = self.n_seats
        dealer = self.st.dealer_seat
        seats = set(self.live) | {self.my}
        if len(seats) == 2 and n >= 2:
            # heads-up: dealer acts last postflop
            other = next(s for s in seats if s != dealer) if dealer in seats else None
            if other is not None:
                return [other, dealer]
        return [s for s in ((dealer + i) % n for i in range(1, n + 1)) if s in seats]

    def in_position(self):
        order = self._order()
        return bool(order) and order[-1] == self.my

    def position(self):
        n = self.n_seats
        alive = [s for s in range(n) if self.start.get(s, 0) > 0 or s == self.my]
        k = len(alive)
        if k <= 2:
            return "button"
        dealer = self.st.dealer_seat
        if dealer not in alive:
            alive_sorted = alive
            dealer = alive_sorted[0]
        i = (alive.index(self.my) - alive.index(dealer)) % k
        if i == 0:
            return "button"
        if i == 1:
            return "small_blind"
        if i == 2:
            return "big_blind"
        if i == k - 1:
            return "cutoff"
        return "early" if i == 3 else "middle"
