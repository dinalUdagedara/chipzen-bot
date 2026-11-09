"""A heads-up NLHE dealer that drives Chipzen `Bot` objects locally.

It builds the same GameState the SDK hands to `decide()` and calls the same
hooks (on_round_start, on_phase_change, on_round_result), following the wire
rules in POKER-GAME-STATE-PROTOCOL.md: `raise` is a street total, `call` is
chips added, blinds are synthetic `post_*` history entries.
"""

from __future__ import annotations

from chipzen import Card, GameState

from zenbot.cards import to_str
from zenbot.evaluator import evaluate

STREETS = ["preflop", "flop", "turn", "river"]


class IllegalAction(Exception):
    pass


def play_hand(bots, stacks, dealer, deck, hand_number, sb, bb, strict=True):
    """Play one heads-up hand. Returns (net chip change per seat, illegal action count)."""
    n = 2
    stacks = list(stacks)
    start = list(stacks)
    hole = {0: deck[0:2], 1: deck[2:4]}
    board_all = deck[4:9]
    history = []
    contrib = [0, 0]
    street_c = [0, 0]
    folded = [False, False]
    illegal = 0

    def card_objs(cs):
        return [Card.from_str(to_str(c)) for c in cs]

    for s in range(n):
        bots[s].on_round_start({
            "type": "round_start",
            "state": {"hand_number": hand_number, "dealer_seat": dealer,
                      "your_hole_cards": [to_str(c) for c in hole[s]], "stacks": start},
        })

    def post(seat, amount, name):
        amount = min(amount, stacks[seat])
        stacks[seat] -= amount
        contrib[seat] += amount
        street_c[seat] += amount
        history.append({"seat": seat, "action": name, "amount": amount, "phase": "preflop", "is_timeout": False})

    sb_seat, bb_seat = dealer, 1 - dealer
    post(sb_seat, sb, "post_small_blind")
    post(bb_seat, bb, "post_big_blind")

    board = []
    for street in STREETS:
        if street != "preflop":
            board = board_all[: {"flop": 3, "turn": 4, "river": 5}[street]]
            street_c = [0, 0]
            for s in range(n):
                bots[s].on_phase_change({"type": "phase_change",
                                         "state": {"phase": street, "board": [to_str(c) for c in board]}})
        if sum(folded) or min(stacks) == 0:
            continue
        cur_bet = max(street_c)
        last_inc = bb
        actor = sb_seat if street == "preflop" else bb_seat
        acted = [False, False]
        while True:
            if folded[0] or folded[1]:
                break
            other = 1 - actor
            to_call = cur_bet - street_c[actor]
            if acted[actor] and to_call == 0:
                break
            if stacks[actor] == 0:
                if acted[other] or stacks[other] == 0:
                    break
                actor = other
                continue
            if to_call == 0 and acted[other] and acted[actor]:
                break
            valid = []
            if to_call > 0:
                valid += ["fold", "call"]
            else:
                valid.append("check")
            can_raise = stacks[other] > 0 and stacks[actor] > to_call
            min_raise = cur_bet + last_inc
            max_raise = street_c[actor] + stacks[actor]
            if can_raise:
                valid.append("raise")
            state = GameState(
                hand_number=hand_number, phase=street, hole_cards=card_objs(hole[actor]),
                board=card_objs(board), pot=sum(contrib), your_stack=stacks[actor],
                opponent_stacks=[stacks[other]], your_seat=actor, dealer_seat=dealer,
                to_call=min(to_call, stacks[actor]), min_raise=min_raise, max_raise=max_raise,
                valid_actions=valid, action_history=[dict(h) for h in history],
            )
            act = bots[actor].decide(state)
            name = act.action
            if name == "all_in":
                name, amt = ("raise", max_raise) if can_raise else ("call", 0)
            else:
                amt = act.amount
            if name not in valid:
                illegal += 1
                if strict:
                    raise IllegalAction(f"{name} not in {valid}")
                name = "check" if "check" in valid else "fold"
            if name == "fold":
                folded[actor] = True
                history.append({"seat": actor, "action": "fold", "amount": 0, "phase": street, "is_timeout": False})
            elif name == "check":
                history.append({"seat": actor, "action": "check", "amount": 0, "phase": street, "is_timeout": False})
            elif name == "call":
                pay = min(to_call, stacks[actor])
                stacks[actor] -= pay
                contrib[actor] += pay
                street_c[actor] += pay
                history.append({"seat": actor, "action": "call", "amount": pay, "phase": street, "is_timeout": False})
            else:  # raise
                lo = min(min_raise, max_raise)
                if not (lo <= amt <= max_raise):
                    illegal += 1
                    if strict:
                        raise IllegalAction(f"raise {amt} outside [{lo}, {max_raise}]")
                    amt = max(lo, min(amt, max_raise))
                pay = amt - street_c[actor]
                stacks[actor] -= pay
                contrib[actor] += pay
                street_c[actor] = amt
                inc = amt - cur_bet
                if inc >= last_inc:
                    last_inc = inc
                    acted[other] = False  # full raise reopens action
                else:
                    acted[other] = False if street_c[other] < amt else acted[other]
                cur_bet = amt
                history.append({"seat": actor, "action": "raise", "amount": amt, "phase": street, "is_timeout": False})
            acted[actor] = True
            actor = other

    # settle
    if folded[0] or folded[1]:
        winner = 1 if folded[0] else 0
        winners = [winner]
        showdown = []
        payouts = {winner: sum(contrib)}
    else:
        board = board_all
        matched = min(contrib)
        refund = {s: contrib[s] - matched for s in range(n)}
        vals = [int(evaluate([list(hole[s]) + list(board)])[0]) for s in range(n)]
        best = max(vals)
        winners = [s for s in range(n) if vals[s] == best]
        pot = matched * 2
        payouts = {s: pot // len(winners) for s in winners}
        if len(winners) == 2 and pot % 2:
            payouts[min(winners)] += 1
        for s in range(n):
            if refund[s]:
                payouts[s] = payouts.get(s, 0) + refund[s]
        showdown = [{"seat": s, "hole_cards": [to_str(c) for c in hole[s]]} for s in range(n)]
    final = [stacks[s] + payouts.get(s, 0) for s in range(n)]
    result = {
        "hand_number": hand_number, "winner_seats": winners, "pot": sum(contrib),
        "payouts": [{"seat": s, "amount": a} for s, a in payouts.items()],
        "showdown": showdown, "action_history": history, "stacks": final,
    }
    for s in range(n):
        bots[s].on_round_result({"type": "round_result", "result": dict(result)})
    return [final[s] - start[s] for s in range(n)], illegal
