"""Measure ZenBot against the baselines.

Duplicate format: every deck is played twice with the seats swapped, which
cancels most of the card luck. Stacks reset to `--depth` big blinds each hand.

    python -m sim.run --opponents old,station,maniac,nit,tag --hands 4000
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import random
import time

from bot import ZenBot
from sim import baselines as B
from sim.engine import play_hand
from zenbot.strategy import Budget

SIM_BUDGET = Budget(pre_trials=1500, post_trials=2000, flop_samples=24, turn_samples=20)

OPPONENTS = {
    "old": lambda seed: B.OldPotOdds(seed),
    "station": lambda seed: B.CallingStation(),
    "maniac": lambda seed: B.Maniac(seed),
    "nit": lambda seed: B.Nit(),
    "random": lambda seed: B.RandomBot(seed),
    "tag": lambda seed: B.TAG(seed),
    "shove": lambda seed: B.ShoveBot(),
    "minraise": lambda seed: B.MinRaiser(),
    "overbet": lambda seed: B.OverbetBluffer(seed),
    "self": lambda seed: ZenBot(SIM_BUDGET, seed=seed + 99),
}


def run_chunk(args):
    opp_name, seed, n_decks, depth = args
    rng = random.Random(seed)
    hero = ZenBot(SIM_BUDGET, seed=seed)
    opp = OPPONENTS[opp_name](seed)
    sb, bb = 50, 100
    results = []
    illegal = 0
    for i in range(n_decks):
        deck = rng.sample(range(52), 9)
        pair = 0
        for hero_seat in (0, 1):
            bots = [None, None]
            bots[hero_seat] = hero
            bots[1 - hero_seat] = opp
            # same deck and button both times; the bots swap seats, so each
            # plays the other's cards and position on the replay
            dealer = i % 2
            d = deck
            delta, bad = play_hand(bots, [depth * bb, depth * bb], dealer, d, 2 * i + hero_seat + 1, sb, bb,
                                   strict=False)
            illegal += bad
            pair += delta[hero_seat]
        results.append(pair / bb)  # bb won over the two hands of this deck
    return results, illegal, hero.errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opponents", default="old,station,maniac,nit,tag")
    ap.add_argument("--hands", type=int, default=2000, help="decks per opponent (x2 hands)")
    ap.add_argument("--depth", type=int, default=100)
    ap.add_argument("--workers", type=int, default=max(mp.cpu_count() - 1, 1))
    ap.add_argument("--chunk", type=int, default=250)
    args = ap.parse_args()

    with mp.Pool(args.workers) as pool:
        for name in args.opponents.split(","):
            t = time.time()
            jobs = [(name, 1000 + k, min(args.chunk, args.hands - k * args.chunk), args.depth)
                    for k in range(math.ceil(args.hands / args.chunk))]
            pairs, illegal, errors = [], 0, 0
            for res, bad, err in pool.imap_unordered(run_chunk, jobs):
                pairs += res
                illegal += bad
                errors += err
            n = len(pairs)
            mean = sum(pairs) / n
            sd = (sum((x - mean) ** 2 for x in pairs) / max(n - 1, 1)) ** 0.5
            per100 = mean / 2 * 100
            se100 = sd / math.sqrt(n) / 2 * 100
            print(f"{name:8s} {per100:+8.1f} bb/100  ±{1.96 * se100:5.1f} (95%)  "
                  f"hands={2 * n}  illegal={illegal}  errors={errors}  {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
