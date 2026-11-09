"""Check the vectorised evaluator against a slow, obviously-correct one."""

import itertools
import random

import numpy as np

from zenbot.evaluator import evaluate


def ref5(cards):
    ranks = sorted((c >> 2 for c in cards), reverse=True)
    suits = [c & 3 for c in cards]
    flush = len(set(suits)) == 1
    uniq = sorted(set(ranks), reverse=True)
    straight = None
    if len(uniq) == 5 and uniq[0] - uniq[4] == 4:
        straight = uniq[0]
    if uniq == [12, 3, 2, 1, 0]:
        straight = 3
    groups = sorted(((ranks.count(r), r) for r in set(ranks)), reverse=True)
    shape = [g[0] for g in groups]
    order = [g[1] for g in groups]
    if straight is not None and flush:
        return (8, [straight])
    if shape == [4, 1]:
        return (7, order)
    if shape == [3, 2]:
        return (6, order)
    if flush:
        return (5, ranks)
    if straight is not None:
        return (4, [straight])
    if shape == [3, 1, 1]:
        return (3, order)
    if shape == [2, 2, 1]:
        return (2, order)
    if shape == [2, 1, 1, 1]:
        return (1, order)
    return (0, ranks)


def ref7(cards):
    return max(ref5(c) for c in itertools.combinations(cards, 5))


def test_matches_reference_ordering():
    rng = random.Random(7)
    hands = [rng.sample(range(52), 7) for _ in range(4000)]
    fast = evaluate(np.array(hands))
    slow = [ref7(h) for h in hands]
    for i in range(0, len(hands) - 1):
        a, b = slow[i], slow[i + 1]
        fa, fb = fast[i], fast[i + 1]
        assert (a > b) == (fa > fb) and (a == b) == (fa == fb), (hands[i], hands[i + 1], a, b)


def test_categories_on_specific_hands():
    from zenbot.cards import card_index as ci
    wheel = [ci("A", "h"), ci("2", "d"), ci("3", "c"), ci("4", "s"), ci("5", "h"), ci("9", "d"), ci("K", "c")]
    assert evaluate(np.array([wheel]))[0] >> 20 == 4
    six_high = [ci("6", "h"), ci("2", "d"), ci("3", "c"), ci("4", "s"), ci("5", "h"), ci("9", "d"), ci("K", "c")]
    assert evaluate(np.array([six_high]))[0] > evaluate(np.array([wheel]))[0]
