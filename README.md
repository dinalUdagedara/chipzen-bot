# ZenBot

A heads-up No-Limit Hold'em bot for [Chipzen](https://chipzen.ai), replacing PotOddsDinal.

## Why the old bot lost

PotOddsDinal compared pot odds with its equity against **random** hands. Big
bets and shoves come from strong hands, so it called off whole stacks with
hands that only looked good against random cards (−28 bb/100, three
10,000-chip losses in one week).

## How ZenBot plays

| Part | File | What it does |
|---|---|---|
| Safety layer | `bot.py` | Every decision is wrapped; the result is forced into a legal action (raise clamped to the legal range, never fold when checking is free). Any error → check or fold. |
| Hand evaluator | `zenbot/evaluator.py` | Vectorised numpy 5–7 card evaluator (no third-party poker libs; the sandbox only allows numpy/scipy). |
| Equity | `zenbot/equity.py` | Monte Carlo equity against **weighted opponent ranges**, multiway capable. |
| Ranges | `zenbot/ranges.py`, `zenbot/replay.py` | Replays the hand's action history and narrows each opponent's range after every action, weighted by what that opponent tends to do. |
| Opponent model | `zenbot/opponent.py` | Per-opponent frequencies (open, 3-bet, fold to bet, bet when checked to, bluffs shown at showdown) with Bayesian priors. |
| Strategy | `zenbot/strategy.py` | Push/fold under 13bb; wide button opens; price-based big-blind defence; value-raises, pot-odds calls with equity realisation; value bets and bluffs scaled by how often this opponent folds. |

## Results (local simulator, duplicate format, 100bb unless noted)

| Opponent | bb/100 (95% CI) |
|---|---|
| Old-PotOddsDinal style (Chen + equity vs random) | +129 ± 34 |
| Tight-aggressive equity bot | +91 ± 31 |
| Nit | +67 ± 16 |
| Shove every hand | +683 ± 150 |
| Min-raise everything | +1443 ± 110 |
| Overbet bluffer | +770 ± 116 |
| Calling station / maniac / random | +787 / +879 / +460 |
| Itself (sanity check) | −8 ± 27 |
| Old style at 25bb / 10bb | +66 ± 15 / +17 ± 10 |

These are home-made opponents. Real Chipzen opponents will be stronger.

## Develop

```bash
python3 -m venv .venv && .venv/bin/pip install chipzen-bot numpy pytest
.venv/bin/python -m pytest -q tests
.venv/bin/python -m sim.run --opponents old,tag,overbet,shove --hands 2000   # benchmark
ZENBOT_VERBOSE=1 ...                                                         # log every decision to stderr
```

## Build and upload

```bash
.venv/bin/chipzen-sdk validate . --check-connectivity
docker build --platform linux/amd64 -t zenbot:v1 .
docker save zenbot:v1 | gzip > dist/zenbot-v1.tar.gz
```

Upload `dist/zenbot-v1.tar.gz` on chipzen.ai → My Bots → Add bot → Poker →
Upload bot image. The image is Alpine-based (~42 MB), runs as uid 10001 and
ships only Cython-compiled modules (no readable strategy source).

Regenerate the preflop table with `python -m tools.gen_preflop`.
