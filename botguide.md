# Using eval52 in a poker bot

This is the practical side: how to call eval52 from a bot without wasting
your time budget. The examples are plain heads-up Hold'em. If you're here
for ISTC's Blood Sacrifice event, the last section is about you.

## Who won?

At a showdown you have both players' cards and the board. Score each side
and compare:

```python
from eval52 import score

board = ["Qs", "7d", "2c", "Kh", "3s"]
mine = score(["As", "Ks"] + board)
theirs = score(["Qd", "Qc"] + board)

if mine > theirs:
    result = "won"
elif mine == theirs:
    result = "split"
else:
    result = "lost"
```

Pass everything you hold plus everything on the board, in any order.
eval52 finds the best five itself, so don't pre-select cards.

## How strong is my hand right now?

`handtype` gives you the class, which is handy for simple rules
("raise with two pair or better"):

```python
from eval52 import score, handtype

s = score(["As", "Ks", "Qs", "7d", "2c"])
handtype(s)   # 'High Card'
```

The raw score orders hands within a class too, so `score(a) > score(b)`
is always the comparison you want. Don't do arithmetic on scores; only
compare them.

## Equity by simulation

The question a bot usually needs answered is "how often does my hand win
from here?". The simple way is to deal the rest of the hand at random many
times and count. Against an opponent whose cards you don't know:

```python
import random

from eval52 import card, score_ints


def equity(hole, board, trials=1000, rng=random):
    """Chance my hand wins (ties count half) against one random hand,
    running the board out to 5 cards."""
    mine = [card(c) for c in hole]
    seen = [card(c) for c in board]
    deck = [c for c in range(52) if c not in mine and c not in seen]
    need = 5 - len(seen)
    wins = 0.0
    for _ in range(trials):
        draw = rng.sample(deck, need + 2)
        full = seen + draw[2:]
        me, them = score_ints(mine + full), score_ints(draw[:2] + full)
        wins += 1.0 if me > them else 0.5 if me == them else 0.0
    return wins / trials


equity(["Ah", "Ad"], [])    # about 0.85
```

Two things make this faster than the obvious version. It converts cards
to ints once, outside the loop, and uses `score_ints`, so nothing gets
parsed per trial. And it draws the opponent's cards and the rest of the
board in one `sample` call.

A thousand trials take about 4 ms in plain Python on a laptop and give you
the answer to within about 1.5 percentage points. Ten thousand gets you to
about 0.5 points, at ten times the cost.

## The same, with numpy

If you have numpy, you can run all the trials at once. It's roughly 2 to 3
times faster per trial, which pays off when you want a lot of them:

```python
import numpy as np

from eval52 import card
from eval52.batch import score_batch


def equity_np(hole, board, trials=10000, rng=np.random.default_rng()):
    """equity(), all trials at once."""
    mine = np.array([card(c) for c in hole])
    seen = np.array([card(c) for c in board], dtype=int)
    deck = np.setdiff1d(np.arange(52), np.concatenate([mine, seen]))
    need = 5 - len(seen)
    # each trial shuffles the deck and takes the first need + 2 cards
    draw = rng.permuted(np.tile(deck, (trials, 1)), axis=1)[:, :need + 2]
    full = np.concatenate([np.tile(seen, (trials, 1)), draw[:, 2:]], axis=1)
    me = score_batch(np.concatenate([np.tile(mine, (trials, 1)), full], axis=1))
    them = score_batch(np.concatenate([draw[:, :2], full], axis=1))
    return float(np.mean((me > them) + 0.5 * (me == them)))
```

Ten thousand trials take about 15 to 20 ms. The shuffle is most of that;
the scoring itself is cheap.

If you try to speed up the dealing, keep it fair. Taking the k smallest of
some random numbers with `argpartition` picks a fair *set* of cards, but
the order inside that set isn't random, so splitting it into "their hole
cards" and "the board" by position can bias the result. `permuted` (or a
full `argsort`) doesn't have that problem.

## How much time do you have?

Work it out from your event's limits rather than guessing. For ISTC's
December 2026 event: 2 s per decision, but only 30 s of thinking time for
the whole 1,000-hand match. That's 30 ms a hand on average, and a hand has
a few decisions, so think 5 to 10 ms per decision if you want to use the
budget evenly. That's 1,000 to 2,000 plain-Python trials, or several
thousand with numpy.

A common pattern is to spend little on easy spots (folding junk pre-flop
needs no simulation) and save the budget for the big decisions late in a
hand.

## Mistakes worth avoiding

- **Comparing scores from different libraries.** An eval52 score and an
  eval7 score are different numbers for the same hand. Pick one scorer and
  use it everywhere in your bot.
- **Parsing strings inside a loop.** `score(["As", ...])` looks each card
  up. In a loop that runs thousands of times, convert to ints once and
  call `score_ints`.
- **Dealing a card twice.** A simulation that forgets to remove a card
  from the deck will hand it out twice. eval52 raises `ValueError` when a
  hand holds the same card twice, so this shows up as a crash instead of
  as quietly wrong numbers. Don't wrap it in a `try` and move on; fix the
  deck.
- **Scoring before the flop and reading too much into it.** Before the
  flop you have two cards, and `score` tells you only "pair" or "high
  card". Equity by simulation is the useful number there.

## Blood Sacrifice Hold'em (ISTC, December 2026)

eval52 handles long boards without any extra work: pass all the board
cards, however many there are, plus the hole cards a player still has
after any sacrifice. That's it for scoring.

What it doesn't do is simulate the curse. The examples above deal five
board cards; in Blood Sacrifice the board keeps going while black cards
come and nobody sacrifices, and your opponent might give up a red card
along the way. We deliberately don't ship a curse-aware equity function:
working out how the curse changes your odds is a big part of what makes
this year's game interesting. The building blocks are all here, though.
Adapting `equity` to deal one more card while the last one was black is
a few lines.
