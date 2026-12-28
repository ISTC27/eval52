# eval52

eval52 tells you who wins a poker hand, however many cards are involved:
the usual seven, a dozen, or the whole deck. The name is a nod to eval7,
which most Python poker bots use and which tops out at seven cards in its
name (if not in practice).

```
pip install eval52
```

```python
from eval52 import score, handtype

me = score(["As", "Ks", "Qs", "Js", "Ts", "2c", "2d"])
you = score(["9h", "9d", "9c", "Ks", "Kd", "2c", "2d"])

me > you        # True
handtype(me)    # 'Straight Flush'
```

## Why this exists

We run ISTC's pokerbots events. For the December 2026 edition the game was
Blood Sacrifice Hold'em: a black river curses the board and cards keep
coming until a red one lands. Most hands end at the usual five board cards,
but a few go to 10, 15, or (once in a long while) 31. Every one of those
needs a correct winner.

eval7 is fast and correct up to 9 cards. From 10 on, once two suits each
have five or more cards, it can pick the wrong flush or miss a straight
flush altogether. We measured it on real Blood Sacrifice deals: about one
mis-scored showdown every two matches. That's rare, but a final can turn
on exactly that kind of hand, so we wanted a scorer that's right by
construction rather than one that's patched.

eval52 is that scorer. It's pure Python with no dependencies, it works for
0 to 52 cards, and in a bot it's quick enough that you won't notice the
difference.

## What's in it

`score(cards)` gives the strength of the best 5-card hand you can make
from `cards`, as an int. Higher wins, equal splits. Cards are strings,
rank then suit: `"As"`, `"Td"`, `"2c"` (ranks `23456789TJQKA`, suits
`cdhs`). With fewer than five cards you get the strength of what's there,
the way eval7 does it, so a lone pair still beats a lone ace. A card that
isn't one, or the same card twice, raises `ValueError`.

`handtype(score)` names the hand: `'High Card'`, `'Pair'`, `'Two Pair'`,
`'Trips'`, `'Straight'`, `'Flush'`, `'Full House'`, `'Quads'` or
`'Straight Flush'`. Same names as eval7, so code that switches on them
keeps working.

`score_ints(cards)` is the same thing for cards as ints, `4 * rank + suit`
(the deuce is rank 0, suits go c d h s). `card("As")` is 51 and
`card_str(51)` is `"As"`. Ints skip the string lookups, which matters in a
simulation loop.

`eval52.batch.score_batch(array)` scores a whole numpy array of hands at
once, one hand per row, `-1` for an empty slot. Install with
`pip install eval52[numpy]`.

Scores only mean something next to other eval52 scores. Don't compare them
with eval7's numbers. Within a major version (1.x) the functions and the
scores they return stay the same, so a score you saved still compares
with one from a later 1.x release.

## Is it right?

We didn't want to take our own word for it, so every release runs a gate
(`EVAL52_GATE=1 pytest tests/test_gate.py`, a few minutes):

1. All 2,598,960 five-card hands, ordered exactly as a separate, plain
   reference evaluator orders them (`tests/reference.py`, which sorts and
   counts and shares no code with eval52). That's 7,462 distinct hand
   values, one score each, with the textbook number of every hand type.
2. 2.4 million hands of 6 to 33 cards, each compared with the brute-force
   best of every 5-card subset. Half the hands from 10 cards up are built
   with two long suits on purpose, since that's where eval7 slips.
3. 3.6 million hands of 1 to 9 cards ordered exactly as eval7 orders them,
   with the same hand names.

A plain `pytest` runs a smaller sample of the same checks.

## How fast

`python bench/bench.py`, microseconds per hand, Python 3.12 on an Apple
laptop:

| cards | eval52.score | eval52.score_ints | eval7 | eval7 + fix | score_batch |
|---|---|---|---|---|---|
| 5 | 0.82 | 0.85 | 0.40 | 0.42 | 0.20 |
| 7 | 0.99 | 1.03 | 0.51 | 0.53 | 0.22 |
| 9 | 1.14 | 1.21 | 0.67 | 0.68 | 0.24 |
| 12 | 1.33 | 1.42 | 0.82 | 2.40 | 0.27 |
| 20 | 1.90 | 2.04 | 1.35 | 4.39 | 0.36 |
| 33 | 2.49 | 2.72 | 2.14 | 7.19 | 0.50 |

"eval7 + fix" is eval7 with the workaround it needs from 10 cards (score
each long suit on its own and take the best). eval7 is compiled (Cython);
eval52 is Python, so it's about twice as slow on ordinary hands and quicker than
the patched eval7 once boards get long. In a bot with a 2 second move
clock, a microsecond either way won't decide anything.

## How it works

A hand becomes four 13-bit numbers, one per suit, with a bit set for each
rank you hold in that suit. Pairs, trips and quads fall out of a few ANDs
and ORs across the four, a flush is any suit with five or more bits, and
small tables over the 8,192 possible rank sets give you the best straight
and the top kickers of any set. There's no "try every five cards" step, so
nothing gets slower or less correct as the hand grows.

## Using it in a bot

`botguide.md` covers showdowns, equity by simulation, the numpy version,
how much time you actually have per decision, and a few easy mistakes
to avoid.

## Licence and thanks

MIT. Made by the ISTC pokerbots team. If you find a hand it gets wrong,
please open an issue with the cards; we'd genuinely like to know.
