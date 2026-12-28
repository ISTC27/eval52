# eval52

Poker hand scoring for any number of cards, up to the whole deck. Pure
Python, no dependencies; numpy optional for scoring many hands at once.

eval7 scores 5 to 7 cards correctly and slips once a hand has two suits
with 5+ cards each (10+ cards): it can pick the wrong flush or miss a
straight flush. Games that deal long boards need a scorer that is right
for any count. eval52 is correct by construction for 0 to 52 cards, and
every release passes the gate below.

```
pip install eval52            # pure Python
pip install eval52[numpy]     # plus eval52.batch
```

## Use

```python
from eval52 import score, handtype

a = score(["As", "Ks", "Qs", "Js", "Ts", "2c", "2d"])
b = score(["9h", "9d", "9c", "Ks", "Kd", "2c", "2d"])
a > b                  # True: higher is better, equal is a split
handtype(a)            # 'Straight Flush'
```

- `score(cards)`: the strength of the best 5-card hand among `cards`, an
  int. Cards are strings, rank then suit: `23456789TJQKA`, `cdhs`. Any
  number of cards from 0 to 52. Fewer than 5 cards score the cards there
  are (a lone pair beats a lone ace, as in eval7). A bad or repeated card
  raises `ValueError`.
- `handtype(score)`: `'High Card'`, `'Pair'`, `'Two Pair'`, `'Trips'`,
  `'Straight'`, `'Flush'`, `'Full House'`, `'Quads'` or
  `'Straight Flush'`, the same names as eval7.
- `score_ints(cards)`: the same for card ints, `4 * rank + suit` (rank 0
  is the deuce, suits in the order c d h s). `card("As")` is 51,
  `card_str(51)` is `"As"`, `CARDS[i]` is card i's string.
- `eval52.batch.score_batch(array)`: a `(hands, k)` int array of card ints,
  `-1` for an empty place, to int64 scores equal to `score_ints` row by
  row. For equity and run-out simulations.

Scores only compare with other eval52 scores. Their values are stable
within a major version.

## How it works

A hand is four 13-bit masks, one per suit. Ranks held twice, three times
and four times are bit operations on the four masks; flush suits are the
masks with 5+ bits. Tables over the 8,192 possible rank sets give the top
straight and the top k ranks of any set. There is no "best 5 of n" search,
so the cost grows only with reading the cards and nothing depends on n
being small.

## Correctness: the release gate

`EVAL52_GATE=1 pytest tests/test_gate.py`, run before every release:

1. **All 2,598,960 five-card hands** are ordered exactly as by an
   independent reference evaluator (sorting and counting,
   `tests/reference.py`): 7,462 distinct classes, one score each, in the
   same order, with the textbook count of every hand type.
2. **Millions of 6 to 33 card hands** (2.4 million: 500,000 per size from
   6 to 9 cards, down to 1,000 per size from 21 to 33, half of those from
   10 cards built with two 5+ card suits) equal the brute-force best of
   every 5-card subset under the reference.
3. **Below 10 cards, eval52 orders hands exactly as eval7** (3.6 million
   hands of 1 to 9 cards, same hand-type names).

`pytest` alone runs a quick sample of the same tests.

## Speed

`python bench/bench.py`, microseconds per hand, best of 5 (Python 3.12,
Apple M-series):

| cards | eval52.score | eval52.score_ints | eval7 | eval7 + fix | score_batch |
|---|---|---|---|---|---|
| 5 | 0.90 | 0.99 | 0.41 | 0.42 | 0.20 |
| 7 | 1.11 | 1.13 | 0.52 | 0.53 | 0.23 |
| 9 | 1.22 | 1.34 | 0.68 | 0.69 | 0.24 |
| 12 | 1.37 | 1.66 | 0.87 | 2.56 | 0.29 |
| 20 | 2.02 | 2.17 | 1.42 | 4.51 | 0.36 |
| 33 | 2.58 | 2.88 | 2.16 | 7.34 | 0.50 |

"eval7 + fix" is eval7 plus the max over each 5+ card suit, which it needs
from 10 cards to be right. eval7 is compiled; eval52 is pure Python,
about 2x slower up to 9 cards and faster than eval7 with the fix from 10.

## License

MIT. Made for ISTC's pokerbots (Blood Sacrifice Hold'em, where a cursed
board keeps dealing).
