"""The scorer: per-suit rank masks and lookup tables over 13-bit rank sets.

A hand is four 13-bit masks, one per suit, bit r set when the card of rank r
(0 = deuce, 12 = ace) of that suit is in the hand. Everything a 5-card hand
needs falls out of them with a few bit operations, for any number of cards:

    ranks present      a | b | c | d
    ranks held 2+      (a & b) | (c & d) | ((a | b) & (c | d))
    ranks held 3+      (a & b & (c | d)) | (c & d & (a | b))
    ranks held 4       a & b & c & d
    flush suits        suits with 5+ bits set

so there is no "best 5 of n" search and no limit on n. Score layout, as an
int: category << 20, then up to five ranks in 4-bit slots (rank + 1, so an
empty slot, 0, is below every rank and a hand of fewer than 5 cards still
compares sensibly).
"""

from __future__ import annotations

import operator

RANKS = "23456789TJQKA"
SUITS = "cdhs"
HAND_TYPES = ("High Card", "Pair", "Two Pair", "Trips", "Straight", "Flush", "Full House", "Quads",
              "Straight Flush")
HIGH_CARD, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS, STRAIGHT_FLUSH = (
    k << 20 for k in range(9))
MAX_SCORE = (8 << 20) | 0xFFFFF
_N = 1 << 13


def _tables():
    pop = [bin(m).count("1") for m in range(_N)]
    high = [m.bit_length() - 1 for m in range(_N)]  # -1 for no ranks
    straight = [-1] * _N  # top rank of the best straight in the set
    for m in range(_N):
        for top in range(12, 3, -1):
            run = 0b11111 << (top - 4)
            if m & run == run:
                straight[m] = top
                break
        else:
            if m & 0b1000000001111 == 0b1000000001111:  # A 2 3 4 5
                straight[m] = 3
    # top[k][m]: the k highest ranks of m, as rank + 1 in k 4-bit slots,
    # highest first (fewer ranks than k leave the low slots 0)
    top = {k: [0] * _N for k in (1, 2, 3, 5)}
    for m in range(_N):
        rs = [r for r in range(12, -1, -1) if m >> r & 1]
        for k in top:
            v = 0
            for i in range(k):
                v = v << 4 | (rs[i] + 1 if i < len(rs) else 0)
            top[k][m] = v
    return pop, high, straight, top


POP, HIGH, STRAIGHT_TOP, TOP = _tables()
TOP1, TOP2, TOP3, TOP5 = TOP[1], TOP[2], TOP[3], TOP[5]

# card int i = 4 * rank + suit is CARDS[i]; each card's (suit, rank bit)
CARDS = tuple(r + s for r in RANKS for s in SUITS)
INT_BITS = [(i % 4, 1 << (i // 4)) for i in range(52)]
CARD_BITS = dict(zip(CARDS, INT_BITS))


def as_int(x) -> int:
    """x as a plain int (numpy integers too); TypeError for bools and non-integers."""
    if isinstance(x, bool):
        raise TypeError("bool")
    return operator.index(x)


def evaluate(a: int, b: int, c: int, d: int) -> int:
    """Score of the hand with suit masks a, b, c, d."""
    any_ = a | b | c | d
    sf = fl = -1
    for m in (a, b, c, d):
        if POP[m] >= 5:
            t = STRAIGHT_TOP[m]
            if t > sf:
                sf = t
            if TOP5[m] > fl:
                fl = TOP5[m]
    if sf >= 0:
        return STRAIGHT_FLUSH | (sf + 1) << 16
    four = a & b & c & d
    if four:
        q = HIGH[four]
        return QUADS | (q + 1) << 16 | TOP1[any_ ^ (1 << q)] << 12
    three = (a & b & (c | d)) | (c & d & (a | b))
    two = (a & b) | (c & d) | ((a | b) & (c | d))
    if three:
        t = HIGH[three]
        rest = two ^ (1 << t)
        if rest:
            return FULL_HOUSE | (t + 1) << 16 | (HIGH[rest] + 1) << 12
    if fl >= 0:
        return FLUSH | fl
    st = STRAIGHT_TOP[any_]
    if st >= 0:
        return STRAIGHT | (st + 1) << 16
    if three:
        t = HIGH[three]
        return TRIPS | (t + 1) << 16 | TOP2[any_ ^ (1 << t)] << 8
    if two:
        p = HIGH[two]
        rest = two ^ (1 << p)
        if rest:
            q = HIGH[rest]
            return TWO_PAIR | (p + 1) << 16 | (q + 1) << 12 | TOP1[any_ ^ (1 << p) ^ (1 << q)] << 8
        return PAIR | (p + 1) << 16 | TOP3[any_ ^ (1 << p)] << 4
    return HIGH_CARD | TOP5[any_]


def masks(cards) -> list:
    """Suit masks of card strings; ValueError on a bad or repeated card."""
    m = [0, 0, 0, 0]
    for x in cards:
        try:
            s, b = CARD_BITS[x]
        except (KeyError, TypeError):
            raise ValueError(f"not a card: {x!r}") from None
        if m[s] & b:
            raise ValueError(f"card twice: {x!r}")
        m[s] |= b
    return m


def int_masks(cards) -> list:
    """Suit masks of card ints (4 * rank + suit); ValueError on a bad or repeated card."""
    m = [0, 0, 0, 0]
    for x in cards:
        if type(x) is not int:
            try:
                x = as_int(x)
            except TypeError:
                raise ValueError(f"not a card: {x!r}") from None
        if not 0 <= x < 52:
            raise ValueError(f"not a card: {x!r}")
        s, b = INT_BITS[x]
        if m[s] & b:
            raise ValueError(f"card twice: {x!r}")
        m[s] |= b
    return m
