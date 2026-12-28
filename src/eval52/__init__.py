"""eval52: poker hand scoring for any number of cards, up to the whole deck.

    >>> from eval52 import score, handtype
    >>> s = score(["As", "Ks", "Qs", "Js", "Ts", "2c", "2d"])
    >>> handtype(s)
    'Straight Flush'

`score(cards)` is the strength of the best 5-card hand among `cards`:
higher is better, equal is a split. Cards are strings, rank then suit
(`23456789TJQKA`, `cdhs`). Any number from 0 to 52; fewer than 5 cards
score the cards there are (a lone pair beats a lone ace). Scores only
compare with other eval52 scores.

`score_ints` takes cards as ints, `4 * rank + suit` (rank 0 = deuce,
suit order c d h s; `card("As") == 51`). `eval52.batch.score_batch`
scores many hands at once with numpy.
"""

from __future__ import annotations

from ._core import _INT_KEY, CARD_BITS, CARDS, HAND_TYPES, MAX_SCORE, as_int, evaluate

__version__ = "1.0.1"
__all__ = ["score", "score_ints", "handtype", "card", "card_str", "CARDS", "HAND_TYPES", "__version__"]

_INDEX = {c: i for i, c in enumerate(CARDS)}


def score(cards) -> int:
    """Strength of the best 5-card hand in `cards` (strings like 'As', 'Td').
    ValueError on a bad or repeated card."""
    m = [0, 0, 0, 0]  # the card loop lives here, not in a helper: one call less per hand
    for x in cards:
        try:
            s, b = CARD_BITS[x]
        except (KeyError, TypeError):
            raise ValueError(f"not a card: {x!r}") from None
        if m[s] & b:
            raise ValueError(f"card twice: {x!r}")
        m[s] |= b
    return evaluate(*m)


def score_ints(cards) -> int:
    """score() for cards as ints, 4 * rank + suit (numpy integers too)."""
    m = [0, 0, 0, 0]
    for x in cards:
        try:
            if type(x) is not int and (type(x) is bool or not hasattr(x, "__index__")):
                raise KeyError  # True and 1.0 would find card 1 in the dict
            s, b = _INT_KEY[x]
        except (KeyError, TypeError):
            raise ValueError(f"not a card: {x!r}") from None
        if m[s] & b:
            raise ValueError(f"card twice: {x!r}")
        m[s] |= b
    return evaluate(*m)


def handtype(value: int) -> str:
    """The hand class of a score: 'High Card', 'Pair', 'Two Pair', 'Trips',
    'Straight', 'Flush', 'Full House', 'Quads' or 'Straight Flush' (eval7's
    names)."""
    try:
        v = as_int(value)
    except TypeError:
        v = -1
    if not 0 <= v <= MAX_SCORE:
        raise ValueError(f"not an eval52 score: {value!r}")
    return HAND_TYPES[v >> 20]


def card(name: str) -> int:
    """The int of a card string: card('2c') == 0, card('As') == 51."""
    try:
        return _INDEX[name]
    except (KeyError, TypeError):
        raise ValueError(f"not a card: {name!r}") from None


def card_str(i: int) -> str:
    """The string of a card int: card_str(51) == 'As'."""
    try:
        v = as_int(i)
    except TypeError:
        v = -1
    if not 0 <= v < 52:
        raise ValueError(f"not a card: {i!r}")
    return CARDS[v]
