"""Many hands at once with numpy (`pip install eval52[numpy]`).

    >>> import numpy as np
    >>> from eval52 import card, score
    >>> from eval52.batch import score_batch
    >>> a, b = "As Ks Qs Js Ts 2c 2d".split(), "Ah Ad 9c 9d 2s 3s".split()
    >>> hands = np.array([[card(c) for c in a], [card(c) for c in b] + [-1]])
    >>> score_batch(hands).tolist() == [score(a), score(b)]
    True

`score_batch(cards)`: cards is an int array of shape (hands, k) of card ints
(4 * rank + suit), -1 for an empty place, so hands of different sizes share
an array. Returns int64 scores equal to `eval52.score_ints` hand by hand.
"""

from __future__ import annotations

import numpy as np

from . import _core

_POP = np.array(_core.POP, dtype=np.int64)
_HIGH = np.array(_core.HIGH, dtype=np.int64)
_STRAIGHT = np.array(_core.STRAIGHT_TOP, dtype=np.int64)
_TOP1, _TOP2, _TOP3, _TOP5 = (np.array(t, dtype=np.int64) for t in (_core.TOP1, _core.TOP2, _core.TOP3, _core.TOP5))
_BIT = np.int64(1) << np.arange(13, dtype=np.int64)


def suit_masks(cards: np.ndarray) -> np.ndarray:
    """(hands, 4) suit masks of a (hands, k) card array; ValueError on a bad
    or repeated card."""
    cards = np.asarray(cards)
    if cards.ndim != 2 or not np.issubdtype(cards.dtype, np.integer):
        raise ValueError("cards must be a 2-d int array of shape (hands, k)")
    if ((cards < -1) | (cards > 51)).any():
        raise ValueError("card ints are 0 to 51, or -1 for no card")
    held = cards >= 0
    c = np.where(held, cards, 0).astype(np.int64)
    bits = np.where(held, _BIT[c // 4], 0)
    m = np.zeros((cards.shape[0], 4), dtype=np.int64)
    for s in range(4):
        m[:, s] = np.bitwise_or.reduce(np.where(c % 4 == s, bits, 0), axis=1)
    if (_POP[m].sum(axis=1) != held.sum(axis=1)).any():
        raise ValueError("a hand holds the same card twice")
    return m


def score_masks(m: np.ndarray) -> np.ndarray:
    """Scores of (hands, 4) suit masks: _core.evaluate, vectorised."""
    a, b, c, d = m[:, 0], m[:, 1], m[:, 2], m[:, 3]
    any_ = a | b | c | d
    flush_suit = _POP[m] >= 5
    sf = np.where(flush_suit, _STRAIGHT[m], -1).max(axis=1)
    fl = np.where(flush_suit, _TOP5[m], -1).max(axis=1)
    four = a & b & c & d
    three = (a & b & (c | d)) | (c & d & (a | b))
    two = (a & b) | (c & d) | ((a | b) & (c | d))
    q, t, p = _HIGH[four], _HIGH[three], _HIGH[two]
    one = np.int64(1)
    t_bit = np.where(t >= 0, one << np.maximum(t, 0), 0)
    p_bit = np.where(p >= 0, one << np.maximum(p, 0), 0)
    fh_pair = two & ~t_bit
    q2 = _HIGH[two & ~p_bit]
    q2_bit = np.where(q2 >= 0, one << np.maximum(q2, 0), 0)
    st = _STRAIGHT[any_]

    out = _core.HIGH_CARD | _TOP5[any_]
    out = np.where(p >= 0, _core.PAIR | (p + 1) << 16 | _TOP3[any_ & ~p_bit] << 4, out)
    out = np.where(q2 >= 0, _core.TWO_PAIR | (p + 1) << 16 | (q2 + 1) << 12 | _TOP1[any_ & ~p_bit & ~q2_bit] << 8, out)
    out = np.where(t >= 0, _core.TRIPS | (t + 1) << 16 | _TOP2[any_ & ~t_bit] << 8, out)
    out = np.where(st >= 0, _core.STRAIGHT | (st + 1) << 16, out)
    out = np.where(fl >= 0, _core.FLUSH | fl, out)
    out = np.where((t >= 0) & (fh_pair != 0), _core.FULL_HOUSE | (t + 1) << 16 | (_HIGH[fh_pair] + 1) << 12, out)
    q_bit = np.where(q >= 0, one << np.maximum(q, 0), 0)
    out = np.where(q >= 0, _core.QUADS | (q + 1) << 16 | _TOP1[any_ & ~q_bit] << 12, out)
    out = np.where(sf >= 0, _core.STRAIGHT_FLUSH | (sf + 1) << 16, out)
    return out


def score_batch(cards) -> np.ndarray:
    """eval52.score_ints for every row of a (hands, k) card array (-1 = no card)."""
    return score_masks(suit_masks(cards))
