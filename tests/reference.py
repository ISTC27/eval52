"""The release gate's reference, written without eval52's ideas: a 5-card
evaluator by sorting and counting, and "best hand of n cards" as the
brute-force maximum over every 5-card subset.

The brute force uses a table of all 2,598,960 five-card hands, indexed by
the hand's colex combination number and holding its class (0 = worst of
the 7,462 distinct 5-card hands), so n cards cost C(n, 5) table reads in
numpy. The table is built from score5 once and cached next to this file.
"""

from __future__ import annotations

import itertools
import math
import os
import pathlib

import numpy as np

RANKS = "23456789TJQKA"
VERSION = 1  # bump when score5 changes, so a stale cached table isn't used
CACHE = pathlib.Path(__file__).resolve().parent / f".reference-5card-v{VERSION}.npy"
N5 = math.comb(52, 5)


def score5(hand) -> tuple:
    """Comparable key of a 5-card hand of card ints (4 * rank + suit)."""
    rs = sorted((c // 4 for c in hand), reverse=True)
    flush = len({c % 4 for c in hand}) == 1
    uniq = sorted(set(rs), reverse=True)
    straight = None
    if len(uniq) == 5 and uniq[0] - uniq[4] == 4:
        straight = uniq[0]
    elif uniq == [12, 3, 2, 1, 0]:
        straight = 3
    counts = sorted(((rs.count(r), r) for r in set(rs)), reverse=True)
    shape = [n for n, _ in counts]
    order = [r for _, r in counts]
    if straight is not None and flush:
        return (8, straight)
    if shape == [4, 1]:
        return (7, *order)
    if shape == [3, 2]:
        return (6, *order)
    if flush:
        return (5, *rs)
    if straight is not None:
        return (4, straight)
    if shape == [3, 1, 1]:
        return (3, *order)
    if shape == [2, 2, 1]:
        return (2, *order)
    if shape == [2, 1, 1, 1]:
        return (1, *order)
    return (0, *rs)


_BINOM = np.array([[math.comb(n, k) for k in range(6)] for n in range(53)], dtype=np.int64)


def colex(hands: np.ndarray) -> np.ndarray:
    """Colex number of each row of a (m, 5) array of distinct card ints."""
    s = np.sort(hands, axis=1)
    return sum(_BINOM[s[:, i], i + 1] for i in range(5))


def all_hands() -> np.ndarray:
    """Every 5-card hand, row i the hand with colex number i."""
    combos = np.array(list(itertools.combinations(range(52), 5)), dtype=np.int64)
    return combos[np.argsort(colex(combos))]


def table(combos: np.ndarray | None = None) -> np.ndarray:
    """The class of every 5-card hand (0 = worst), by colex number."""
    if CACHE.exists():
        try:
            cls = np.load(CACHE)
            if cls.shape == (N5,):
                return cls
        except (OSError, ValueError):
            pass  # a damaged cache is rebuilt
    combos = all_hands() if combos is None else combos
    keys = [score5(h) for h in combos.tolist()]
    rank = {k: n for n, k in enumerate(sorted(set(keys)))}
    cls = np.empty(N5, dtype=np.int16)
    cls[colex(combos)] = [rank[k] for k in keys]
    tmp = CACHE.with_name(f"{CACHE.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.save(f, cls)
    os.replace(tmp, CACHE)  # atomic: a crash or a second run never leaves half a file
    return cls


def best_class(hands: np.ndarray, cls: np.ndarray, chunk: int = 4_000_000) -> np.ndarray:
    """Brute force: the best 5-card class among each row's cards, (m, n) array, n >= 5."""
    m, n = hands.shape
    subsets = np.array(list(itertools.combinations(range(n), 5)), dtype=np.int64)
    out = np.empty(m, dtype=np.int64)
    rows = max(1, chunk // len(subsets))
    for lo in range(0, m, rows):
        h = hands[lo:lo + rows]
        picks = h[:, subsets]  # (rows, C(n,5), 5)
        ids = colex(picks.reshape(-1, 5)).reshape(len(h), len(subsets))
        out[lo:lo + rows] = cls[ids].max(axis=1)
    return out
