"""Microseconds per hand, by number of cards: eval52 against eval7 (and eval7
with the max-over-suits fix it needs from 10 cards) when eval7 is installed.

    python bench/bench.py
"""

from __future__ import annotations

import platform
import random
import sys
import time

import eval52

SIZES = (5, 7, 9, 12, 20, 33)
HANDS = 2000


def per_hand(f, hands, repeat=5) -> float:
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        for h in hands:
            f(h)
        best = min(best, time.perf_counter() - t)
    return best / len(hands) * 1e6


def main() -> None:
    rng = random.Random(52)
    cols = ["eval52.score", "eval52.score_ints"]
    try:
        import eval7
        E = {c: eval7.Card(c) for c in eval52.CARDS}

        def e7(h):
            return eval7.evaluate([E[c] for c in h])

        def e7_fixed(h):
            best = eval7.evaluate([E[c] for c in h])
            if len(h) >= 10:
                for s in "cdhs":
                    same = [E[c] for c in h if c[1] == s]
                    if len(same) >= 5:
                        best = max(best, eval7.evaluate(same))
            return best
        cols += ["eval7", "eval7 + fix"]
    except ImportError:
        eval7 = None
    try:
        import numpy as np
        from eval52.batch import score_batch
        cols.append("score_batch")
    except ImportError:
        np = None
    print(f"Python {platform.python_version()}, {platform.machine()}, {HANDS} hands per size, best of 5")
    print("| cards | " + " | ".join(cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for n in SIZES:
        hands = [rng.sample(eval52.CARDS, n) for _ in range(HANDS)]
        ints = [[eval52.card(c) for c in h] for h in hands]
        row = [per_hand(eval52.score, hands), per_hand(eval52.score_ints, ints)]
        if eval7:
            row += [per_hand(e7, hands), per_hand(e7_fixed, hands)]
        if np is not None:
            arr = np.array(ints)
            best = float("inf")
            for _ in range(5):
                t = time.perf_counter()
                score_batch(arr)
                best = min(best, time.perf_counter() - t)
            row.append(best / HANDS * 1e6)
        print(f"| {n} | " + " | ".join(f"{x:.2f}" for x in row) + " |")


if __name__ == "__main__":
    sys.exit(main())
