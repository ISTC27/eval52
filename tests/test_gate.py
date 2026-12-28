"""The release gate (the README's correctness claims):

1. every 5-card hand: eval52 orders all 2,598,960 exactly as the reference
   evaluator (tests/reference.py) does, with the known class counts;
2. random 6 to 33 card hands, plus hands built with two 5+ card suits
   (where eval7 goes wrong): eval52 equals the brute-force best of every
   5-card subset;
3. below 10 cards eval52 orders hands exactly as eval7 does (when eval7 is
   installed), with the same hand-type names.

    pytest tests/test_gate.py                    # quick sample
    EVAL52_GATE=1 pytest tests/test_gate.py -s   # full gate, a few minutes

The first run builds the reference's 5-card table (about a minute) and
caches it in tests/.
"""

import os

import pytest

np = pytest.importorskip("numpy")

import eval52  # noqa: E402
from eval52 import handtype, score_ints  # noqa: E402
from eval52.batch import score_batch  # noqa: E402

import reference  # noqa: E402

FULL = os.environ.get("EVAL52_GATE") == "1"
# hands per card count, n: (full gate, quick)
SIZES = {n: (500_000, 2_000) for n in range(6, 10)}
SIZES.update({n: (100_000, 1_000) for n in range(10, 13)})
SIZES.update({n: (10_000, 100) for n in range(13, 21)})
SIZES.update({n: (1_000, 20) for n in range(21, 34)})
CLASS_COUNTS = {"Straight Flush": 40, "Quads": 624, "Full House": 3744, "Flush": 5108, "Straight": 10200,
                "Trips": 54912, "Two Pair": 123552, "Pair": 1098240, "High Card": 1302540}


@pytest.fixture(scope="module")
def five():
    """Every 5-card hand: (cards by colex number, reference class, eval52 score)."""
    combos = reference.all_hands()
    return combos, reference.table(combos), score_batch(combos)


@pytest.fixture(scope="module")
def to_class(five):
    _, cls, sc = five
    return dict(zip(sc.tolist(), cls.tolist()))


def test_every_5_card_hand(five):
    combos, cls, sc = five
    assert len(sc) == 2_598_960
    pairs = np.unique(np.stack([cls, sc], axis=1), axis=0)
    # one score per class and one class per score, in the same order
    assert len(pairs) == len(np.unique(cls)) == len(np.unique(sc)) == 7462
    assert (np.diff(pairs[:, 0]) > 0).all() and (np.diff(pairs[:, 1]) > 0).all()
    names = np.array([handtype(int(x)) for x in pairs[:, 1]])
    per_class = np.bincount(cls.astype(np.int64))
    assert {n: int(per_class[names == n].sum()) for n in CLASS_COUNTS} == CLASS_COUNTS
    # the scalar path agrees with the batch path (all hands in the full gate)
    rows = range(len(combos)) if FULL else np.random.default_rng(1).integers(0, len(combos), 50_000)
    assert all(score_ints(combos[i].tolist()) == sc[i] for i in rows)


def two_suit_hands(rng, m, n):
    """Hands of n cards with 5+ cards in each of two suits."""
    out = np.empty((m, n), dtype=np.int64)
    for r in range(m):
        s1, s2 = rng.choice(4, 2, replace=False)
        k1 = rng.integers(5, min(13, n - 5) + 1)
        k2 = rng.integers(5, min(13, n - k1) + 1)
        picked = list(rng.choice(13, k1, replace=False) * 4 + s1) + list(rng.choice(13, k2, replace=False) * 4 + s2)
        rest = np.setdiff1d(np.arange(52), picked)
        picked += list(rng.choice(rest, n - len(picked), replace=False))
        out[r] = picked
    return out


@pytest.mark.parametrize("n", sorted(SIZES))
def test_n_cards_vs_brute_force(n, five, to_class):
    _, cls, _ = five
    rng = np.random.default_rng(1000 + n)
    m = SIZES[n][0 if FULL else 1]
    hands = np.argsort(rng.random((m, 52)), axis=1)[:, :n]
    if n >= 10:
        hands[: m // 2] = two_suit_hands(rng, m // 2, n)
    want = reference.best_class(hands, cls)
    got = np.array([to_class.get(s, -1) for s in score_batch(hands).tolist()])  # -1: not a 5-card score
    bad = np.flatnonzero(got != want)
    assert not len(bad), [eval52.card_str(int(c)) for c in hands[bad[0]]]
    scalar = range(m) if FULL else range(min(m, 200))
    assert all(score_ints(hands[i].tolist()) == score_batch(hands[i:i + 1])[0] for i in scalar)
    if FULL:
        print(f"\n{n} cards: {m:,} hands match the brute force")


def test_agrees_with_eval7_below_10_cards():
    eval7 = pytest.importorskip("eval7")
    cards = [eval7.Card(c) for c in eval52.CARDS]
    rng = np.random.default_rng(7)
    m = 400_000 if FULL else 20_000
    for n in range(1, 10):
        hands = np.argsort(rng.random((m, 52)), axis=1)[:, :n]
        e52 = score_batch(hands).tolist()
        e7 = [eval7.evaluate([cards[c] for c in h]) for h in hands.tolist()]
        pairs = sorted(set(zip(e7, e52)))
        # equal in one exactly when equal in the other, and the same order
        assert len(pairs) == len(set(e7)) == len(set(e52)), n
        assert [b for _, b in pairs] == sorted(b for _, b in pairs), n
        assert all(eval7.handtype(a) == handtype(b) for a, b in pairs), n
