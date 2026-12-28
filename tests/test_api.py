import random

import pytest

import eval52
from eval52 import HAND_TYPES, card, card_str, handtype, score, score_ints


def s(text):
    return score(text.split())


@pytest.mark.parametrize("hand, name", [
    ("As Ks Qs Js Ts", "Straight Flush"),
    ("5d 4d 3d 2d Ad", "Straight Flush"),
    ("As Ad Ac Ah 2c", "Quads"),
    ("As Ad Ac 2h 2c", "Full House"),
    ("As 9s 7s 5s 2s", "Flush"),
    ("As Kd Qc Jh Tc", "Straight"),
    ("5s 4d 3c 2h Ac", "Straight"),
    ("As Ad Ac 3h 2c", "Trips"),
    ("As Ad 3c 3h 2c", "Two Pair"),
    ("As Ad 4c 3h 2c", "Pair"),
    ("As Kd 4c 3h 2c", "High Card"),
    ("", "High Card"),
    ("As", "High Card"),
    ("As Ad", "Pair"),
    ("2c 3d 4h 5s", "High Card"),
])
def test_hand_types(hand, name):
    assert handtype(s(hand)) == name


def test_order_of_classes():
    hands = ["As Kd 4c 3h 2c", "2s 2d 4c 3h 5c", "As Ad 3c 3h 2c", "As Ad Ac 3h 2c", "5s 4d 3c 2h Ac",
             "As 9s 7s 5s 2s", "As Ad Ac 2h 2c", "As Ad Ac Ah 2c", "5d 4d 3d 2d Ad"]
    scores = [s(h) for h in hands]
    assert scores == sorted(scores)
    assert [handtype(x) for x in scores] == list(HAND_TYPES)


@pytest.mark.parametrize("better, worse", [
    ("6s 5d 4c 3h 2c", "5s 4d 3c 2h Ac"),          # a wheel is the lowest straight
    ("As Ad Kc 3h 2c", "As Ad Qc Jh Tc"),          # pair kickers
    ("Ks Kd 2c 2h Ac", "Ks Kd 2c 2h Qc"),          # two pair kicker
    ("Ks Kd 3c 3h 2c 2d", "Ks Kd 3c 3h"),          # a third pair is a kicker
    ("As Ad Ac Kh Kc Kd", "As Ad Ac Qh Qc Qd"),    # two trips: full house with the second
    ("As Ad", "As Kd"),                            # fewer than 5 cards
    ("As Kd", "As"),
    ("2c", ""),
])
def test_comparisons(better, worse):
    assert s(better) > s(worse)


def test_ties_split():
    assert s("As Kd Qc Jh 9c") == s("Ad Kc Qh Js 9d")
    assert s("As Ks Qs Js Ts 2c") == s("As Ks Qs Js Ts 3d")  # the board plays


def test_two_flushes_and_a_hidden_straight_flush():
    # eval7's failure case: two suits with 5+ cards each
    spades = "As Ks Qs Js 9s"
    hearts = "9h 8h 7h 6h 5h"
    assert handtype(s(spades + " " + hearts)) == "Straight Flush"
    assert s(spades + " " + hearts) == s(hearts)
    assert s("As Ks Qs Js 9s 8h 7h 6h 4h 2h") == s("As Ks Qs Js 9s")


def test_whole_deck():
    assert handtype(score(eval52.CARDS)) == "Straight Flush"
    assert score(eval52.CARDS) == s("As Ks Qs Js Ts")


def test_ints_and_strings_agree():
    rng = random.Random(3)
    for _ in range(2000):
        h = rng.sample(range(52), rng.randint(0, 20))
        assert score_ints(h) == score([card_str(c) for c in h])


def test_card_ints():
    assert card("2c") == 0 and card("2s") == 3 and card("As") == 51
    assert [card(card_str(i)) for i in range(52)] == list(range(52))
    assert eval52.CARDS[card("Td")] == "Td"


@pytest.mark.parametrize("bad", [["As", "Xx"], ["As", "as"], ["As", None], ["As", 5], ["As", "As"], "AsKd"])
def test_bad_cards(bad):
    with pytest.raises(ValueError):
        score(bad)


@pytest.mark.parametrize("bad", [[51, 52], [-1], [3, 3], [True], [1.0], ["As"]])
def test_bad_card_ints(bad):
    with pytest.raises(ValueError):
        score_ints(bad)


@pytest.mark.parametrize("bad", [-1, (8 << 20) + (1 << 20), 1.5, "1", True])
def test_bad_scores(bad):
    with pytest.raises(ValueError):
        handtype(bad)


def test_bad_card_names():
    for f, x in ((card, "1c"), (card, 3), (card_str, 52), (card_str, "As")):
        with pytest.raises(ValueError):
            f(x)


def test_numpy_integers():
    np = pytest.importorskip("numpy")
    from eval52.batch import score_batch
    row = np.array([0, 4, 8, 12, 16, 51])
    got = score_batch(row[None, :])[0]
    assert handtype(got) == "Straight Flush"
    assert score_ints(row) == score_ints(row.tolist()) == got
    assert card_str(np.int64(51)) == "As"


def test_batch():
    np = pytest.importorskip("numpy")
    from eval52.batch import score_batch
    rng = np.random.default_rng(5)
    for n in (0, 1, 4, 5, 7, 10, 16, 33, 52):
        hands = np.argsort(rng.random((500, 52)), axis=1)[:, :n]
        arr = np.concatenate([hands, np.full((500, 2), -1)], axis=1)
        rng.permuted(arr, axis=1, out=arr)  # -1 anywhere in the row
        assert score_batch(arr).tolist() == [score_ints(h.tolist()) for h in hands]
    for bad in (np.array([[0, 0]]), np.array([[52]]), np.array([[-2]]), np.array([0, 1]), np.array([[0.0, 1.0]])):
        with pytest.raises(ValueError):
            score_batch(bad)
