import math

import pytest

from wilddoc.metrics import (
    _normalize_text,
    exact_match,
    f1_score,
    compute_em,
    compute_f1,
)


def test_normalize_text_basic():
    assert _normalize_text("  Hello  World  ") == "hello world"
    assert _normalize_text("HELLO") == "hello"
    assert _normalize_text("a   b   c") == "a b c"


@pytest.mark.parametrize(
    "pred,gold,expected",
    [
        ("Answer", "answer", 1.0),
        (" Answer  ", "answer", 1.0),
        ("New   York", "new york", 1.0),
        ("three", "three ", 1.0),
        ("three", "four", 0.0),
    ],
)
def test_exact_match(pred, gold, expected):
    assert exact_match(pred, gold) == expected


@pytest.mark.parametrize(
    "pred,gold,expected",
    [
        ("answer", "answer", 1.0),
        ("new york", "new york", 1.0),
        ("New   York", "new york", 1.0),
        ("a b c", "a b c d", 0.8571428571428571),
        ("", "", 1.0),
        ("", "nonempty", 0.0),
        ("nonempty", "", 0.0),
        ("a b", "c d", 0.0),
    ],
)
def test_f1_score(pred, gold, expected):
    score = f1_score(pred, gold)
    assert math.isclose(score, expected, rel_tol=1e-6)


def test_compute_em_dataset_level():
    preds = ["Answer", "New York", "three", "wrong"]
    refs = ["answer", "new york", "three", "right"]
    em = compute_em(preds, refs)
    # 3 matches out of 4
    assert math.isclose(em, 3.0 / 4.0, rel_tol=1e-6)


def test_compute_f1_dataset_level():
    preds = ["a b c", "new york", "wrong"]
    refs = ["a b c d", "new york", "right"]
    f1 = compute_f1(preds, refs)

    # Expected:
    # 1) "a b c" vs "a b c d" => precision=3/3, recall=3/4, f1≈0.8571
    # 2) perfect match => 1.0
    # 3) no overlap => 0.0
    expected = (0.8571428571428571 + 1.0 + 0.0) / 3.0
    assert math.isclose(f1, expected, rel_tol=1e-6)


def test_compute_em_f1_empty_lists():
    assert compute_em([], []) == 0.0
    assert compute_f1([], []) == 0.0


def test_compute_em_f1_length_mismatch():
    with pytest.raises(ValueError):
        compute_em(["a"], [])
    with pytest.raises(ValueError):
        compute_f1(["a"], [])

