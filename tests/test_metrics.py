import pytest

from src.training.metrics import accuracy, macro_f1, summarize, to_markdown


def test_accuracy():
    assert accuracy([0, 1, 2, 2], [0, 1, 1, 2]) == 0.75


def test_macro_f1_perfect():
    assert macro_f1([0, 1, 2], [0, 1, 2]) == 1.0


def test_macro_f1_matches_hand_calculation():
    # class 0: tp=1 fp=0 fn=1 -> 2/3 ; class 1: tp=2 fp=1 fn=0 -> 0.8
    y_true, y_pred = [0, 0, 1, 1], [0, 1, 1, 1]
    assert macro_f1(y_true, y_pred) == pytest.approx((2 / 3 + 0.8) / 2)


def test_macro_f1_matches_sklearn_if_available():
    sk = pytest.importorskip("sklearn.metrics")
    y_true = [0, 1, 2, 2, 1, 0, 3]
    y_pred = [0, 2, 2, 1, 1, 0, 0]
    assert macro_f1(y_true, y_pred) == pytest.approx(sk.f1_score(y_true, y_pred, average="macro"))


def test_markdown_has_gap_row():
    pv = summarize([0, 1], [0, 1])
    pd = summarize([0, 1], [0, 0])
    md = to_markdown({"plantvillage_test": pv, "plantdoc": pd})
    assert "plantdoc" in md and "gap" in md
