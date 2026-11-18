"""
Tests for evaluation metrics and input validation using hand-computed reference values.
"""
import numpy as np
import pytest

from src.evaluation.metrics import (
    accuracy,
    brier_score,
    evaluate_predictions,
    log_loss,
    macro_f1,
    ranked_probability_score,
    rps,
    validate_predictions_and_labels,
)


def test_uniform_predictions():
    """
    Uniform P = (1/3, 1/3, 1/3):
    - log loss = ln 3 = 1.098612... for any outcome
    - Brier = 2/3 for any outcome
    - RPS = 5/18 for outcome H or A, and 1/9 for outcome D
    """
    P_uniform = np.array([[1 / 3, 1 / 3, 1 / 3]])

    # Outcome H
    assert np.isclose(log_loss(P_uniform, ["H"]), np.log(3), atol=1e-5)
    assert np.isclose(brier_score(P_uniform, ["H"]), 2 / 3, atol=1e-5)
    assert np.isclose(rps(P_uniform, ["H"]), 5 / 18, atol=1e-5)

    # Outcome A
    assert np.isclose(log_loss(P_uniform, ["A"]), np.log(3), atol=1e-5)
    assert np.isclose(brier_score(P_uniform, ["A"]), 2 / 3, atol=1e-5)
    assert np.isclose(rps(P_uniform, ["A"]), 5 / 18, atol=1e-5)

    # Outcome D
    assert np.isclose(log_loss(P_uniform, ["D"]), np.log(3), atol=1e-5)
    assert np.isclose(brier_score(P_uniform, ["D"]), 2 / 3, atol=1e-5)
    assert np.isclose(rps(P_uniform, ["D"]), 1 / 9, atol=1e-5)

    # Multi-match batch with all 3 outcomes
    P_batch = np.array([
        [1 / 3, 1 / 3, 1 / 3],
        [1 / 3, 1 / 3, 1 / 3],
        [1 / 3, 1 / 3, 1 / 3],
    ])
    y_batch = ["H", "D", "A"]

    assert np.isclose(log_loss(P_batch, y_batch), np.log(3))
    assert np.isclose(brier_score(P_batch, y_batch), 2 / 3)
    # Expected mean RPS: (5/18 + 2/18 + 5/18) / 3 = 12/54 = 2/9
    assert np.isclose(rps(P_batch, y_batch), 2 / 9)


def test_perfect_one_hot_predictions():
    """
    Perfect one-hot predictions give log loss near 0, Brier 0, RPS 0, accuracy 1, macro-F1 1.
    """
    P_perfect = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    y_perfect = ["H", "D", "A"]

    assert log_loss(P_perfect, y_perfect) < 1e-12
    assert np.isclose(brier_score(P_perfect, y_perfect), 0.0)
    assert np.isclose(rps(P_perfect, y_perfect), 0.0)
    assert np.isclose(accuracy(P_perfect, y_perfect), 1.0)
    assert np.isclose(macro_f1(P_perfect, y_perfect), 1.0)

    summary = evaluate_predictions(P_perfect, y_perfect)
    assert summary["accuracy"] == 1.0
    assert summary["brier"] == 0.0
    assert summary["rps"] == 0.0


def test_rps_ordering_vs_brier():
    """
    An ordering test: for true outcome A, the prediction (1, 0, 0) must have a strictly
    larger RPS than (0, 1, 0), while their Brier scores must be equal.
    """
    P_home = np.array([[1.0, 0.0, 0.0]])
    P_draw = np.array([[0.0, 1.0, 0.0]])
    y_away = ["A"]

    brier_home = brier_score(P_home, y_away)
    brier_draw = brier_score(P_draw, y_away)
    rps_home = rps(P_home, y_away)
    rps_draw = rps(P_draw, y_away)

    # Both have Brier score = (1-0)^2 + (0-0)^2 + (0-1)^2 = 2.0
    assert np.isclose(brier_home, 2.0)
    assert np.isclose(brier_draw, 2.0)
    assert np.isclose(brier_home, brier_draw)

    # RPS penalizes predicting H when outcome is A more than predicting D:
    # rps_home = 0.5 * ((1 - 0)^2 + (1 - 0)^2) = 1.0
    # rps_draw = 0.5 * ((0 - 0)^2 + (1 - 0)^2) = 0.5
    assert np.isclose(rps_home, 1.0)
    assert np.isclose(rps_draw, 0.5)
    assert rps_home > rps_draw


def test_per_match_returns_array():
    """
    Verify per_match=True returns 1D array of expected values.
    """
    P = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ])
    y = ["H", "A"]

    ll = log_loss(P, y, per_match=True)
    assert isinstance(ll, np.ndarray)
    assert len(ll) == 2
    assert ll[0] < 1e-12
    assert ll[1] > 30.0  # clipped log loss of 0 prob

    bs = brier_score(P, y, per_match=True)
    assert isinstance(bs, np.ndarray)
    assert np.isclose(bs[0], 0.0)
    assert np.isclose(bs[1], 2.0)

    r = rps(P, y, per_match=True)
    assert isinstance(r, np.ndarray)
    assert np.isclose(r[0], 0.0)
    assert np.isclose(r[1], 0.5)


def test_input_validation_errors():
    """
    Input validation raises errors for rows that do not sum to 1, wrong shape, NaN, and out of bounds.
    """
    # 1. Wrong shape
    with pytest.raises(ValueError, match="must have shape"):
        validate_predictions_and_labels(np.array([[0.5, 0.5]]), ["H"])

    with pytest.raises(ValueError, match="must have shape"):
        validate_predictions_and_labels(np.array([0.3, 0.3, 0.4]), ["H"])

    with pytest.raises(ValueError, match="must have shape"):
        validate_predictions_and_labels(np.array([[0.2, 0.2, 0.3, 0.3]]), ["H"])

    # 2. Rows do not sum to 1
    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_predictions_and_labels(np.array([[0.5, 0.5, 0.5]]), ["H"])

    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_predictions_and_labels(np.array([[0.1, 0.1, 0.1]]), ["H"])

    # 3. Contains NaN or Inf
    with pytest.raises(ValueError, match="NaN or Inf"):
        validate_predictions_and_labels(np.array([[np.nan, 0.5, 0.5]]), ["H"])

    with pytest.raises(ValueError, match="NaN or Inf"):
        validate_predictions_and_labels(np.array([[np.inf, 0.0, 0.0]]), ["H"])

    # 4. Out of bounds probabilities
    with pytest.raises(ValueError, match="strictly in"):
        validate_predictions_and_labels(np.array([[-0.2, 0.6, 0.6]]), ["H"])

    with pytest.raises(ValueError, match="strictly in"):
        validate_predictions_and_labels(np.array([[1.5, -0.2, -0.3]]), ["H"])

    # 5. Label length mismatch
    with pytest.raises(ValueError, match="Length mismatch"):
        validate_predictions_and_labels(np.array([[0.3, 0.4, 0.3]]), ["H", "D"])

    # 6. Invalid label value
    with pytest.raises(ValueError, match="Invalid label"):
        validate_predictions_and_labels(np.array([[0.3, 0.4, 0.3]]), ["X"])
