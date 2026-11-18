"""
Evaluation metrics for 3-class probabilistic match outcome forecasts [Home, Draw, Away].

Metrics implemented:
- log_loss: Mean negative log-likelihood of the true outcome (probabilities clipped to [1e-15, 1.0]).
- brier_score: Multi-class Brier score sum over 3 classes of (p - one_hot)^2.
- ranked_probability_score (rps): Ranked Probability Score with ordering [H, D, A].
- accuracy: Proportion of matches where argmax(P) matches the true label.
- macro_f1: Macro-averaged F1 score across all 3 classes (0.0 for never-predicted classes).
"""
from __future__ import annotations

from typing import Any, Sequence
import numpy as np
import pandas as pd

LABEL_MAP: dict[str, int] = {"H": 0, "D": 1, "A": 2}
INV_LABEL_MAP: dict[int, str] = {0: "H", 1: "D", 2: "A"}


def validate_predictions_and_labels(
    P: Any,
    y: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Validate input probabilities P and true labels y.
    
    Requirements:
    - P has shape (n, 3)
    - P contains no NaN or Inf
    - Rows of P sum to 1.0 within 1e-6
    - Elements of P are within [0, 1]
    - y has length n and elements in {'H', 'D', 'A'} (or {0, 1, 2})
    
    Returns:
    - P: np.ndarray of shape (n, 3), float64, re-normalized exactly to 1.0
    - y_indices: np.ndarray of shape (n,), int64 in {0, 1, 2}
    """
    P_arr = np.asarray(P, dtype=np.float64)

    if P_arr.ndim != 2 or P_arr.shape[1] != 3:
        raise ValueError(f"Probabilities P must have shape (n, 3), got shape {P_arr.shape}")

    if np.isnan(P_arr).any() or np.isinf(P_arr).any():
        raise ValueError("Probabilities P must not contain NaN or Inf values")

    # Check boundaries with a tiny tolerance for floating-point representation
    if (P_arr < -1e-6).any() or (P_arr > 1.0 + 1e-6).any():
        raise ValueError("Probabilities P must be strictly in [0, 1]")

    # Check row sums
    row_sums = P_arr.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-6):
        raise ValueError("Each row of P must sum to 1.0 within 1e-6")

    # Re-normalize to avoid minor floating point drift
    P_clean = np.clip(P_arr, 0.0, 1.0)
    P_clean = P_clean / P_clean.sum(axis=1, keepdims=True)

    # Validate labels
    if hasattr(y, "tolist"):
        y_list = y.tolist()
    elif isinstance(y, (Sequence, np.ndarray)):
        y_list = list(y)
    else:
        y_list = list(np.asarray(y))

    if len(y_list) != len(P_clean):
        raise ValueError(f"Length mismatch: P has {len(P_clean)} rows, y has {len(y_list)} elements")

    y_indices = np.empty(len(y_list), dtype=np.int64)
    for i, val in enumerate(y_list):
        if isinstance(val, (int, np.integer)) and val in (0, 1, 2):
            y_indices[i] = int(val)
        elif isinstance(val, str) and val in LABEL_MAP:
            y_indices[i] = LABEL_MAP[val]
        else:
            raise ValueError(f"Invalid label at index {i}: '{val}'. Must be in {{'H', 'D', 'A'}} or {{0, 1, 2}}")

    return P_clean, y_indices


def log_loss(
    P: Any,
    y: Any,
    per_match: bool = False,
) -> float | np.ndarray:
    """
    Log loss (cross-entropy) over [H, D, A].
    Probabilities are clipped to [1e-15, 1.0].
    """
    P_clean, y_idx = validate_predictions_and_labels(P, y)
    P_clipped = np.clip(P_clean, 1e-15, 1.0)

    # Probability assigned to the true class
    true_class_probs = P_clipped[np.arange(len(y_idx)), y_idx]
    losses = -np.log(true_class_probs)

    if per_match:
        return losses
    return float(np.mean(losses))


def brier_score(
    P: Any,
    y: Any,
    per_match: bool = False,
) -> float | np.ndarray:
    """
    Multi-class Brier score: sum_{j=1}^3 (p_j - o_j)^2.
    """
    P_clean, y_idx = validate_predictions_and_labels(P, y)
    one_hot = np.zeros_like(P_clean)
    one_hot[np.arange(len(y_idx)), y_idx] = 1.0

    losses = np.sum((P_clean - one_hot) ** 2, axis=1)

    if per_match:
        return losses
    return float(np.mean(losses))


def ranked_probability_score(
    P: Any,
    y: Any,
    per_match: bool = False,
) -> float | np.ndarray:
    """
    Ranked Probability Score (RPS) for 3 ordered classes [Home, Draw, Away].
    
    Formula per match:
      0.5 * ((p_H - o_H)^2 + ((p_H + p_D) - (o_H + o_D))^2)
    where o is the one-hot outcome vector.
    """
    P_clean, y_idx = validate_predictions_and_labels(P, y)
    one_hot = np.zeros_like(P_clean)
    one_hot[np.arange(len(y_idx)), y_idx] = 1.0

    p_H = P_clean[:, 0]
    p_D = P_clean[:, 1]
    o_H = one_hot[:, 0]
    o_D = one_hot[:, 1]

    diff1 = p_H - o_H
    diff2 = (p_H + p_D) - (o_H + o_D)

    losses = 0.5 * (diff1**2 + diff2**2)

    if per_match:
        return losses
    return float(np.mean(losses))


# Alias
rps = ranked_probability_score


def accuracy(
    P: Any,
    y: Any,
    per_match: bool = False,
) -> float | np.ndarray:
    """
    Accuracy: fraction of matches where argmax(P) matches the true outcome.
    """
    P_clean, y_idx = validate_predictions_and_labels(P, y)
    preds = np.argmax(P_clean, axis=1)
    correct = (preds == y_idx).astype(np.float64)

    if per_match:
        return correct
    return float(np.mean(correct))


def macro_f1(
    P: Any,
    y: Any,
) -> float:
    """
    Macro-averaged F1 score over the 3 classes [Home, Draw, Away].
    Assigns 0.0 F1 for any class that is never predicted or has 0 true instances.
    """
    P_clean, y_idx = validate_predictions_and_labels(P, y)
    preds = np.argmax(P_clean, axis=1)

    f1_list: list[float] = []
    for c in range(3):
        tp = np.sum((y_idx == c) & (preds == c))
        fp = np.sum((y_idx != c) & (preds == c))
        fn = np.sum((y_idx == c) & (preds != c))

        denom = 2 * tp + fp + fn
        if denom == 0:
            f1_list.append(0.0)
        else:
            f1_list.append(float((2.0 * tp) / denom))

    return float(np.mean(f1_list))


def evaluate_predictions(
    P: Any,
    y: Any,
) -> dict[str, float]:
    """
    Compute all evaluation metrics for predicted probabilities P and labels y.
    
    Returns a dictionary:
    - log_loss
    - brier
    - rps
    - accuracy
    - macro_f1
    """
    return {
        "log_loss": float(log_loss(P, y)),
        "brier": float(brier_score(P, y)),
        "rps": float(ranked_probability_score(P, y)),
        "accuracy": float(accuracy(P, y)),
        "macro_f1": float(macro_f1(P, y)),
    }
