"""
Abstract base interface and validation utilities for EPL match outcome models.

Hard temporal and feature constraints for Phase 4a statistical models:
- Input data comes strictly from slices of `data/interim/matches_core.parquet` (never `features.parquet` or `odds.parquet`).
- A model may only use results of matches strictly earlier than the first match it is asked to predict,
  plus the identity (teams and dates) of the matches it predicts.
- `predict_proba` must never read `FTHG`, `FTAG`, or `FTR` of the matches it predicts, except where
  explicitly allowed for Elo's sequential date-grouped updating of strictly earlier dates.
- Outputs are probabilities of shape (n, 3) in order [pH, pD, pA] summing to 1.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any
import numpy as np
import pandas as pd


def validate_predicted_probabilities(
    probs: Any,
    n_expected: int | None = None,
) -> np.ndarray:
    """
    Validate that predicted probabilities have shape (n, 3), contain no NaN or Inf,
    lie in [0, 1], and sum to 1 along each row (simplex constraint).

    Returns a float64 array of shape (n, 3) normalized to sum to 1.0.
    """
    arr = np.asarray(probs, dtype=np.float64)

    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Predicted probabilities must have shape (n, 3), got {arr.shape}")

    if n_expected is not None and arr.shape[0] != n_expected:
        raise ValueError(f"Expected {n_expected} prediction rows, got {arr.shape[0]}")

    if np.isnan(arr).any() or np.isinf(arr).any():
        raise ValueError("Predicted probabilities contain NaN or Inf values")

    if (arr < -1e-6).any() or (arr > 1.0 + 1e-6).any():
        raise ValueError("Predicted probabilities must lie within [0, 1]")

    row_sums = arr.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-6):
        bad_idx = np.where(~np.isclose(row_sums, 1.0, atol=1e-6))[0]
        raise ValueError(
            f"Predicted probability rows must sum to 1.0 within 1e-6; failed at {len(bad_idx)} rows "
            f"(sample sum: {row_sums[bad_idx[0]]})"
        )

    cleaned = np.clip(arr, 0.0, 1.0)
    cleaned = cleaned / cleaned.sum(axis=1, keepdims=True)
    return cleaned


class MatchModel(ABC):
    """
    Abstract base class for EPL match outcome prediction models.
    """

    name: str

    @abstractmethod
    def fit(
        self,
        train_matches: pd.DataFrame,
        sample_weight: np.ndarray | None = None,
    ) -> MatchModel:
        """
        Fit the model on historical training matches.

        Parameters
        ----------
        train_matches : pd.DataFrame
            Slice of matches_core.parquet strictly earlier than target matches.
        sample_weight : np.ndarray | None, optional
            Non-negative per-match weights of length len(train_matches).

        Returns
        -------
        self : MatchModel
        """

    @abstractmethod
    def predict_proba(self, matches: pd.DataFrame) -> np.ndarray:
        """
        Predict [pH, pD, pA] outcome probabilities for each match in `matches`.

        Parameters
        ----------
        matches : pd.DataFrame
            Slice of matches_core.parquet to predict.

        Returns
        -------
        probs : np.ndarray
            Array of shape (len(matches), 3) with columns [pH, pD, pA] summing to 1.
        """
