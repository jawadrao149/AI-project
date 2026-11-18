"""
Naive and historical reference baselines for EPL match outcome prediction.

Baselines:
- uniform: Equal probability (1/3, 1/3, 1/3) across all classes.
- expanding_class_frequency: Historical H/D/A outcome frequencies strictly before the target season.
- always_home: Fixed high home probability (0.98, 0.01, 0.01) as a deliberately poor anchor.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence
import numpy as np
import pandas as pd

CORE_PATH = Path("data/interim/matches_core.parquet")


def predict_uniform(
    matches_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Uniform baseline: Assigns (1/3, 1/3, 1/3) to all matches.
    """
    n = len(matches_df)
    return pd.DataFrame({
        "season": matches_df["season"].values,
        "match_id": matches_df["match_id"].values,
        "model": "uniform",
        "kernel": "none",
        "pH": np.full(n, 1.0 / 3.0),
        "pD": np.full(n, 1.0 / 3.0),
        "pA": np.full(n, 1.0 / 3.0),
    })


def predict_always_home(
    matches_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Always home baseline: Assigns (0.98, 0.01, 0.01) to all matches.
    """
    n = len(matches_df)
    return pd.DataFrame({
        "season": matches_df["season"].values,
        "match_id": matches_df["match_id"].values,
        "model": "always_home",
        "kernel": "none",
        "pH": np.full(n, 0.98),
        "pD": np.full(n, 0.01),
        "pA": np.full(n, 0.01),
    })


def predict_expanding_class_frequency(
    target_matches_df: pd.DataFrame,
    history_matches_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Expanding class frequency baseline.
    
    For each target season s:
    Frequencies [pH, pD, pA] are computed ONLY from matches with Date strictly
    earlier than the first match of season s.
    
    Hard rule: Strictly zero in-season or future leakage.
    """
    if history_matches_df is None:
        if not CORE_PATH.exists():
            raise FileNotFoundError(f"Matches core file not found at {CORE_PATH}")
        history_matches_df = pd.read_parquet(CORE_PATH)

    rows: list[dict[str, Any]] = []

    for s, sdf in target_matches_df.groupby("season", sort=False):
        first_date = sdf["Date"].min()
        prior_matches = history_matches_df[history_matches_df["Date"] < first_date]

        if len(prior_matches) == 0:
            raise ValueError(
                f"No prior matches strictly before season '{s}' (first date {first_date}) to compute class frequency."
            )

        counts = prior_matches["FTR"].value_counts()
        total_prior = len(prior_matches)

        pH = float(counts.get("H", 0) / total_prior)
        pD = float(counts.get("D", 0) / total_prior)
        pA = float(counts.get("A", 0) / total_prior)

        # Ensure exact sum to 1.0
        prob_sum = pH + pD + pA
        pH /= prob_sum
        pD /= prob_sum
        pA /= prob_sum

        for _, m_row in sdf.iterrows():
            rows.append({
                "season": s,
                "match_id": m_row["match_id"],
                "model": "expanding_class_frequency",
                "kernel": "expanding",
                "pH": pH,
                "pD": pD,
                "pA": pA,
            })

    return pd.DataFrame(rows)
