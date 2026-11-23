"""
Bookmaker benchmark extractors and implied probability calculators.

Odds are strictly an external benchmark and must NEVER be used as model features.
Implied probabilities are derived via proportional normalisation:
    q_i = (1 / o_i) / sum_j(1 / o_j)
where o_i are decimal odds for Home, Draw, Away.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence
import numpy as np
import pandas as pd

CORE_PATH = Path("data/interim/matches_core.parquet")
ODDS_PATH = Path("data/interim/odds.parquet")

BOOKMAKER_COLUMNS: dict[str, tuple[str, str, str]] = {
    "Bet365": ("B365H", "B365D", "B365A"),
    "Pinnacle": ("PSH", "PSD", "PSA"),
    "Betbrain_Avg": ("BbAvH", "BbAvD", "BbAvA"),
    "Market_Avg": ("AvgH", "AvgD", "AvgA"),
    "Market_Avg_Closing": ("AvgCH", "AvgCD", "AvgCA"),
    "Bet365_Closing": ("B365CH", "B365CD", "B365CA"),
}

PARTIAL_ALLOWED_BOOKMAKERS: frozenset[str] = frozenset({
    "Pinnacle",
    "Market_Avg",
    "Market_Avg_Closing",
    "Bet365_Closing",
    "Betbrain_Avg",
})

SEASONS_FROM_2019_20_BOOKMAKERS: frozenset[str] = frozenset({
    "Market_Avg",
    "Market_Avg_Closing",
    "Bet365_Closing",
})


def load_benchmark_data(
    odds_path: str | Path = ODDS_PATH,
    core_path: str | Path = CORE_PATH,
) -> pd.DataFrame:
    """
    Load and join core match identifiers with odds lines on match_id.
    """
    odds_p = Path(odds_path)
    core_p = Path(core_path)

    if not odds_p.exists():
        raise FileNotFoundError(f"Odds file not found at {odds_p}")
    if not core_p.exists():
        raise FileNotFoundError(f"Matches core file not found at {core_p}")

    odds_df = pd.read_parquet(odds_p)
    core_df = pd.read_parquet(core_p)[["match_id", "season", "Date", "HomeTeam", "AwayTeam", "FTR"]]

    return core_df.merge(odds_df, on="match_id")


def compute_implied_probabilities(
    odds_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute proportionally normalised probabilities from decimal odds of shape (n, 3).
    
    Returns:
    - probs: (n, 3) probabilities summing to 1.0 per row
    - overround: (n,) raw overround sum(1 / o_i)
    
    Raises:
    - ValueError if odds contain NaN, <= 0, or overround is outside realistic bounds [0.95, 1.35].
    """
    arr = np.asarray(odds_arr, dtype=np.float64)

    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Odds array must have shape (n, 3), got {arr.shape}")

    if np.isnan(arr).any():
        raise ValueError("Odds array contains NaN values; cannot compute implied probabilities.")

    if (arr <= 0.0).any():
        raise ValueError("Decimal odds must be strictly positive (> 0.0).")

    inv = 1.0 / arr
    overround = np.sum(inv, axis=1)

    # Overround sanity check (typical EPL overround is 1.01 to 1.15)
    if (overround < 0.95).any() or (overround > 1.35).any():
        bad_idx = np.where((overround < 0.95) | (overround > 1.35))[0]
        raise ValueError(
            f"Overround out of realistic bounds [0.95, 1.35] at indices {bad_idx[:5]}: {overround[bad_idx[:5]]}"
        )

    probs = inv / overround[:, None]
    return probs, overround


def get_bookmaker_benchmark(
    bookmaker: str,
    seasons: Sequence[str] | None = None,
    df: pd.DataFrame | None = None,
    allow_missing: bool | None = None,
) -> pd.DataFrame:
    """
    Extract benchmark predictions for a bookmaker ('Bet365', 'Pinnacle', 'Betbrain_Avg',
    'Market_Avg', 'Market_Avg_Closing', or 'Bet365_Closing').
    
    Returns a predictions table with columns:
    ['season', 'match_id', 'model', 'kernel', 'pH', 'pD', 'pA', 'overround']
    
    Rules:
    - Zero or negative odds in any present (non-NaN) entry always raise ValueError for
      every bookmaker.
    - Bet365 pre-match ('Bet365') is always strict: any missing, zero, or negative row raises
      ValueError even if `allow_missing=True` is passed.
    - When `allow_missing=True` for a bookmaker in `PARTIAL_ALLOWED_BOOKMAKERS`, rows where
      any of the three odds is missing (NaN) are dropped so downstream comparisons can use
      the intersection of covered matches. When `allow_missing` is False or None (default),
      any missing row raises ValueError.
    """
    if bookmaker not in BOOKMAKER_COLUMNS:
        raise ValueError(f"Unknown bookmaker '{bookmaker}'. Available: {list(BOOKMAKER_COLUMNS.keys())}")

    if df is None:
        df = load_benchmark_data()

    sub_df = df.copy()
    if seasons is not None:
        sub_df = sub_df[sub_df["season"].isin(seasons)].copy()

    h_col, d_col, a_col = BOOKMAKER_COLUMNS[bookmaker]
    for col in (h_col, d_col, a_col):
        if col not in sub_df.columns:
            raise ValueError(f"Bookmaker '{bookmaker}' requires column '{col}', which is missing from dataframe.")

    odds_slice = sub_df[[h_col, d_col, a_col]]

    # Zero or negative odds in any present value are always a loud error for every bookmaker
    non_null_vals = odds_slice.to_numpy(dtype=np.float64)
    present_nonpos = (~np.isnan(non_null_vals)) & (non_null_vals <= 0.0)
    if present_nonpos.any():
        bad_rows = np.any(present_nonpos, axis=1)
        sample_bad = sub_df.loc[bad_rows, ["match_id", "season"]].head(3).to_dict("records")
        raise ValueError(
            f"Bookmaker '{bookmaker}' has zero or negative decimal odds in present rows "
            f"(decimal odds must be strictly positive > 0.0). Sample: {sample_bad}"
        )

    tolerate_missing = bool(allow_missing) and (bookmaker in PARTIAL_ALLOWED_BOOKMAKERS)

    # Check for missing odds in requested slice
    missing_mask = odds_slice.isna().any(axis=1)
    if missing_mask.any():
        if not tolerate_missing:
            n_missing = int(missing_mask.sum())
            sample_missing = sub_df.loc[missing_mask, ["match_id", "season"]].head(3).to_dict("records")
            raise ValueError(
                f"Bookmaker '{bookmaker}' has {n_missing} missing odds rows in requested seasons. Sample: {sample_missing}"
            )
        sub_df = sub_df.loc[~missing_mask].copy()

    if len(sub_df) == 0:
        return pd.DataFrame(
            columns=["season", "match_id", "model", "kernel", "pH", "pD", "pA", "overround"]
        )

    odds_matrix = sub_df[[h_col, d_col, a_col]].values
    probs, overround = compute_implied_probabilities(odds_matrix)

    model_name = bookmaker.lower()
    res = pd.DataFrame({
        "season": sub_df["season"].values,
        "match_id": sub_df["match_id"].values,
        "model": model_name,
        "kernel": "market",
        "pH": probs[:, 0],
        "pD": probs[:, 1],
        "pA": probs[:, 2],
        "overround": overround,
    })

    return res


def compute_overround_report(
    df: pd.DataFrame | None = None,
    seasons: Sequence[str] | None = None,
    bookmakers: Sequence[str] | None = None,
) -> pd.DataFrame:
    """
    Compute the overround statistics (mean, min, max, coverage) per season for each bookmaker.
    Defaults to the 3 development-season bookmakers ('Bet365', 'Pinnacle', 'Betbrain_Avg')
    when `bookmakers` is not specified.
    """
    if df is None:
        df = load_benchmark_data()

    if seasons is None:
        target_seasons = sorted(df["season"].unique())
    else:
        target_seasons = sorted(list(seasons))

    if bookmakers is None:
        bm_keys = ("Bet365", "Pinnacle", "Betbrain_Avg")
    else:
        bm_keys = tuple(bookmakers)

    records: list[dict[str, Any]] = []

    for s in target_seasons:
        sdf = df[df["season"] == s]
        for b_name in bm_keys:
            h, d, a = BOOKMAKER_COLUMNS[b_name]
            valid = sdf[[h, d, a]].dropna()
            n_valid = len(valid)
            if n_valid > 0:
                inv = 1.0 / valid.values
                ovr = np.sum(inv, axis=1)
                records.append({
                    "season": s,
                    "bookmaker": b_name,
                    "n_matches": n_valid,
                    "pct_coverage": round((n_valid / len(sdf)) * 100.0, 2),
                    "mean_overround": float(np.mean(ovr)),
                    "min_overround": float(np.min(ovr)),
                    "max_overround": float(np.max(ovr)),
                })
            else:
                records.append({
                    "season": s,
                    "bookmaker": b_name,
                    "n_matches": 0,
                    "pct_coverage": 0.0,
                    "mean_overround": np.nan,
                    "min_overround": np.nan,
                    "max_overround": np.nan,
                })

    return pd.DataFrame(records)
