"""
Walk-forward evaluation helpers, predictions validator, selection guard, and paired bootstrap CI.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence
import numpy as np
import pandas as pd
import yaml

from src.config.splits import assert_selection_allowed
from src.evaluation.metrics import evaluate_predictions

CORE_PATH = Path("data/interim/matches_core.parquet")
SEED_PATH = Path("configs/seed.yaml")


def load_seed(seed_path: str | Path = SEED_PATH) -> int:
    """Load canonical project seed from configs."""
    p = Path(seed_path)
    if not p.exists():
        return 42
    with open(p, "r", encoding="utf-8") as f:
        conf = yaml.safe_load(f)
    return int(conf.get("seed", 42))


def train_indices(
    df: pd.DataFrame,
    target_season: str,
    window_seasons: int | None = None,
) -> np.ndarray:
    """
    Return the integer row indices of matches in seasons before the target season
    (optionally restricted to the last `window_seasons` seasons).
    
    Hard rule: Asserts that every returned row has Date strictly earlier than
    the first Date of the target season.
    """
    if target_season not in df["season"].values:
        raise ValueError(f"Target season '{target_season}' not found in dataframe.")

    # Distinct seasons sorted chronologically
    all_seasons = sorted(df["season"].unique())
    target_idx = all_seasons.index(target_season)

    if target_idx == 0:
        raise ValueError(f"Target season '{target_season}' is the first season; no prior seasons exist.")

    candidate_seasons = all_seasons[:target_idx]

    if window_seasons is not None:
        if window_seasons <= 0:
            raise ValueError(f"window_seasons must be positive, got {window_seasons}")
        candidate_seasons = candidate_seasons[-window_seasons:]

    first_target_date = df[df["season"] == target_season]["Date"].min()

    # Find candidate rows
    mask = df["season"].isin(candidate_seasons)
    selected_indices = np.where(mask)[0]

    if len(selected_indices) == 0:
        raise ValueError(f"No matches found in candidate train seasons {candidate_seasons}")

    # Anti-leakage guard assertion
    selected_dates = df.iloc[selected_indices]["Date"]
    leakage_mask = selected_dates >= first_target_date
    if leakage_mask.any():
        n_leaks = int(leakage_mask.sum())
        sample_leaks = df.iloc[selected_indices[leakage_mask.values]][["match_id", "Date", "season"]].head(3)
        raise AssertionError(
            f"Temporal leakage detected! {n_leaks} training matches have Date >= first target season Date "
            f"({first_target_date}). Sample: {sample_leaks.to_dict('records')}"
        )

    return selected_indices


def validate_predictions(
    predictions_df: pd.DataFrame,
    matches_core: pd.DataFrame | None = None,
) -> None:
    """
    Validate a predictions table.
    
    Requirements:
    - Required columns: ['season', 'match_id', 'model', 'kernel', 'pH', 'pD', 'pA']
    - Probabilities sum to 1.0 within 1e-6, no NaN, no Inf, values in [0, 1]
    - match_ids exist in matches_core
    - Each (model, kernel) covers every match of every season it claims to cover
    - No duplicate match_ids for any (model, kernel)
    """
    required_cols = ["season", "match_id", "model", "kernel", "pH", "pD", "pA"]
    missing_cols = [c for c in required_cols if c not in predictions_df.columns]
    if missing_cols:
        raise ValueError(f"Predictions table is missing required columns: {missing_cols}")

    if predictions_df.empty:
        raise ValueError("Predictions table is empty.")

    # Check probabilities
    prob_cols = ["pH", "pD", "pA"]
    probs = predictions_df[prob_cols].values

    if np.isnan(probs).any() or np.isinf(probs).any():
        raise ValueError("Predictions contain NaN or Inf probability values.")

    if (probs < -1e-6).any() or (probs > 1.0 + 1e-6).any():
        raise ValueError("Probabilities must be within [0, 1].")

    row_sums = probs.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-6):
        bad_rows = np.where(~np.isclose(row_sums, 1.0, atol=1e-6))[0]
        raise ValueError(
            f"Probability rows do not sum to 1.0 within 1e-6 at {len(bad_rows)} rows. "
            f"Sample row sum: {row_sums[bad_rows[0]]}"
        )

    if matches_core is None:
        if not CORE_PATH.exists():
            raise FileNotFoundError(f"Matches core file not found at {CORE_PATH}")
        matches_core = pd.read_parquet(CORE_PATH)

    valid_match_ids = set(matches_core["match_id"])
    pred_match_ids = set(predictions_df["match_id"])
    unknown_ids = pred_match_ids - valid_match_ids
    if unknown_ids:
        raise ValueError(
            f"Predictions contain {len(unknown_ids)} unknown match_ids not found in matches_core. "
            f"Sample: {list(unknown_ids)[:3]}"
        )

    # Check each (model, kernel) covers every match of every season it claims to cover
    for (model, kernel), group in predictions_df.groupby(["model", "kernel"]):
        seasons_claimed = group["season"].unique()
        for s in seasons_claimed:
            s_preds = group[group["season"] == s]
            # Check for duplicates
            if s_preds["match_id"].duplicated().any():
                dup_ids = s_preds.loc[s_preds["match_id"].duplicated(), "match_id"].tolist()
                raise ValueError(
                    f"Duplicate match_ids found for model='{model}', kernel='{kernel}', season='{s}'. "
                    f"Sample duplicates: {dup_ids[:3]}"
                )

            # Check full season coverage
            core_season_matches = set(matches_core[matches_core["season"] == s]["match_id"])
            pred_season_matches = set(s_preds["match_id"])

            if pred_season_matches != core_season_matches:
                missing = core_season_matches - pred_season_matches
                extra = pred_season_matches - core_season_matches
                raise ValueError(
                    f"Incomplete season coverage for model='{model}', kernel='{kernel}', season='{s}'. "
                    f"Missing matches: {len(missing)}, Extra matches: {len(extra)}"
                )


def score(
    predictions: pd.DataFrame,
    labels: pd.DataFrame | pd.Series | None = None,
    seasons: str | Iterable[str] | None = None,
    per_season: bool = False,
) -> pd.DataFrame:
    """
    Score predictions across models and kernels using project metrics.
    
    Anti-leakage guard: Calls assert_selection_allowed(seasons) from src/config/splits.py
    so that final-test seasons cannot be scored by accident unless ALLOW_FINAL_TEST=1.
    """
    if seasons is None:
        target_seasons = predictions["season"].unique()
    elif isinstance(seasons, str):
        target_seasons = [seasons]
    else:
        target_seasons = list(seasons)

    # Enforce strict anti-leakage selection guard on final test seasons
    assert_selection_allowed(target_seasons)

    sub_preds = predictions[predictions["season"].isin(target_seasons)].copy()
    if sub_preds.empty:
        raise ValueError(f"No predictions found for specified seasons: {target_seasons}")

    if labels is None:
        if not CORE_PATH.exists():
            raise FileNotFoundError(f"Matches core not found at {CORE_PATH}")
        labels_df = pd.read_parquet(CORE_PATH)[["match_id", "FTR"]]
    elif isinstance(labels, pd.Series):
        labels_df = labels.reset_index()
        labels_df.columns = ["match_id", "FTR"]
    else:
        labels_df = labels[["match_id", "FTR"]].copy()

    merged = sub_preds.merge(labels_df, on="match_id")
    if len(merged) != len(sub_preds):
        raise ValueError(
            f"Failed to join all predictions to labels: {len(sub_preds)} preds, {len(merged)} joined."
        )

    records: list[dict[str, Any]] = []

    group_cols = ["model", "kernel", "season"] if per_season else ["model", "kernel"]

    for group_key, grp in merged.groupby(group_cols):
        if per_season:
            model, kernel, s = group_key
        else:
            model, kernel = group_key
            s = "pooled"

        P = grp[["pH", "pD", "pA"]].values
        y = grp["FTR"].values
        metrics = evaluate_predictions(P, y)

        rec = {
            "model": model,
            "kernel": kernel,
            "season": s,
            "n_matches": len(grp),
            "log_loss": metrics["log_loss"],
            "brier": metrics["brier"],
            "rps": metrics["rps"],
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
        }
        records.append(rec)

    res_df = pd.DataFrame(records)
    if not per_season:
        res_df = res_df.drop(columns=["season"])

    return res_df


def paired_bootstrap_ci(
    loss_a: np.ndarray | Sequence[float],
    loss_b: np.ndarray | Sequence[float],
    n_boot: int = 2000,
    seed: int | None = None,
) -> tuple[float, float, float]:
    """
    Compute paired difference mean (loss_a - loss_b) with a 95% match-level bootstrap interval.
    
    Returns:
    (mean_diff, ci_lower, ci_upper)
    """
    a = np.asarray(loss_a, dtype=np.float64)
    b = np.asarray(loss_b, dtype=np.float64)

    if len(a) != len(b):
        raise ValueError(f"Arrays must have identical length: len(a)={len(a)}, len(b)={len(b)}")

    diff = a - b
    mean_diff = float(np.mean(diff))

    # Identical arrays optimization & exact guarantee
    if np.all(diff == 0.0) or np.allclose(diff, 0.0, atol=1e-15):
        return (0.0, 0.0, 0.0)

    if seed is None:
        seed = load_seed()

    rng = np.random.default_rng(seed)
    n = len(diff)
    boot_indices = rng.choice(n, size=(n_boot, n), replace=True)
    boot_means = np.mean(diff[boot_indices], axis=1)

    ci_lower, ci_upper = np.percentile(boot_means, [2.5, 97.5])
    return (mean_diff, float(ci_lower), float(ci_upper))
