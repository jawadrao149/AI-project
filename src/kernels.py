"""
Recency sample-weight kernels, effective sample size calculation, and pre-registered
kernel selection rule execution for Phase 5a.

Eight candidate kernels:
- full_uniform: weight 1.0 for every training match before the target season.
- rect_3, rect_5, rect_10: weight 1.0 for matches in the last 3, 5, or 10 seasons
  before the target season, 0.0 otherwise.
- exp_h0.5, exp_h1, exp_h2, exp_h4: weight 0.5 ** (age_years / h) with half-life
  h in {0.5, 1.0, 2.0, 4.0} years, where:
      age_years = (first_match_date_of_target_season - match_date).days / 365.25
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import numpy as np
import pandas as pd
import yaml

from src.config.splits import assert_selection_allowed
from src.evaluation.walkforward import paired_bootstrap_ci

CORE_PATH = Path("data/interim/matches_core.parquet")
SELECTION_RULE_PATH = Path("configs/selection_rule.yaml")

KERNEL_NAMES: tuple[str, ...] = (
    "full_uniform",
    "rect_3",
    "rect_5",
    "rect_10",
    "exp_h0.5",
    "exp_h1",
    "exp_h2",
    "exp_h4",
)

RECT_WINDOWS: dict[str, int] = {
    "rect_3": 3,
    "rect_5": 5,
    "rect_10": 10,
}

EXP_HALF_LIVES: dict[str, float] = {
    "exp_h0.5": 0.5,
    "exp_h1": 1.0,
    "exp_h2": 2.0,
    "exp_h4": 4.0,
}

_SEASON_FIRST_DATE_CACHE: dict[str, pd.Timestamp] | None = None


def _get_season_first_date(
    target_season: str,
    full_df: pd.DataFrame | None = None,
    core_path: str | Path = CORE_PATH,
) -> pd.Timestamp:
    """
    Resolve the first match Date of `target_season`. Depends only on fixture dates,
    never on match outcomes (FTHG, FTAG, FTR).
    """
    global _SEASON_FIRST_DATE_CACHE
    if full_df is not None and "season" in full_df.columns and target_season in full_df["season"].values:
        sub = full_df.loc[full_df["season"] == target_season, "Date"]
        return pd.to_datetime(sub.min())

    if _SEASON_FIRST_DATE_CACHE is None:
        df = pd.read_parquet(core_path, columns=["season", "Date"])
        _SEASON_FIRST_DATE_CACHE = {
            str(s): pd.to_datetime(grp["Date"].min())
            for s, grp in df.groupby("season")
        }

    if target_season not in _SEASON_FIRST_DATE_CACHE:
        raise ValueError(f"Target season '{target_season}' not found in dataset.")
    return _SEASON_FIRST_DATE_CACHE[target_season]


def compute_age_years(
    match_dates: pd.Series | Sequence[Any] | np.ndarray,
    first_target_date: pd.Timestamp | str,
) -> np.ndarray:
    """
    Compute age_years = (first_target_date - match_date) in days divided by 365.25.
    """
    ref_dt = pd.to_datetime(first_target_date)
    dates_s = pd.to_datetime(pd.Series(match_dates))
    delta_days = (ref_dt - dates_s).dt.total_seconds().to_numpy(dtype=np.float64) / 86400.0
    return delta_days / 365.25


def exponential_weights_from_age(
    age_years: np.ndarray | Sequence[float],
    half_life: float,
) -> np.ndarray:
    """
    Compute exponential decay weight 0.5 ** (age_years / half_life).
    At age_years == 0, weight equals 1.0 identically.
    """
    if half_life <= 0.0:
        raise ValueError(f"half_life must be positive, got {half_life}")
    ages = np.asarray(age_years, dtype=np.float64)
    if np.isnan(ages).any() or np.isinf(ages).any():
        raise ValueError("age_years contains NaN or Inf values.")
    if (ages < -1e-12).any():
        raise ValueError("age_years must be non-negative (training dates must not exceed target date).")
    ages_clean = np.maximum(ages, 0.0)
    return np.power(0.5, ages_clean / float(half_life))


def compute_kernel_weights(
    train_df: pd.DataFrame,
    target_season: str,
    kernel: str,
    full_df: pd.DataFrame | None = None,
    first_target_date: pd.Timestamp | str | None = None,
) -> np.ndarray:
    """
    Compute the per-match sample-weight vector for `train_df` predicting `target_season`
    under `kernel` in KERNEL_NAMES.

    Hard anti-leakage guarantee:
    Asserts that every row in `train_df` has Date strictly earlier than the first match
    Date of `target_season`, and depends only on fixture Dates/seasons (never outcomes).
    """
    if kernel not in KERNEL_NAMES:
        raise ValueError(f"Unknown kernel '{kernel}'. Expected one of {KERNEL_NAMES}.")
    if train_df.empty:
        raise ValueError("train_df cannot be empty.")
    if "Date" not in train_df.columns or "season" not in train_df.columns:
        raise ValueError("train_df must contain 'Date' and 'season' columns.")

    if first_target_date is not None:
        ref_date = pd.to_datetime(first_target_date)
    else:
        ref_date = _get_season_first_date(target_season, full_df=full_df)

    train_dates = pd.to_datetime(train_df["Date"])
    if (train_dates >= ref_date).any():
        bad_count = int((train_dates >= ref_date).sum())
        raise AssertionError(
            f"Temporal leakage in compute_kernel_weights: {bad_count} training rows have "
            f"Date >= target season '{target_season}' first Date ({ref_date})."
        )

    n = len(train_df)
    if kernel == "full_uniform":
        return np.ones(n, dtype=np.float64)

    if kernel in RECT_WINDOWS:
        w_seasons = RECT_WINDOWS[kernel]
        prior_seasons = sorted(s for s in train_df["season"].unique() if str(s) < str(target_season))
        if not prior_seasons:
            raise ValueError(f"No training seasons found prior to '{target_season}'.")
        active_seasons = set(prior_seasons[-w_seasons:])
        return train_df["season"].isin(active_seasons).to_numpy(dtype=np.float64)

    if kernel in EXP_HALF_LIVES:
        half_life = EXP_HALF_LIVES[kernel]
        age_years = compute_age_years(train_dates, ref_date)
        return exponential_weights_from_age(age_years, half_life)

    raise ValueError(f"Unhandled kernel '{kernel}'")


def effective_sample_size(weights: np.ndarray | Sequence[float]) -> float:
    """
    Compute Kish's effective sample size (ESS):
        ESS = (sum_i w_i)^2 / sum_i (w_i^2)
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or len(w) == 0:
        raise ValueError("weights must be a non-empty 1D array.")
    if np.isnan(w).any() or np.isinf(w).any():
        raise ValueError("weights contains NaN or Inf values.")
    if (w < 0.0).any():
        raise ValueError("weights must be non-negative.")

    sum_w = float(np.sum(w))
    sum_w2 = float(np.sum(w ** 2))
    if sum_w <= 0.0 or sum_w2 <= 0.0:
        raise ValueError("weights must have a strictly positive sum.")
    return float((sum_w ** 2) / sum_w2)


def apply_selection_rule(
    rps_by_model_kernel: dict[tuple[str, str], np.ndarray],
    rule_path: str | Path = SELECTION_RULE_PATH,
) -> dict[str, Any]:
    """
    Apply the pre-registered kernel selection rule from configs/selection_rule.yaml by code.

    Rule:
    For each eligible model, a non-default kernel is chosen only if the paired bootstrap
    95% interval of (kernel RPS minus full_uniform RPS) on the 1,900 development matches
    lies entirely below zero (ci_upper < 0.0). Among kernels satisfying this, choose the
    one with the lowest pooled development RPS. If none satisfies it, keep full_uniform.
    """
    p = Path(rule_path)
    if not p.exists():
        raise FileNotFoundError(f"Pre-registered selection rule not found at {p}")
    with open(p, "r", encoding="utf-8") as f:
        rule_cfg = yaml.safe_load(f)

    params = rule_cfg["parameters"]
    selection_seasons = params["selection_seasons"]
    assert_selection_allowed(selection_seasons)

    default_kernel = str(params["default_kernel"])
    candidate_kernels = [str(k) for k in params["candidate_kernels"]]
    eligible_models = [str(m) for m in params["eligible_models"]]
    n_boot = int(params.get("bootstrap_resamples", 2000))

    decisions: dict[str, Any] = {}
    for model_name in eligible_models:
        base_rps = rps_by_model_kernel[(model_name, default_kernel)]
        base_mean = float(np.mean(base_rps))

        qualifying_kernels: list[tuple[str, float, float, float, float]] = []
        comparisons: dict[str, dict[str, Any]] = {}

        for k in candidate_kernels:
            k_rps = rps_by_model_kernel[(model_name, k)]
            k_mean = float(np.mean(k_rps))
            if k == default_kernel:
                mean_diff, ci_low, ci_high = 0.0, 0.0, 0.0
                qualifies = False
            else:
                mean_diff, ci_low, ci_high = paired_bootstrap_ci(
                    k_rps, base_rps, n_boot=n_boot
                )
                qualifies = bool(ci_high < 0.0)
                if qualifies:
                    qualifying_kernels.append((k, k_mean, mean_diff, ci_low, ci_high))

            comparisons[k] = {
                "pooled_dev_rps": round(k_mean, 6),
                "mean_diff_vs_full_uniform": round(mean_diff, 6),
                "ci_95_lower": round(ci_low, 6),
                "ci_95_upper": round(ci_high, 6),
                "ci_strictly_below_zero": qualifies,
            }

        if qualifying_kernels:
            # Choose the qualifying kernel with the lowest pooled development RPS
            qualifying_kernels.sort(key=lambda item: item[1])
            chosen_k, chosen_rps, m_diff, c_l, c_u = qualifying_kernels[0]
            reason = (
                f"95% bootstrap CI [{c_l:+.5f}, {c_u:+.5f}] of ({chosen_k} - {default_kernel}) "
                f"lies strictly below zero and achieves lowest pooled dev RPS ({chosen_rps:.6f}) "
                f"among {len(qualifying_kernels)} qualifying kernel(s)."
            )
        else:
            chosen_k = default_kernel
            chosen_rps = base_mean
            reason = (
                f"No candidate kernel had a 95% bootstrap CI strictly below zero against "
                f"{default_kernel}; retaining default {default_kernel} (RPS {base_mean:.6f})."
            )

        decisions[model_name] = {
            "chosen_kernel": chosen_k,
            "chosen_pooled_dev_rps": round(chosen_rps, 6),
            "default_pooled_dev_rps": round(base_mean, 6),
            "n_qualifying_kernels": len(qualifying_kernels),
            "qualifying_kernels": [q[0] for q in qualifying_kernels],
            "reason": reason,
            "comparisons": comparisons,
        }

    return {
        "selection_rule_source": str(p),
        "selection_seasons": list(selection_seasons),
        "decisions": decisions,
    }
