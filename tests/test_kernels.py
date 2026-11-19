"""
Unit and anti-leakage tests for Phase 5a recency sample-weight kernels (src/kernels.py).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import yaml

from src.evaluation.walkforward import train_indices
from src.kernels import (
    EXP_HALF_LIVES,
    KERNEL_NAMES,
    RECT_WINDOWS,
    apply_selection_rule,
    compute_age_years,
    compute_kernel_weights,
    effective_sample_size,
    exponential_weights_from_age,
)
from src.models.dixon_coles import DixonColesModel
from src.models.logistic_regression import LogisticRegressionModel

CORE_PATH = Path("data/interim/matches_core.parquet")
SEED_PATH = Path("configs/seed.yaml")


@pytest.fixture(scope="session")
def seed() -> int:
    with open(SEED_PATH, "r", encoding="utf-8") as f:
        return int(yaml.safe_load(f)["seed"])


@pytest.fixture(scope="session")
def matches_core() -> pd.DataFrame:
    return pd.read_parquet(CORE_PATH)


def test_kernel_weights_bounds_monotonicity_and_age_zero(matches_core: pd.DataFrame):
    """
    Verify:
    - All 8 kernels produce weights in [0, 1].
    - Weights are non-increasing in age_years across training matches.
    - Exponential kernels equal 1.0 identically at age_years == 0.
    - Effective sample size equals N for full_uniform, W*380 for rect_W, and decreases
      with smaller half-life h for exponential kernels.
    """
    target_season = "2013/14"
    tr_idx = train_indices(matches_core, target_season)
    train_df = matches_core.iloc[tr_idx].sort_values(["Date", "match_id"]).reset_index(drop=True)
    first_target_date = matches_core.loc[matches_core["season"] == target_season, "Date"].min()

    ages = compute_age_years(train_df["Date"], first_target_date)
    assert (ages > 0.0).all()
    # Since train_df is sorted by Date ascending, ages are non-increasing
    assert np.all(np.diff(ages) <= 1e-12)

    ess_by_kernel: dict[str, float] = {}
    for k in KERNEL_NAMES:
        w = compute_kernel_weights(train_df, target_season, k, full_df=matches_core)
        assert w.shape == (len(train_df),)
        assert not np.isnan(w).any() and not np.isinf(w).any()
        assert (w >= 0.0).all() and (w <= 1.0).all()

        # Because train_df is sorted from oldest (largest age) to most recent (smallest age),
        # a non-increasing function of age must be non-decreasing along chronological order.
        assert np.all(np.diff(w) >= -1e-12), f"Kernel '{k}' is not non-increasing in age"
        ess_by_kernel[k] = effective_sample_size(w)

    # Exponential kernels equal 1.0 at age 0 and 0.5 at age == half_life
    for k_exp, hl in EXP_HALF_LIVES.items():
        w0 = exponential_weights_from_age(np.array([0.0, hl, 2.0 * hl]), half_life=hl)
        assert np.isclose(w0[0], 1.0, atol=1e-15), f"{k_exp} must equal 1.0 at age 0"
        assert np.isclose(w0[1], 0.5, atol=1e-15)
        assert np.isclose(w0[2], 0.25, atol=1e-15)

    assert np.isclose(ess_by_kernel["full_uniform"], len(train_df))
    assert np.isclose(ess_by_kernel["rect_3"], 3 * 380)
    assert np.isclose(ess_by_kernel["rect_5"], 5 * 380)
    assert np.isclose(ess_by_kernel["rect_10"], 10 * 380)
    assert (
        ess_by_kernel["exp_h0.5"]
        < ess_by_kernel["exp_h1"]
        < ess_by_kernel["exp_h2"]
        < ess_by_kernel["exp_h4"]
        < ess_by_kernel["full_uniform"]
    )


def test_rect_kernels_match_train_indices_and_windowed_models(matches_core: pd.DataFrame):
    """
    Verify:
    1. rect_W positive-weight rows match train_indices(window_seasons=W) for W in {3, 5, 10}.
    2. A model fitted on all prior seasons with rect_W weights produces the same predictions
       as a model fitted only on the last W seasons (tested with both LogisticRegressionModel
       and DixonColesModel).
    """
    target_season = "2013/14"
    full_tr_idx = train_indices(matches_core, target_season)
    full_train_df = matches_core.iloc[full_tr_idx].copy().reset_index(drop=True)
    test_df = matches_core[matches_core["season"] == target_season].copy().reset_index(drop=True)

    for k_name, w_seasons in RECT_WINDOWS.items():
        w_vec = compute_kernel_weights(full_train_df, target_season, k_name, full_df=matches_core)
        rect_match_ids = full_train_df.loc[w_vec > 0.0, "match_id"].tolist()

        win_idx = train_indices(matches_core, target_season, window_seasons=w_seasons)
        win_train_df = matches_core.iloc[win_idx].copy().reset_index(drop=True)
        win_match_ids = win_train_df["match_id"].tolist()

        assert rect_match_ids == win_match_ids, (
            f"{k_name} active rows do not match train_indices(window_seasons={w_seasons})"
        )

    # Test model prediction equivalence on rect_3 for speed and exactness
    w_rect3 = compute_kernel_weights(full_train_df, target_season, "rect_3", full_df=matches_core)
    idx_win3 = train_indices(matches_core, target_season, window_seasons=3)
    win3_df = matches_core.iloc[idx_win3].copy().reset_index(drop=True)

    # a) Dixon-Coles
    dc_weighted = DixonColesModel(l2_penalty=0.1).fit(full_train_df, sample_weight=w_rect3)
    dc_windowed = DixonColesModel(l2_penalty=0.1).fit(win3_df, sample_weight=None)
    assert np.allclose(
        dc_weighted.predict_proba(test_df),
        dc_windowed.predict_proba(test_df),
        atol=1e-10,
    )

    # b) Multinomial Logistic Regression
    lr_weighted = LogisticRegressionModel(C=0.01).fit(full_train_df, sample_weight=w_rect3)
    lr_windowed = LogisticRegressionModel(C=0.01).fit(win3_df, sample_weight=None)
    assert np.allclose(
        lr_weighted.predict_proba(test_df),
        lr_windowed.predict_proba(test_df),
        atol=1e-10,
    )


def test_target_season_outcome_perturbation_does_not_change_weights(
    matches_core: pd.DataFrame,
    seed: int,
):
    """
    Verify that perturbing FTHG, FTAG, FTR, and shot statistics of the target season
    (and all later seasons) does not change any kernel's weight vector.
    """
    rng = np.random.default_rng(seed)
    target_season = "2014/15"
    tr_idx = train_indices(matches_core, target_season)
    train_df = matches_core.iloc[tr_idx].copy().reset_index(drop=True)

    pert_core = matches_core.copy()
    mask = pert_core["season"] >= target_season
    n_m = int(mask.sum())
    pert_core.loc[mask, "FTHG"] = rng.integers(0, 15, size=n_m)
    pert_core.loc[mask, "FTAG"] = rng.integers(0, 15, size=n_m)
    pert_core.loc[mask, "FTR"] = rng.choice(["H", "D", "A"], size=n_m)
    pert_core.loc[mask, "HS"] = rng.integers(0, 40, size=n_m).astype(float)
    pert_core.loc[mask, "AS"] = rng.integers(0, 40, size=n_m).astype(float)

    for k in KERNEL_NAMES:
        w_orig = compute_kernel_weights(train_df, target_season, k, full_df=matches_core)
        w_pert = compute_kernel_weights(train_df, target_season, k, full_df=pert_core)
        assert np.array_equal(w_orig, w_pert), (
            f"Kernel '{k}' weights changed when target season outcomes were perturbed!"
        )


def test_pre_registered_selection_rule_execution():
    """
    Verify apply_selection_rule loads configs/selection_rule.yaml and selects a non-default
    kernel only when its 95% bootstrap CI against full_uniform lies strictly below zero.
    """
    rng = np.random.default_rng(42)
    n_matches = 1900
    base_rps = rng.uniform(0.15, 0.25, size=n_matches)

    rps_map: dict[tuple[str, str], np.ndarray] = {}
    models = ["dixon_coles", "logistic_regression", "random_forest", "lightgbm"]

    for m in models:
        for k in KERNEL_NAMES:
            rps_map[(m, k)] = base_rps.copy()

    # Give dixon_coles + exp_h2 and rect_5 a clear significant improvement, with exp_h2 best
    rps_map[("dixon_coles", "rect_5")] = base_rps - 0.005
    rps_map[("dixon_coles", "exp_h2")] = base_rps - 0.009

    # Give logistic_regression + rect_3 a tiny noisy improvement whose 95% CI spans zero
    rps_map[("logistic_regression", "rect_3")] = base_rps + rng.normal(-0.0001, 0.02, size=n_matches)

    res = apply_selection_rule(rps_map)
    assert res["decisions"]["dixon_coles"]["chosen_kernel"] == "exp_h2"
    assert res["decisions"]["logistic_regression"]["chosen_kernel"] == "full_uniform"
    assert res["decisions"]["random_forest"]["chosen_kernel"] == "full_uniform"
    assert res["decisions"]["lightgbm"]["chosen_kernel"] == "full_uniform"

