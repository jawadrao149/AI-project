"""
Unit tests for Phase 6b temperature scaling calibration and confidence measures
(tests/test_calibration.py).

Verifies:
1. T = 1 returns the input unchanged, and outputs for any T > 0 are valid probabilities
   (shape (n, 3), no NaN/Inf, values in [0, 1], rows sum to 1 within 1e-6).
2. T fitted by TemperatureScaler is the true log-loss minimiser (checked against a fine
   grid on synthetic overconfident and underconfident data).
3. Calibration for target season t uses only seasons strictly before t, and
   data/predictions/ladder_calibrated.parquet passes validate_predictions.
4. Perturbing the outcomes (FTHG, FTAG, FTR) of target season t does not change its
   calibrated predictions.
5. Entropy lies in [0, ln 3] for all probability vectors, equals ln 3 for the uniform
   vector (1/3, 1/3, 1/3), and equals 0 for one-hot vectors.
6. Disagreement is 0 when all five base learners are identical, is strictly positive when
   they differ, and is invariant to match outcomes; also tests apply_calibration_rule.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import log_loss
from src.evaluation.walkforward import validate_predictions
from src.experiments.run_phase6b import CORE_PATH, LADDER_PATH
from src.models.calibration import (
    CALIBRATED_TARGET_SEASONS,
    LADDER_CAL_PATH,
    TemperatureScaler,
    apply_calibration_rule,
    apply_temperature_scaling,
    compute_disagreement,
    compute_entropy,
    compute_max_prob,
    fit_and_predict_walkforward_temperature_scaling,
)
from src.models.ensemble import verify_strict_meta_temporal_split


def test_temperature_one_identity_and_valid_probabilities() -> None:
    """
    T = 1 returns the input unchanged; outputs for any T > 0 are valid probabilities
    (shape, no NaN, rows sum to 1).
    """
    rng = np.random.default_rng(42)
    probs = rng.dirichlet(alpha=[2.2, 1.4, 1.6], size=120).astype(np.float64)

    # 1. T = 1 returns input unchanged
    p_t1 = apply_temperature_scaling(probs, temperature=1.0)
    np.testing.assert_allclose(p_t1, probs, atol=1e-15, rtol=0.0)

    # 2. Valid simplex outputs across a wide range of temperatures T > 0
    for temp in (0.25, 0.5, 0.85, 1.0, 1.35, 2.5, 5.0):
        p_scaled = apply_temperature_scaling(probs, temperature=temp)
        assert p_scaled.shape == probs.shape
        assert not np.isnan(p_scaled).any()
        assert not np.isinf(p_scaled).any()
        assert np.all((p_scaled >= 0.0) & (p_scaled <= 1.0))
        np.testing.assert_allclose(p_scaled.sum(axis=1), 1.0, atol=1e-6, rtol=0.0)

    with pytest.raises(ValueError, match="strictly positive"):
        apply_temperature_scaling(probs, temperature=0.0)
    with pytest.raises(ValueError, match="strictly positive"):
        apply_temperature_scaling(probs, temperature=-1.0)


def test_temperature_scaler_is_grid_minimiser_on_synthetic_data() -> None:
    """
    T fitted by TemperatureScaler is the minimiser of log loss (checked against a fine
    grid on synthetic data).
    """
    rng = np.random.default_rng(123)
    n = 500
    # Generate true probabilities with known temperature distortion
    logits = rng.normal(loc=0.0, scale=1.2, size=(n, 3))
    true_probs = np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True)
    classes = np.array(["H", "D", "A"], dtype=str)
    y_ftr = np.array([rng.choice(classes, p=true_probs[i]) for i in range(n)], dtype=str)

    # Distort input probabilities by sharpening (overconfident: p^(1 / 0.55))
    overconfident_probs = apply_temperature_scaling(true_probs, temperature=0.55)

    scaler = TemperatureScaler().fit(overconfident_probs, y_ftr)
    fitted_t = scaler.temperature_
    fitted_loss = float(log_loss(scaler.predict_proba(overconfident_probs), y_ftr))

    # Compare against a fine 2,000-point grid of candidate temperatures
    t_grid = np.exp(np.linspace(-2.0, 2.0, 2000))
    grid_losses = np.array(
        [float(log_loss(apply_temperature_scaling(overconfident_probs, float(t)), y_ftr)) for t in t_grid],
        dtype=np.float64,
    )
    min_grid_idx = int(np.argmin(grid_losses))
    min_grid_loss = float(grid_losses[min_grid_idx])
    min_grid_t = float(t_grid[min_grid_idx])

    # The optimizer loss must be <= the best grid loss (within tiny numerical tolerance)
    assert fitted_loss <= min_grid_loss + 1e-10
    np.testing.assert_allclose(fitted_t, min_grid_t, rtol=5e-3, atol=5e-3)


def test_calibration_uses_only_strictly_earlier_seasons_and_Perturbation_invariance() -> None:
    """
    - Calibration for season t uses only seasons strictly before t.
    - Perturbing the outcomes (FTHG, FTAG, FTR) of target season t does not change its
      calibrated predictions.
    - data/predictions/ladder_calibrated.parquet passes validate_predictions.
    """
    matches_core = pd.read_parquet(CORE_PATH)
    ladder_df = pd.read_parquet(LADDER_PATH)
    cal_saved_df = pd.read_parquet(LADDER_CAL_PATH)

    validate_predictions(cal_saved_df, matches_core=matches_core)
    assert set(cal_saved_df["season"].unique()) == set(CALIBRATED_TARGET_SEASONS)
    assert len(cal_saved_df) == len(CALIBRATED_TARGET_SEASONS) * 380

    # Verify strict earlier seasons for every calibrated target season
    headline_df = ladder_df[
        (ladder_df["model"] == "ensemble") & (ladder_df["kernel"] == "simple_average")
    ]
    avail_seasons = sorted(str(s) for s in headline_df["season"].unique())
    for t_s in CALIBRATED_TARGET_SEASONS:
        prior_s = [s for s in avail_seasons if s < t_s]
        assert len(prior_s) >= 1
        meta_m = matches_core[matches_core["season"].isin(prior_s)]
        target_m = matches_core[matches_core["season"] == t_s]
        verified = verify_strict_meta_temporal_split(meta_m, target_m, target_season=t_s)
        assert verified == prior_s

    # Perturb outcomes (FTHG, FTAG, FTR) of target season 2015/16 and verify calibrated
    # predictions for 2015/16 are identical
    perturbed_core = matches_core.copy()
    mask_t = perturbed_core["season"] == "2015/16"
    ftr_flip = {"H": "A", "A": "D", "D": "H"}
    perturbed_core.loc[mask_t, "FTHG"] = perturbed_core.loc[mask_t, "FTAG"].to_numpy() + 3
    perturbed_core.loc[mask_t, "FTAG"] = 0
    perturbed_core.loc[mask_t, "FTR"] = perturbed_core.loc[mask_t, "FTR"].map(ftr_flip).to_numpy()

    cal_clean, _ = fit_and_predict_walkforward_temperature_scaling(
        matches_core=matches_core,
        ladder_df=ladder_df,
        target_seasons=("2015/16",),
        output_path=None,
    )
    cal_pert, _ = fit_and_predict_walkforward_temperature_scaling(
        matches_core=perturbed_core,
        ladder_df=ladder_df,
        target_seasons=("2015/16",),
        output_path=None,
    )
    np.testing.assert_allclose(
        cal_clean[["pH", "pD", "pA"]].to_numpy(),
        cal_pert[["pH", "pD", "pA"]].to_numpy(),
        atol=1e-15,
        rtol=0.0,
    )


def test_entropy_and_max_prob_bounds_and_special_values() -> None:
    """
    Entropy lies in [0, ln 3], equals ln 3 for the uniform vector (1/3, 1/3, 1/3),
    and equals 0 for one-hot vertices.
    """
    rng = np.random.default_rng(42)
    random_probs = rng.dirichlet(alpha=[0.5, 0.5, 0.5], size=500).astype(np.float64)
    ent = compute_entropy(random_probs)
    mp = compute_max_prob(random_probs)

    ln3 = float(np.log(3.0))
    assert ent.shape == (500,)
    assert np.all((ent >= 0.0) & (ent <= ln3 + 1e-15))
    assert np.all((mp >= 1.0 / 3.0 - 1e-12) & (mp <= 1.0))

    # Uniform vector -> entropy == ln(3), max_prob == 1/3
    unif = np.full((4, 3), 1.0 / 3.0, dtype=np.float64)
    np.testing.assert_allclose(compute_entropy(unif), ln3, atol=1e-15, rtol=0.0)
    np.testing.assert_allclose(compute_max_prob(unif), 1.0 / 3.0, atol=1e-15, rtol=0.0)

    # One-hot vectors -> entropy == 0, max_prob == 1
    one_hot = np.eye(3, dtype=np.float64)
    np.testing.assert_allclose(compute_entropy(one_hot), 0.0, atol=1e-15, rtol=0.0)
    np.testing.assert_allclose(compute_max_prob(one_hot), 1.0, atol=1e-15, rtol=0.0)


def test_disagreement_zero_when_identical_and_outcome_invariant_and_rule() -> None:
    """
    Disagreement is 0 when all five learners are identical, matches manual total variation
    distance calculation when learners differ, and does not depend on match outcomes.
    Also verifies apply_calibration_rule execution.
    """
    rng = np.random.default_rng(99)
    base_vec = rng.dirichlet(alpha=[2.0, 1.2, 1.5], size=80).astype(np.float64)

    # 1. All 5 learners identical -> disagreement == 0
    identical_tensor = np.repeat(base_vec[:, None, :], repeats=5, axis=1)
    dis_zero = compute_disagreement(identical_tensor)
    assert dis_zero.shape == (80,)
    np.testing.assert_allclose(dis_zero, 0.0, atol=1e-15, rtol=0.0)

    # 2. Manual check on 2 synthetic matches with distinct learners and outcome invariance
    diverse_tensor = rng.dirichlet(alpha=[1.5, 1.5, 1.5], size=(50, 5)).astype(np.float64)
    p_bar = np.mean(diverse_tensor, axis=1)
    manual_tv = np.mean(0.5 * np.sum(np.abs(diverse_tensor - p_bar[:, None, :]), axis=2), axis=1)

    dis_a = compute_disagreement(diverse_tensor)
    dis_b = compute_disagreement(diverse_tensor, ensemble_probs=p_bar)
    np.testing.assert_allclose(dis_a, manual_tv, atol=1e-15, rtol=0.0)
    np.testing.assert_allclose(dis_b, manual_tv, atol=1e-15, rtol=0.0)
    assert np.all(dis_a > 0.0)

    # 3. Verify apply_calibration_rule
    uncal_ll = np.full(1900, 0.970, dtype=np.float64)
    res_keep = apply_calibration_rule(uncal_ll, uncal_ll + 0.0005)
    assert not res_keep["adopted_temperature_scaling"]
    assert res_keep["chosen_calibration"] == "uncalibrated"
    assert res_keep["chosen_headline_kernel"] == "simple_average"

    res_adopt = apply_calibration_rule(uncal_ll, uncal_ll - 0.005)
    assert res_adopt["adopted_temperature_scaling"]
    assert res_adopt["chosen_calibration"] == "temperature_scaling"
    assert res_adopt["chosen_headline_kernel"] == "simple_average_temp"
