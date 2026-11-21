"""
Phase 6b post-hoc temperature scaling calibration and forecast confidence measures:
- Temperature scaling: p'_c = p_c^(1/T) / sum_j p_j^(1/T) with T > 0 fitted by minimising
  mean log loss (optimising u = log T via scipy) on ensemble predictions and outcomes from
  seasons strictly earlier than target season t.
- Confidence and uncertainty measures:
  1. max_prob = max_c p_c
  2. entropy = -sum_c p_c * ln(p_c) in [0, ln(3)]
  3. disagreement = mean over the 5 base learners of the total variation distance
     0.5 * sum_c |p_{m,c} - p_bar_c| between learner m and the equal-weight ensemble p_bar.
- Programmatic execution of the pre-registered calibration selection rule
  (configs/calibration_rule.yaml -> configs/chosen_calibration.yaml).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
import yaml

from src.config.splits import FINAL_TEST_SEASONS, assert_selection_allowed
from src.evaluation.metrics import log_loss
from src.evaluation.walkforward import paired_bootstrap_ci, validate_predictions
from src.models.base import validate_predicted_probabilities
from src.models.ensemble import verify_strict_meta_temporal_split
from src.models.ml_utils import encode_labels

CALIBRATION_RULE_YAML = Path("configs/calibration_rule.yaml")
CHOSEN_CALIBRATION_YAML = Path("configs/chosen_calibration.yaml")
LADDER_CAL_PATH = Path("data/predictions/ladder_calibrated.parquet")

CALIBRATED_TARGET_SEASONS: tuple[str, ...] = (
    "2011/12",
    "2012/13",
    "2013/14",
    "2014/15",
    "2015/16",
    "2016/17",
    "2017/18",
)


def apply_temperature_scaling(
    probs: np.ndarray,
    temperature: float,
) -> np.ndarray:
    """
    Apply temperature scaling p'_c proportional to p_c^(1/T) for T > 0.
    At T == 1.0, returns a validated copy of `probs` unchanged.
    """
    if temperature <= 0.0 or np.isnan(temperature) or np.isinf(temperature):
        raise ValueError(f"temperature must be finite and strictly positive, got {temperature}")

    p_valid = validate_predicted_probabilities(np.asarray(probs, dtype=np.float64))
    if len(p_valid) == 0:
        return np.empty((0, 3), dtype=np.float64)

    if np.isclose(float(temperature), 1.0, atol=1e-15, rtol=0.0):
        return p_valid.copy()

    clipped = np.clip(p_valid, 1e-15, 1.0)
    scaled_log_p = np.log(clipped) / float(temperature)
    p_cal = softmax(scaled_log_p, axis=1)
    return validate_predicted_probabilities(p_cal, n_expected=len(p_valid))


class TemperatureScaler:
    """
    Post-hoc temperature scaling model fitted by minimising mean log loss with respect
    to u = log(T) using scipy.optimize.minimize (L-BFGS-B with exact analytic gradient).
    """

    def __init__(
        self,
        log_t_bounds: tuple[float, float] = (-4.0, 4.0),
    ) -> None:
        self.log_t_bounds = (float(log_t_bounds[0]), float(log_t_bounds[1]))
        self.temperature_: float = 1.0
        self.log_temperature_: float = 0.0
        self.train_log_loss_uncalibrated_: float = float("nan")
        self.train_log_loss_calibrated_: float = float("nan")
        self.meta_seasons_: list[str] = []
        self.is_fitted_: bool = False

    def fit(
        self,
        probs: np.ndarray,
        y_ftr: Sequence[str] | np.ndarray,
        meta_seasons: Sequence[str] | None = None,
    ) -> TemperatureScaler:
        """
        Fit T > 0 (via u = log T) by minimising mean log loss on `probs` and `y_ftr`.
        """
        p_valid = validate_predicted_probabilities(np.asarray(probs, dtype=np.float64))
        n_matches = len(p_valid)
        if n_matches == 0:
            raise ValueError("probs cannot be empty when fitting TemperatureScaler.")

        y_arr = np.asarray(y_ftr, dtype=str)
        y_idx = encode_labels(pd.Series(y_arr))
        if len(y_idx) != n_matches:
            raise ValueError(f"y_ftr length {len(y_idx)} != probs length {n_matches}")

        log_p = np.log(np.clip(p_valid, 1e-15, 1.0))
        row_arange = np.arange(n_matches)
        log_p_true = log_p[row_arange, y_idx]

        def nll_and_grad(u_arr: np.ndarray) -> tuple[float, np.ndarray]:
            u = float(u_arr[0])
            inv_t = float(np.exp(-u))  # beta = 1 / T
            z = inv_t * log_p
            q = softmax(z, axis=1)
            q_true = np.clip(q[row_arange, y_idx], 1e-15, 1.0)
            loss = -float(np.mean(np.log(q_true)))

            # d(loss)/du = (inv_t / N) * sum_i (log_p_{i, y_i} - sum_c q_{i, c} * log_p_{i, c})
            expected_log_p = np.sum(q * log_p, axis=1)
            grad_u = float(inv_t * np.mean(log_p_true - expected_log_p))
            return loss, np.array([grad_u], dtype=np.float64)

        res = minimize(
            nll_and_grad,
            x0=np.array([0.0], dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            bounds=[self.log_t_bounds],
            options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 200},
        )

        u_opt = float(res.x[0])
        t_opt = float(np.exp(u_opt))

        self.log_temperature_ = u_opt
        self.temperature_ = t_opt
        self.train_log_loss_uncalibrated_ = float(log_loss(p_valid, y_arr))
        p_cal = apply_temperature_scaling(p_valid, t_opt)
        self.train_log_loss_calibrated_ = float(log_loss(p_cal, y_arr))
        if meta_seasons is not None:
            self.meta_seasons_ = sorted(set(str(s) for s in meta_seasons))
        self.is_fitted_ = True
        return self

    def predict_proba(self, probs: np.ndarray) -> np.ndarray:
        """
        Apply fitted temperature T to `probs`. Never reads match outcomes.
        """
        if not self.is_fitted_:
            raise RuntimeError("TemperatureScaler must be fitted before calling predict_proba.")
        return apply_temperature_scaling(probs, self.temperature_)


def fit_and_predict_walkforward_temperature_scaling(
    matches_core: pd.DataFrame,
    ladder_df: pd.DataFrame,
    headline_kernel: str = "simple_average",
    calibrated_kernel: str = "simple_average_temp",
    target_seasons: Sequence[str] = CALIBRATED_TARGET_SEASONS,
    output_path: str | Path | None = LADDER_CAL_PATH,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """
    Step 1: For each target season t from 2011/12 to 2017/18, fit temperature T on
    headline ensemble predictions of seasons strictly earlier than t (2010/11 to t-1),
    apply T to season t, validate with `validate_predictions`, and write
    `data/predictions/ladder_calibrated.parquet`.
    """
    assert_selection_allowed(target_seasons)
    if set(target_seasons).intersection(set(FINAL_TEST_SEASONS)):
        raise ValueError("Cannot run Phase 6b calibration on FINAL_TEST_SEASONS.")

    headline_df = ladder_df[
        (ladder_df["model"] == "ensemble") & (ladder_df["kernel"] == headline_kernel)
    ].copy()
    if headline_df.empty:
        raise ValueError(f"No predictions found in ladder_df for ('ensemble', '{headline_kernel}').")

    available_seasons = sorted(str(s) for s in headline_df["season"].unique())

    cal_frames: list[pd.DataFrame] = []
    temp_records: list[dict[str, Any]] = []

    for t_season in target_seasons:
        prior_seasons = [s for s in available_seasons if s < str(t_season)]
        if not prior_seasons:
            raise ValueError(f"No prior ensemble seasons available before target season '{t_season}'.")

        meta_matches = matches_core[matches_core["season"].isin(prior_seasons)].copy()
        target_matches = matches_core[matches_core["season"] == t_season].copy()
        verified_prior = verify_strict_meta_temporal_split(
            meta_matches, target_matches, target_season=t_season
        )

        meta_preds = meta_matches[["match_id", "season", "FTR"]].merge(
            headline_df[headline_df["season"].isin(verified_prior)][["match_id", "pH", "pD", "pA"]],
            on="match_id",
        )
        target_preds = target_matches[["match_id", "season"]].merge(
            headline_df[headline_df["season"] == t_season][["match_id", "pH", "pD", "pA"]],
            on="match_id",
        )

        p_meta = meta_preds[["pH", "pD", "pA"]].to_numpy(dtype=np.float64)
        y_meta = meta_preds["FTR"].to_numpy(dtype=str)
        p_target = target_preds[["pH", "pD", "pA"]].to_numpy(dtype=np.float64)

        scaler = TemperatureScaler().fit(p_meta, y_meta, meta_seasons=verified_prior)
        p_cal = scaler.predict_proba(p_target)

        cal_frames.append(pd.DataFrame({
            "season": target_preds["season"].to_numpy(),
            "match_id": target_preds["match_id"].to_numpy(),
            "model": "ensemble",
            "kernel": calibrated_kernel,
            "pH": p_cal[:, 0],
            "pD": p_cal[:, 1],
            "pA": p_cal[:, 2],
            "temperature": float(scaler.temperature_),
        }))
        temp_records.append({
            "target_season": str(t_season),
            "meta_seasons_range": f"{verified_prior[0]}–{verified_prior[-1]}",
            "n_meta_seasons": len(verified_prior),
            "n_meta_matches": len(meta_preds),
            "temperature": round(float(scaler.temperature_), 6),
            "log_temperature": round(float(scaler.log_temperature_), 6),
            "meta_train_log_loss_uncalibrated": round(float(scaler.train_log_loss_uncalibrated_), 6),
            "meta_train_log_loss_calibrated": round(float(scaler.train_log_loss_calibrated_), 6),
        })

    cal_df = pd.concat(cal_frames, ignore_index=True)
    validate_predictions(cal_df, matches_core=matches_core)

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cal_df.to_parquet(out_p, index=False)

    return cal_df, temp_records


def compute_max_prob(probs: np.ndarray) -> np.ndarray:
    """
    Confidence measure (1): max_prob = max_c p_c across the 3 outcomes [pH, pD, pA].
    """
    p_valid = validate_predicted_probabilities(np.asarray(probs, dtype=np.float64))
    return np.max(p_valid, axis=1)


def compute_entropy(probs: np.ndarray) -> np.ndarray:
    """
    Confidence/uncertainty measure (2): Shannon entropy -sum_c p_c * ln(p_c) in [0, ln(3)].
    Handles p_c == 0 via the continuous limit 0 * ln(0) = 0.
    """
    p_valid = validate_predicted_probabilities(np.asarray(probs, dtype=np.float64))
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(p_valid > 0.0, np.log(p_valid), 0.0)
        ent = -np.sum(np.where(p_valid > 0.0, p_valid * log_p, 0.0), axis=1)
    return np.clip(ent, 0.0, float(np.log(3.0)))


def compute_disagreement(
    learner_prob_tensor: np.ndarray,
    ensemble_probs: np.ndarray | None = None,
) -> np.ndarray:
    """
    Confidence/uncertainty measure (3): For each match, the mean over the M=5 base learners
    of the total variation distance between learner m's probability vector and the
    equal-weight ensemble probability vector:
        disagreement_i = (1 / M) * sum_{m=1}^{M} 0.5 * sum_{c in {H, D, A}} |p_{i,m,c} - p_bar_{i,c}|
    Never reads match outcomes.
    """
    tensor = np.asarray(learner_prob_tensor, dtype=np.float64)
    if tensor.ndim != 3 or tensor.shape[2] != 3:
        raise ValueError(f"learner_prob_tensor must have shape (n, M, 3), got {tensor.shape}")
    if len(tensor) == 0:
        return np.empty(0, dtype=np.float64)

    for m_idx in range(tensor.shape[1]):
        validate_predicted_probabilities(tensor[:, m_idx, :], n_expected=len(tensor))

    if ensemble_probs is None:
        p_bar = np.mean(tensor, axis=1)
    else:
        p_bar = validate_predicted_probabilities(
            np.asarray(ensemble_probs, dtype=np.float64), n_expected=len(tensor)
        )

    tv_per_learner = 0.5 * np.sum(np.abs(tensor - p_bar[:, None, :]), axis=2)
    return np.mean(tv_per_learner, axis=1)


def apply_calibration_rule(
    uncalibrated_log_loss_per_match: np.ndarray,
    calibrated_log_loss_per_match: np.ndarray,
    fitted_temperatures: list[dict[str, Any]] | None = None,
    rule_path: str | Path = CALIBRATION_RULE_YAML,
) -> dict[str, Any]:
    """
    Apply the pre-registered calibration selection rule from configs/calibration_rule.yaml by code:
    Temperature scaling is adopted only if the paired bootstrap 95% confidence interval of
    (calibrated minus uncalibrated) per-match log loss on the 1,900 development matches
    lies entirely below zero (ci_95_upper < 0.0). Otherwise, the headline combiner stays
    uncalibrated.
    """
    p = Path(rule_path)
    if not p.exists():
        raise FileNotFoundError(f"Pre-registered calibration rule not found at {p}")
    with open(p, "r", encoding="utf-8") as f:
        rule_cfg = yaml.safe_load(f)

    params = rule_cfg["parameters"]
    selection_seasons = params["selection_seasons"]
    assert_selection_allowed(selection_seasons)
    if set(selection_seasons).intersection(set(FINAL_TEST_SEASONS)):
        raise ValueError("Cannot run calibration selection on FINAL_TEST_SEASONS.")

    n_boot = int(params.get("bootstrap_resamples", 2000))
    uncal_arr = np.asarray(uncalibrated_log_loss_per_match, dtype=np.float64)
    cal_arr = np.asarray(calibrated_log_loss_per_match, dtype=np.float64)

    uncal_mean = float(np.mean(uncal_arr))
    cal_mean = float(np.mean(cal_arr))
    m_diff, ci_l, ci_u = paired_bootstrap_ci(cal_arr, uncal_arr, n_boot=n_boot)
    adopted = bool(ci_u < 0.0)

    uncal_kernel = str(params["uncalibrated_kernel"])
    cal_kernel = str(params["calibrated_kernel"])
    chosen_kernel = cal_kernel if adopted else uncal_kernel
    chosen_status = "temperature_scaling" if adopted else "uncalibrated"
    chosen_ll = cal_mean if adopted else uncal_mean

    if adopted:
        reason = (
            f"Adopted temperature scaling ('{cal_kernel}', pooled dev log loss {cal_mean:.6f} vs "
            f"uncalibrated {uncal_mean:.6f}): paired bootstrap 95% CI [{ci_l:+.6f}, {ci_u:+.6f}] "
            f"of (calibrated minus uncalibrated log loss) lies strictly below zero."
        )
    else:
        reason = (
            f"Retained uncalibrated headline '{uncal_kernel}' (pooled dev log loss {uncal_mean:.6f} vs "
            f"temperature-scaled {cal_mean:.6f}): paired bootstrap 95% CI [{ci_l:+.6f}, {ci_u:+.6f}] "
            f"of (calibrated minus uncalibrated log loss, mean diff {m_diff:+.6f}) does not lie "
            f"strictly below zero."
        )

    payload: dict[str, Any] = {
        "calibration_rule_source": str(p),
        "selection_seasons": list(selection_seasons),
        "selection_metric": "log_loss",
        "adopted_temperature_scaling": adopted,
        "chosen_calibration": chosen_status,
        "chosen_headline_model": "ensemble",
        "chosen_headline_kernel": chosen_kernel,
        "chosen_pooled_dev_log_loss": round(chosen_ll, 6),
        "comparison": {
            "uncalibrated_pooled_dev_log_loss": round(uncal_mean, 6),
            "calibrated_pooled_dev_log_loss": round(cal_mean, 6),
            "mean_log_loss_diff_cal_minus_uncal": round(float(m_diff), 6),
            "ci_95_lower": round(float(ci_l), 6),
            "ci_95_upper": round(float(ci_u), 6),
            "ci_strictly_below_zero": adopted,
        },
        "reason": reason,
    }
    if fitted_temperatures is not None:
        payload["fitted_temperatures_by_season"] = fitted_temperatures

    return payload
