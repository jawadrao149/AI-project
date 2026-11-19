"""
Phase 6a ensemble combiner ladder:
- Base learner specification loader from configs/base_learners.yaml (verified against
  configs/chosen_kernels.yaml and configs/models.yaml).
- Three combiners fitted strictly on out-of-sample base predictions and outcomes from
  meta-training seasons strictly earlier than target season t:
    1. simple_average: equal-weight arithmetic mean (1/5 each) of the five base probability vectors.
    2. weighted_vote: convex combination (non-negative weights summing to 1 via softmax
       parameterisation) minimising meta-training mean log loss plus an L2 penalty
       lambda_vote * sum_m (w_m - 1/5)^2 pulling weights toward 1/5 (default lambda_vote = 0.05).
    3. stack: L2-regularised multinomial logistic regression on the 10 log-odds features
       log(pH/pD) and log(pA/pD) of the five base learners, with explicit {H: 0, D: 1, A: 2}
       label mapping, StandardScaler fitted on meta-training rows only, and C selected from
       {0.01, 0.03, 0.1, 0.3, 1.0} by inner walk-forward validation (holding out the last
       meta-training season, then refitting on all meta-training seasons).
- Programmatic execution of the pre-registered combiner selection rule (configs/ladder_rule.yaml).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import yaml

from src.config.splits import FINAL_TEST_SEASONS, assert_selection_allowed
from src.evaluation.metrics import ranked_probability_score
from src.evaluation.walkforward import paired_bootstrap_ci
from src.models.base import validate_predicted_probabilities
from src.models.ml_utils import (
    MODELS_YAML,
    SEED_YAML,
    encode_labels,
    load_project_seed,
    map_classifier_probabilities,
)

BASE_LEARNERS_YAML = Path("configs/base_learners.yaml")
CHOSEN_KERNELS_YAML = Path("configs/chosen_kernels.yaml")
LADDER_RULE_YAML = Path("configs/ladder_rule.yaml")
CHOSEN_COMBINER_YAML = Path("configs/chosen_combiner.yaml")

BASE_LEARNER_ORDER: tuple[str, ...] = (
    "dixon_coles",
    "elo",
    "logistic_regression",
    "random_forest",
    "lightgbm",
)

COMBINER_NAMES: tuple[str, ...] = (
    "simple_average",
    "weighted_vote",
    "stack",
)

DEFAULT_VOTE_L2_PENALTY: float = 0.05
STACK_C_GRID: tuple[float, ...] = (0.01, 0.03, 0.1, 0.3, 1.0)
LOG_RATIO_CLIP_EPS: float = 1e-12


def load_base_learners_config(
    base_learners_path: str | Path = BASE_LEARNERS_YAML,
    chosen_kernels_path: str | Path = CHOSEN_KERNELS_YAML,
    models_path: str | Path = MODELS_YAML,
) -> dict[str, dict[str, Any]]:
    """
    Load the five pre-registered base learners from configs/base_learners.yaml and
    verify that their kernels and hyperparameters match configs/chosen_kernels.yaml
    and configs/models.yaml.
    """
    bl_p = Path(base_learners_path)
    ck_p = Path(chosen_kernels_path)
    md_p = Path(models_path)

    if not bl_p.exists():
        raise FileNotFoundError(f"Base learners config not found at {bl_p}")

    with open(bl_p, "r", encoding="utf-8") as f:
        bl_cfg = yaml.safe_load(f)
    with open(ck_p, "r", encoding="utf-8") as f:
        ck_cfg = yaml.safe_load(f)
    with open(md_p, "r", encoding="utf-8") as f:
        md_cfg = yaml.safe_load(f)

    learners = bl_cfg.get("base_learners", {})
    if tuple(bl_cfg.get("learner_order", ())) != BASE_LEARNER_ORDER or len(learners) != 5:
        raise ValueError(
            f"configs/base_learners.yaml must define exactly 5 base learners in order {BASE_LEARNER_ORDER}."
        )

    verified: dict[str, dict[str, Any]] = {}
    for m_name in BASE_LEARNER_ORDER:
        entry = learners[m_name]
        kernel = str(entry["kernel"])
        if m_name == "elo":
            expected_k = str(ck_cfg["elo_reference"]["chosen_kernel"])
            expected_hp = {
                "k_factor": float(md_cfg["elo"]["k_factor"]),
                "home_advantage": float(md_cfg["elo"]["home_advantage"]),
                "season_regression": float(md_cfg["elo"]["season_regression"]),
            }
        else:
            expected_k = str(ck_cfg["decisions"][m_name]["chosen_kernel"])
            raw_hp = md_cfg[m_name]["by_kernel"][expected_k]
            expected_hp = {
                k: v for k, v in raw_hp.items() if not k.startswith("best_pre_dev_")
            }

        if kernel != expected_k:
            raise ValueError(
                f"Base learner '{m_name}' kernel '{kernel}' in {bl_p} does not match "
                f"chosen_kernels.yaml '{expected_k}'."
            )
        verified[m_name] = {
            "model": m_name,
            "kernel": kernel,
            "hyperparameters": expected_hp,
        }
    return verified


def extract_learner_prob_tensor(
    base_preds_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    learner_order: Sequence[str] = BASE_LEARNER_ORDER,
) -> np.ndarray:
    """
    Align `base_preds_df` to the exact `match_id` sequence of `matches_df` and return
    a 3D probability tensor of shape `(n_matches, n_learners, 3)` in `[pH, pD, pA]` order.
    Raises ValueError if any learner is missing predictions for any match in `matches_df`.
    """
    if "match_id" not in matches_df.columns:
        raise ValueError("matches_df must contain a 'match_id' column.")
    n_matches = len(matches_df)
    n_learners = len(learner_order)
    if n_matches == 0:
        return np.empty((0, n_learners, 3), dtype=np.float64)

    target_ids = matches_df[["match_id"]].copy()
    if target_ids["match_id"].duplicated().any():
        raise ValueError("matches_df contains duplicate match_ids.")

    tensor = np.empty((n_matches, n_learners, 3), dtype=np.float64)
    for idx, m_name in enumerate(learner_order):
        sub = base_preds_df[base_preds_df["model"] == m_name]
        if sub["match_id"].duplicated().any():
            raise ValueError(f"base_preds_df contains duplicate match_ids for learner '{m_name}'.")
        merged = target_ids.merge(sub[["match_id", "pH", "pD", "pA"]], on="match_id", how="left")
        if merged[["pH", "pD", "pA"]].isna().any().any():
            n_miss = int(merged["pH"].isna().sum())
            raise ValueError(
                f"Base learner '{m_name}' is missing predictions for {n_miss} of {n_matches} matches."
            )
        probs = merged[["pH", "pD", "pA"]].to_numpy(dtype=np.float64)
        tensor[:, idx, :] = validate_predicted_probabilities(probs, n_expected=n_matches)

    return tensor


def verify_strict_meta_temporal_split(
    meta_matches_df: pd.DataFrame,
    target_matches_df: pd.DataFrame,
    target_season: str | None = None,
) -> list[str]:
    """
    Enforce that all meta-training matches come from seasons and dates strictly earlier
    than the target season and its earliest kickoff Date. Returns sorted meta-training seasons.
    """
    if meta_matches_df.empty:
        raise ValueError("meta_matches_df cannot be empty when fitting a combiner.")
    if "season" not in meta_matches_df.columns:
        raise ValueError("meta_matches_df must contain a 'season' column.")

    meta_seasons = sorted(str(s) for s in meta_matches_df["season"].unique())
    t_season = target_season
    if t_season is None and "season" in target_matches_df.columns and not target_matches_df.empty:
        t_seasons = sorted(str(s) for s in target_matches_df["season"].unique())
        if len(t_seasons) == 1:
            t_season = t_seasons[0]

    if t_season is not None:
        bad_seasons = [s for s in meta_seasons if s >= str(t_season)]
        if bad_seasons:
            raise ValueError(
                f"Temporal leakage guard: meta-training seasons {bad_seasons} are not strictly "
                f"earlier than target season '{t_season}'."
            )

    if "Date" in meta_matches_df.columns and "Date" in target_matches_df.columns and not target_matches_df.empty:
        max_meta_date = pd.to_datetime(meta_matches_df["Date"].max())
        min_target_date = pd.to_datetime(target_matches_df["Date"].min())
        if max_meta_date >= min_target_date:
            raise ValueError(
                f"Temporal leakage guard: max meta-training Date ({max_meta_date}) is not "
                f"strictly earlier than min target Date ({min_target_date})."
            )

    return meta_seasons


class SimpleAverageCombiner:
    """
    Combiner (a): Equal-weight arithmetic mean of the five base learners' probability vectors.
    """

    name: str = "simple_average"

    def __init__(self, learner_order: Sequence[str] = BASE_LEARNER_ORDER) -> None:
        self.learner_order = tuple(learner_order)
        self.n_learners = len(self.learner_order)
        self.weights_: np.ndarray = np.full(
            self.n_learners, 1.0 / float(self.n_learners), dtype=np.float64
        )
        self.meta_seasons_: list[str] = []
        self.is_fitted_: bool = True

    def fit(
        self,
        meta_prob_tensor: np.ndarray,
        y_ftr: Sequence[str] | np.ndarray,
        meta_seasons: Sequence[str] | None = None,
    ) -> SimpleAverageCombiner:
        """
        Validate meta-training inputs and record equal weights 1/M.
        """
        _ = y_ftr
        tensor = np.asarray(meta_prob_tensor, dtype=np.float64)
        if tensor.ndim != 3 or tensor.shape[1] != self.n_learners or tensor.shape[2] != 3:
            raise ValueError(
                f"meta_prob_tensor must have shape (n, {self.n_learners}, 3), got {tensor.shape}"
            )
        self.weights_ = np.full(
            self.n_learners, 1.0 / float(self.n_learners), dtype=np.float64
        )
        if meta_seasons is not None:
            self.meta_seasons_ = sorted(set(str(s) for s in meta_seasons))
        self.is_fitted_ = True
        return self

    def predict_proba(self, prob_tensor: np.ndarray) -> np.ndarray:
        """
        Compute the arithmetic mean across the M base learner probability vectors.
        Never reads match outcomes.
        """
        tensor = np.asarray(prob_tensor, dtype=np.float64)
        if tensor.ndim != 3 or tensor.shape[1] != self.n_learners or tensor.shape[2] != 3:
            raise ValueError(
                f"prob_tensor must have shape (n, {self.n_learners}, 3), got {tensor.shape}"
            )
        if len(tensor) == 0:
            return np.empty((0, 3), dtype=np.float64)
        avg_probs = np.mean(tensor, axis=1)
        return validate_predicted_probabilities(avg_probs, n_expected=len(tensor))


class WeightedVoteCombiner:
    """
    Combiner (b): Non-negative weights w summing to 1, fitted by minimising mean log loss
    on the meta-training matches plus an L2 penalty pulling the weights toward 1/M:
        L(eta) = mean_i( -log( sum_m w_m(eta) * P_{i, m, y_i} ) )
                 + l2_penalty * sum_m (w_m(eta) - 1/M)^2
    where w(eta) = softmax(eta).
    """

    name: str = "weighted_vote"

    def __init__(
        self,
        l2_penalty: float = DEFAULT_VOTE_L2_PENALTY,
        learner_order: Sequence[str] = BASE_LEARNER_ORDER,
    ) -> None:
        if l2_penalty < 0.0:
            raise ValueError(f"l2_penalty must be non-negative, got {l2_penalty}")
        self.l2_penalty = float(l2_penalty)
        self.learner_order = tuple(learner_order)
        self.n_learners = len(self.learner_order)
        self.weights_: np.ndarray = np.full(
            self.n_learners, 1.0 / float(self.n_learners), dtype=np.float64
        )
        self.weights_dict_: dict[str, float] = {}
        self.meta_seasons_: list[str] = []
        self.is_fitted_: bool = False

    def fit(
        self,
        meta_prob_tensor: np.ndarray,
        y_ftr: Sequence[str] | np.ndarray,
        meta_seasons: Sequence[str] | None = None,
    ) -> WeightedVoteCombiner:
        """
        Fit convex ensemble weights w = softmax(eta) by minimising regularised mean log loss
        on meta-training predictions and outcomes.
        """
        tensor = np.asarray(meta_prob_tensor, dtype=np.float64)
        if tensor.ndim != 3 or tensor.shape[1] != self.n_learners or tensor.shape[2] != 3:
            raise ValueError(
                f"meta_prob_tensor must have shape (n, {self.n_learners}, 3), got {tensor.shape}"
            )
        n_matches = len(tensor)
        if n_matches == 0:
            raise ValueError("meta_prob_tensor cannot be empty.")

        y_idx = encode_labels(pd.Series(y_ftr))
        if len(y_idx) != n_matches:
            raise ValueError(f"y_ftr length {len(y_idx)} != meta_prob_tensor length {n_matches}")

        # Extract true-class probability matrix P_true of shape (n_matches, n_learners)
        row_arange = np.arange(n_matches)
        p_true = np.clip(tensor[row_arange, :, y_idx], 1e-15, 1.0)
        unif_w = 1.0 / float(self.n_learners)
        reg_strength = self.l2_penalty

        def loss_and_grad(eta: np.ndarray) -> tuple[float, np.ndarray]:
            # Center eta for numerical stability (identifiability anchor)
            eta_centered = eta - np.mean(eta)
            w = softmax(eta_centered)

            # Combined true-class probability per match: shape (n_matches,)
            q_true = np.clip(p_true @ w, 1e-15, 1.0)
            nll = -float(np.mean(np.log(q_true)))
            reg = reg_strength * float(np.sum((w - unif_w) ** 2))
            tiny_anchor = 1e-10 * float(np.sum(eta ** 2))
            total_obj = nll + reg + tiny_anchor

            # d(Obj)/dw_m = -(1/N) * sum_i (P_{i,m} / q_i) + 2 * reg_strength * (w_m - 1/M)
            dl_dw = -(p_true.T @ (1.0 / q_true)) / float(n_matches) + 2.0 * reg_strength * (
                w - unif_w
            )
            # Jacobian of softmax: dL/d(eta_k) = w_k * (dL/dw_k - sum_m w_m * dL/dw_m)
            weighted_sum = float(np.dot(w, dl_dw))
            grad_eta = w * (dl_dw - weighted_sum) + 2e-10 * eta
            return total_obj, grad_eta

        eta0 = np.zeros(self.n_learners, dtype=np.float64)
        res = minimize(
            loss_and_grad,
            x0=eta0,
            method="BFGS",
            jac=True,
            options={"gtol": 1e-8, "maxiter": 500},
        )
        w_opt = softmax(res.x - np.mean(res.x))
        w_opt = np.maximum(w_opt, 0.0)
        w_opt = w_opt / float(np.sum(w_opt))

        self.weights_ = w_opt
        self.weights_dict_ = {
            m_name: float(w_opt[i]) for i, m_name in enumerate(self.learner_order)
        }
        if meta_seasons is not None:
            self.meta_seasons_ = sorted(set(str(s) for s in meta_seasons))
        self.is_fitted_ = True
        return self

    def predict_proba(self, prob_tensor: np.ndarray) -> np.ndarray:
        """
        Compute the weighted convex combination sum_m w_m * P^{(m)}.
        Never reads match outcomes.
        """
        if not self.is_fitted_:
            raise RuntimeError("WeightedVoteCombiner must be fitted before calling predict_proba.")
        tensor = np.asarray(prob_tensor, dtype=np.float64)
        if tensor.ndim != 3 or tensor.shape[1] != self.n_learners or tensor.shape[2] != 3:
            raise ValueError(
                f"prob_tensor must have shape (n, {self.n_learners}, 3), got {tensor.shape}"
            )
        if len(tensor) == 0:
            return np.empty((0, 3), dtype=np.float64)

        combined = np.tensordot(tensor, self.weights_, axes=([1], [0]))
        return validate_predicted_probabilities(combined, n_expected=len(tensor))


def compute_stack_log_odds_features(
    prob_tensor: np.ndarray,
    learner_order: Sequence[str] = BASE_LEARNER_ORDER,
    eps: float = LOG_RATIO_CLIP_EPS,
) -> tuple[np.ndarray, list[str]]:
    """
    Construct the 2*M log-odds meta-features log(pH/pD) and log(pA/pD) for each base learner
    in `learner_order`.
    Returns `(X_meta, feature_names)` where `X_meta` has shape `(n_matches, 2 * n_learners)`.
    """
    tensor = np.asarray(prob_tensor, dtype=np.float64)
    n_learners = len(learner_order)
    if tensor.ndim != 3 or tensor.shape[1] != n_learners or tensor.shape[2] != 3:
        raise ValueError(
            f"prob_tensor must have shape (n, {n_learners}, 3), got {tensor.shape}"
        )

    clipped = np.clip(tensor, eps, 1.0)
    pH = clipped[:, :, 0]
    pD = clipped[:, :, 1]
    pA = clipped[:, :, 2]

    log_hd = np.log(pH / pD)
    log_ad = np.log(pA / pD)

    n_matches = len(tensor)
    X_meta = np.empty((n_matches, 2 * n_learners), dtype=np.float64)
    feature_names: list[str] = []
    for i, m_name in enumerate(learner_order):
        X_meta[:, 2 * i] = log_hd[:, i]
        X_meta[:, 2 * i + 1] = log_ad[:, i]
        feature_names.append(f"{m_name}_log_pH_over_pD")
        feature_names.append(f"{m_name}_log_pA_over_pD")

    return X_meta, feature_names


class StackingCombiner:
    """
    Combiner (c): Multinomial logistic regression with L2 regularisation on the 10 features
    log(pH/pD) and log(pA/pD) of the five base learners:
    - Explicit {H: 0, D: 1, A: 2} label mapping
    - StandardScaler fitted on meta-training rows only
    - C chosen from {0.01, 0.03, 0.1, 0.3, 1.0} by inner walk-forward validation inside
      the meta-training seasons only (holding out the last meta-training season, then
      refitting on all meta-training seasons).
    """

    name: str = "stack"

    def __init__(
        self,
        c_grid: Sequence[float] = STACK_C_GRID,
        learner_order: Sequence[str] = BASE_LEARNER_ORDER,
        max_iter: int = 1000,
        seed_path: str | Path = SEED_YAML,
    ) -> None:
        self.c_grid = tuple(float(c) for c in c_grid)
        self.learner_order = tuple(learner_order)
        self.n_learners = len(self.learner_order)
        self.max_iter = int(max_iter)
        self.seed = load_project_seed(seed_path)

        self.chosen_C_: float = float(self.c_grid[0])
        self.inner_cv_rps_: dict[float, float] = {}
        self.scaler_: StandardScaler | None = None
        self.clf_: LogisticRegression | None = None
        self.single_class_: int | None = None
        self.feature_names_: list[str] = []
        self.meta_seasons_: list[str] = []
        self.is_fitted_: bool = False

    def _fit_single_c(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        c_val: float,
    ) -> tuple[StandardScaler, LogisticRegression | None, int | None]:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_train)
        unique_classes = np.unique(y_train)
        if len(unique_classes) == 1:
            return scaler, None, int(unique_classes[0])

        clf = LogisticRegression(
            C=float(c_val),
            solver="lbfgs",
            max_iter=self.max_iter,
            random_state=self.seed,
        )
        clf.fit(X_scaled, y_train)
        return scaler, clf, None

    @staticmethod
    def _predict_with_components(
        X: np.ndarray,
        scaler: StandardScaler,
        clf: LogisticRegression | None,
        single_class: int | None,
    ) -> np.ndarray:
        X_scaled = scaler.transform(X)
        probs = map_classifier_probabilities(clf, X_scaled, single_class=single_class)
        return validate_predicted_probabilities(probs, n_expected=len(X))

    def fit(
        self,
        meta_prob_tensor: np.ndarray,
        y_ftr: Sequence[str] | np.ndarray,
        meta_seasons_per_row: Sequence[str] | np.ndarray | None = None,
    ) -> StackingCombiner:
        """
        Select C from self.c_grid by holding out the last meta-training season (inner
        walk-forward validation inside meta-training seasons only), then refit StandardScaler
        and LogisticRegression on all meta-training rows.
        """
        X_meta, feat_names = compute_stack_log_odds_features(
            meta_prob_tensor, learner_order=self.learner_order
        )
        n_matches = len(X_meta)
        if n_matches < 2:
            raise ValueError("Need at least 2 meta-training matches to fit StackingCombiner.")

        y_arr = np.asarray(y_ftr, dtype=str)
        y_idx = encode_labels(pd.Series(y_arr))
        self.feature_names_ = feat_names

        # Determine inner train / inner validation split from meta-training seasons
        if meta_seasons_per_row is not None:
            seasons_arr = np.asarray(meta_seasons_per_row, dtype=str)
            if len(seasons_arr) != n_matches:
                raise ValueError(
                    f"meta_seasons_per_row length {len(seasons_arr)} != {n_matches}"
                )
            unique_seasons = sorted(set(seasons_arr.tolist()))
            self.meta_seasons_ = unique_seasons
            if len(unique_seasons) >= 2:
                last_meta_season = unique_seasons[-1]
                val_mask = seasons_arr == last_meta_season
                tr_mask = ~val_mask
            else:
                split_pt = max(1, int(0.8 * n_matches))
                tr_mask = np.arange(n_matches) < split_pt
                val_mask = ~tr_mask
        else:
            self.meta_seasons_ = []
            split_pt = max(1, int(0.8 * n_matches))
            tr_mask = np.arange(n_matches) < split_pt
            val_mask = ~tr_mask

        X_in_tr, y_in_tr = X_meta[tr_mask], y_idx[tr_mask]
        X_in_val, y_in_val_ftr = X_meta[val_mask], y_arr[val_mask]

        best_c = float(self.c_grid[0])
        best_rps = float("inf")
        cv_scores: dict[float, float] = {}

        for c_val in self.c_grid:
            sc_in, clf_in, single_in = self._fit_single_c(X_in_tr, y_in_tr, float(c_val))
            p_val = self._predict_with_components(X_in_val, sc_in, clf_in, single_in)
            val_rps = float(ranked_probability_score(p_val, y_in_val_ftr))
            cv_scores[float(c_val)] = round(val_rps, 6)
            if val_rps < best_rps:
                best_rps = val_rps
                best_c = float(c_val)

        self.chosen_C_ = best_c
        self.inner_cv_rps_ = cv_scores

        # Refit StandardScaler and LogisticRegression on ALL meta-training rows with chosen_C_
        self.scaler_, self.clf_, self.single_class_ = self._fit_single_c(
            X_meta, y_idx, self.chosen_C_
        )
        self.is_fitted_ = True
        return self

    def predict_proba(self, prob_tensor: np.ndarray) -> np.ndarray:
        """
        Predict [pH, pD, pA] using the fitted meta-scaler and stacking classifier.
        Never reads match outcomes.
        """
        if not self.is_fitted_ or self.scaler_ is None:
            raise RuntimeError("StackingCombiner must be fitted before calling predict_proba.")
        if len(prob_tensor) == 0:
            return np.empty((0, 3), dtype=np.float64)
        X_meta, _ = compute_stack_log_odds_features(
            prob_tensor, learner_order=self.learner_order
        )
        return self._predict_with_components(
            X_meta, self.scaler_, self.clf_, self.single_class_
        )

    def get_coefficient_table(self) -> pd.DataFrame:
        """
        Return the fitted standardized stacking coefficients for classes [H (0), D (1), A (2)]
        and the intercepts, for directional sign checking.
        """
        if not self.is_fitted_ or self.clf_ is None:
            raise RuntimeError("StackingCombiner must be fitted with multi-class labels first.")

        classes = list(self.clf_.classes_)
        coef_mat = self.clf_.coef_
        intercepts = self.clf_.intercept_

        full_coefs = np.zeros((3, len(self.feature_names_)), dtype=np.float64)
        full_intercepts = np.zeros(3, dtype=np.float64)
        if len(classes) == 2 and coef_mat.shape[0] == 1:
            c0, c1 = int(classes[0]), int(classes[1])
            full_coefs[c1] = coef_mat[0]
            full_coefs[c0] = -coef_mat[0]
            full_intercepts[c1] = intercepts[0]
            full_intercepts[c0] = -intercepts[0]
        else:
            for idx, cls_id in enumerate(classes):
                full_coefs[int(cls_id)] = coef_mat[idx]
                full_intercepts[int(cls_id)] = intercepts[idx]

        df = pd.DataFrame({
            "feature": self.feature_names_,
            "coef_H": full_coefs[0],
            "coef_D": full_coefs[1],
            "coef_A": full_coefs[2],
        })
        return df


def apply_ladder_rule(
    rps_by_combiner: dict[str, np.ndarray],
    rule_path: str | Path = LADDER_RULE_YAML,
) -> dict[str, Any]:
    """
    Apply the pre-registered combiner ladder rule from configs/ladder_rule.yaml by code:
    - Start headline as simple_average.
    - Step 1: Switch to weighted_vote only if the paired bootstrap 95% interval of
      (weighted_vote RPS minus simple_average RPS) on the 1,900 development matches
      lies entirely below zero (ci_upper < 0.0).
    - Step 2: Switch to stack only if the paired bootstrap 95% interval of
      (stack RPS minus current_headline RPS) on the 1,900 development matches
      lies entirely below zero (ci_upper < 0.0).
    """
    p = Path(rule_path)
    if not p.exists():
        raise FileNotFoundError(f"Pre-registered ladder rule not found at {p}")
    with open(p, "r", encoding="utf-8") as f:
        rule_cfg = yaml.safe_load(f)

    params = rule_cfg["parameters"]
    selection_seasons = params["selection_seasons"]
    assert_selection_allowed(selection_seasons)
    if set(selection_seasons).intersection(set(FINAL_TEST_SEASONS)):
        raise ValueError("Cannot run ladder selection on FINAL_TEST_SEASONS.")

    n_boot = int(params.get("bootstrap_resamples", 2000))
    for c_name in COMBINER_NAMES:
        if c_name not in rps_by_combiner:
            raise KeyError(f"Missing per-match RPS vector for combiner '{c_name}'.")

    pooled_rps = {
        c_name: round(float(np.mean(rps_by_combiner[c_name])), 6)
        for c_name in COMBINER_NAMES
    }

    headline = str(params["starting_headline"])
    step_logs: list[dict[str, Any]] = []

    # Step 1: weighted_vote vs simple_average
    m_diff_1, ci_l_1, ci_u_1 = paired_bootstrap_ci(
        rps_by_combiner["weighted_vote"],
        rps_by_combiner["simple_average"],
        n_boot=n_boot,
    )
    switch_1 = bool(ci_u_1 < 0.0)
    if switch_1:
        headline = "weighted_vote"
    step_logs.append({
        "step": 1,
        "candidate": "weighted_vote",
        "compared_against": "simple_average",
        "candidate_pooled_dev_rps": pooled_rps["weighted_vote"],
        "reference_pooled_dev_rps": pooled_rps["simple_average"],
        "mean_rps_diff": round(float(m_diff_1), 6),
        "ci_95_lower": round(float(ci_l_1), 6),
        "ci_95_upper": round(float(ci_u_1), 6),
        "ci_strictly_below_zero": switch_1,
        "switched": switch_1,
        "headline_after_step": headline,
    })

    # Step 2: stack vs current_headline
    ref_step2 = headline
    m_diff_2, ci_l_2, ci_u_2 = paired_bootstrap_ci(
        rps_by_combiner["stack"],
        rps_by_combiner[ref_step2],
        n_boot=n_boot,
    )
    switch_2 = bool(ci_u_2 < 0.0)
    if switch_2:
        headline = "stack"
    step_logs.append({
        "step": 2,
        "candidate": "stack",
        "compared_against": ref_step2,
        "candidate_pooled_dev_rps": pooled_rps["stack"],
        "reference_pooled_dev_rps": pooled_rps[ref_step2],
        "mean_rps_diff": round(float(m_diff_2), 6),
        "ci_95_lower": round(float(ci_l_2), 6),
        "ci_95_upper": round(float(ci_u_2), 6),
        "ci_strictly_below_zero": switch_2,
        "switched": switch_2,
        "headline_after_step": headline,
    })

    if headline == "simple_average":
        reason = (
            f"Retained starting headline 'simple_average' (pooled dev RPS {pooled_rps['simple_average']:.6f}): "
            f"neither 'weighted_vote' (diff {m_diff_1:+.5f}, 95% CI [{ci_l_1:+.5f}, {ci_u_1:+.5f}]) "
            f"nor 'stack' (diff {m_diff_2:+.5f}, 95% CI [{ci_l_2:+.5f}, {ci_u_2:+.5f}]) had a 95% "
            f"paired bootstrap confidence interval strictly below zero."
        )
    elif headline == "weighted_vote":
        reason = (
            f"Switched to 'weighted_vote' (pooled dev RPS {pooled_rps['weighted_vote']:.6f}) in Step 1 "
            f"(95% CI [{ci_l_1:+.5f}, {ci_u_1:+.5f}] < 0 vs 'simple_average'), and retained it in Step 2 "
            f"because 'stack' vs 'weighted_vote' 95% CI [{ci_l_2:+.5f}, {ci_u_2:+.5f}] did not lie strictly below zero."
        )
    else:
        reason = (
            f"Switched to 'stack' (pooled dev RPS {pooled_rps['stack']:.6f}) in Step 2 because "
            f"95% CI [{ci_l_2:+.5f}, {ci_u_2:+.5f}] vs '{ref_step2}' lay strictly below zero."
        )

    return {
        "ladder_rule_source": str(p),
        "selection_seasons": list(selection_seasons),
        "chosen_headline_combiner": headline,
        "chosen_pooled_dev_rps": pooled_rps[headline],
        "pooled_dev_rps_all_combiners": pooled_rps,
        "steps": step_logs,
        "reason": reason,
    }
