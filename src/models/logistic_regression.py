"""
Multinomial Logistic Regression (L2 penalty) match outcome prediction model.

Specification:
- Features: all `diff_*` columns from configs/feature_columns.yaml except `diff_matchweek`
  (32 base difference features).
- Preprocessing pipeline (fitted strictly on active training rows):
  1. Median imputation (`SimpleImputer(strategy='median')`) on the 32 base features.
  2. Concatenate the 5 missing-value indicator flags for the NaN pattern groups:
     (`isna_roll_5`, `isna_roll_10`, `isna_venue_roll_5`, `isna_ewm_5`, `isna_ewm_10`).
  3. Standardize all 37 columns (`StandardScaler`) using training mean and variance only.
- Explicit label mapping: H -> 0, D -> 1, A -> 2; outputs [pH, pD, pA] summing to 1.
- Sample weights: drops zero-weight rows prior to fitting imputer, scaler, and classifier.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import yaml

from src.config.splits import DEV_SEASONS, FINAL_TEST_SEASONS, assert_selection_allowed
from src.evaluation.metrics import ranked_probability_score
from src.evaluation.walkforward import train_indices
from src.models.base import MatchModel
from src.models.ml_utils import (
    FEATURE_COLUMNS_YAML,
    FEATURES_PATH,
    MODELS_YAML,
    SEED_YAML,
    compute_nan_group_indicators,
    encode_labels,
    filter_positive_weights,
    get_logreg_feature_columns,
    load_and_validate_features_table,
    load_project_seed,
    map_classifier_probabilities,
    resolve_match_features,
)

PRE_DEV_TUNE_SEASONS: tuple[str, ...] = (
    "2008/09",
    "2009/10",
    "2010/11",
    "2011/12",
    "2012/13",
)


def load_logreg_config(config_path: str | Path = MODELS_YAML) -> dict[str, Any]:
    """Load tuned logistic regression C parameter from configs/models.yaml if present."""
    p = Path(config_path)
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        cfg = data.get("logistic_regression", {})
        if "C" in cfg:
            return {"C": float(cfg["C"])}
    return {"C": 0.03}


class LogisticRegressionModel(MatchModel):
    """
    Multinomial L2-regularized Logistic Regression model on pre-kickoff `diff_*` features.
    """

    name: str = "logistic_regression"

    def __init__(
        self,
        C: float | None = None,
        max_iter: int = 1000,
        features_path: str | Path = FEATURES_PATH,
        feature_config_path: str | Path = FEATURE_COLUMNS_YAML,
        models_config_path: str | Path = MODELS_YAML,
        seed_path: str | Path = SEED_YAML,
        features_df: pd.DataFrame | None = None,
    ) -> None:
        cfg = load_logreg_config(models_config_path)
        self.C = float(cfg["C"] if C is None else C)
        if self.C <= 0.0:
            raise ValueError(f"Regularization parameter C must be positive, got {self.C}")
        self.max_iter = int(max_iter)
        self.features_path = Path(features_path)
        self.feature_config_path = Path(feature_config_path)
        self.seed = load_project_seed(seed_path)
        self._custom_features_df = features_df

        # Validate feature table against whitelist at initialization
        feat_table, whitelist = load_and_validate_features_table(
            self.features_path, self.feature_config_path, self._custom_features_df
        )
        self._features_table = feat_table
        self.whitelist_ = whitelist
        self.feature_names_: list[str] = get_logreg_feature_columns(whitelist)
        self.indicator_names_: list[str] = []
        self.expanded_feature_names_: list[str] = []

        self.imputer_: SimpleImputer | None = None
        self.scaler_: StandardScaler | None = None
        self.clf_: LogisticRegression | None = None
        self.single_class_: int | None = None
        self.is_fitted_: bool = False

    def _transform_features(self, X_df: pd.DataFrame, fit_transformers: bool) -> np.ndarray:
        """
        Apply median imputation on base features, append the 5 NaN pattern group indicators,
        and apply StandardScaler. When `fit_transformers=True`, fits imputer and scaler on X_df.
        """
        indicators, ind_names = compute_nan_group_indicators(X_df, self.feature_names_)
        X_raw = X_df[self.feature_names_].to_numpy(dtype=np.float64)

        if fit_transformers:
            self.indicator_names_ = ind_names
            self.expanded_feature_names_ = list(self.feature_names_) + list(ind_names)
            self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True)
            X_imp = self.imputer_.fit_transform(X_raw)
            X_combined = np.hstack([X_imp, indicators])
            self.scaler_ = StandardScaler()
            X_scaled = self.scaler_.fit_transform(X_combined)
        else:
            if self.imputer_ is None or self.scaler_ is None:
                raise RuntimeError("Imputer and scaler have not been fitted.")
            X_imp = self.imputer_.transform(X_raw)
            X_combined = np.hstack([X_imp, indicators])
            X_scaled = self.scaler_.transform(X_combined)

        return X_scaled

    def fit(
        self,
        train_matches: pd.DataFrame,
        sample_weight: np.ndarray | None = None,
    ) -> LogisticRegressionModel:
        """
        Fit median imputer, NaN group indicators, StandardScaler, and multinomial L2 logistic
        regression strictly on active training rows (`sample_weight > 0`).
        """
        if "match_id" not in train_matches.columns or "FTR" not in train_matches.columns:
            raise ValueError("train_matches must contain 'match_id' and 'FTR'.")

        active_df, active_w = filter_positive_weights(train_matches, sample_weight)
        X_df = resolve_match_features(
            active_df, self.feature_names_, self._features_table, self.whitelist_
        )
        y = encode_labels(active_df["FTR"])

        X_scaled = self._transform_features(X_df, fit_transformers=True)

        unique_classes = np.unique(y)
        if len(unique_classes) == 1:
            self.single_class_ = int(unique_classes[0])
            self.clf_ = None
        else:
            self.single_class_ = None
            self.clf_ = LogisticRegression(
                C=self.C,
                solver="lbfgs",
                max_iter=self.max_iter,
                random_state=self.seed,
            )
            self.clf_.fit(X_scaled, y, sample_weight=active_w)

        self.is_fitted_ = True
        return self

    def predict_proba(self, matches: pd.DataFrame) -> np.ndarray:
        """
        Predict [pH, pD, pA] outcome probabilities for `matches`.
        Never reads FTHG, FTAG, or FTR from `matches`.
        """
        if not self.is_fitted_:
            raise RuntimeError("LogisticRegressionModel must be fitted before predict_proba.")
        if matches.empty:
            return np.empty((0, 3), dtype=np.float64)

        X_df = resolve_match_features(
            matches, self.feature_names_, self._features_table, self.whitelist_
        )
        X_scaled = self._transform_features(X_df, fit_transformers=False)
        return map_classifier_probabilities(self.clf_, X_scaled, self.single_class_)

    def get_top_standardized_coefficients(self, top_n: int = 10) -> pd.DataFrame:
        """
        Return the top `top_n` standardized features ranked by maximum absolute coefficient
        across the three outcome classes [H (0), D (1), A (2)].
        """
        if not self.is_fitted_ or self.clf_ is None:
            raise RuntimeError("LogisticRegressionModel must be fitted with >=2 classes.")

        coefs = np.asarray(self.clf_.coef_, dtype=np.float64)
        classes = [int(c) for c in self.clf_.classes_]

        # Align coefficients explicitly to H (0), D (1), A (2)
        coef_matrix = np.zeros((3, len(self.expanded_feature_names_)), dtype=np.float64)
        if coefs.shape[0] == 1 and len(classes) == 2:
            coef_matrix[classes[1]] = coefs[0]
            coef_matrix[classes[0]] = -coefs[0]
        else:
            for idx, cls_id in enumerate(classes):
                coef_matrix[cls_id] = coefs[idx]

        abs_max = np.max(np.abs(coef_matrix), axis=0)
        l2_norm = np.linalg.norm(coef_matrix, axis=0)

        df = pd.DataFrame({
            "feature": self.expanded_feature_names_,
            "coef_H": coef_matrix[0],
            "coef_D": coef_matrix[1],
            "coef_A": coef_matrix[2],
            "max_abs_coef": abs_max,
            "l2_norm": l2_norm,
        })
        return df.sort_values("max_abs_coef", ascending=False).head(top_n).reset_index(drop=True)


def tune_logreg_hyperparameters(
    matches_core: pd.DataFrame,
    tune_seasons: Sequence[str] = PRE_DEV_TUNE_SEASONS,
    c_grid: Sequence[float] = (0.0003, 0.001, 0.003, 0.01, 0.03),
    config_path: str | Path = MODELS_YAML,
) -> dict[str, Any]:
    """
    Tune LogisticRegressionModel regularization C strictly on pre-development seasons
    (2008/09 to 2012/13) via expanding walk-forward evaluation, selecting by mean RPS.
    """
    assert_selection_allowed(tune_seasons)
    forbidden = set(tune_seasons).intersection(set(DEV_SEASONS).union(set(FINAL_TEST_SEASONS)))
    if forbidden:
        raise ValueError(f"Cannot tune on dev or final-test seasons: {sorted(forbidden)}")

    best_rps = float("inf")
    best_entry: dict[str, Any] = {}
    all_entries: list[dict[str, Any]] = []

    for c_val in c_grid:
        season_rps: dict[str, float] = {}
        for s in tune_seasons:
            tr_idx = train_indices(matches_core, s)
            tr_df = matches_core.iloc[tr_idx]
            te_df = matches_core[matches_core["season"] == s]

            model = LogisticRegressionModel(C=float(c_val))
            model.fit(tr_df)
            probs = model.predict_proba(te_df)
            season_rps[s] = float(ranked_probability_score(probs, te_df["FTR"].to_numpy()))

        mean_rps = float(np.mean(list(season_rps.values())))
        entry = {
            "C": float(c_val),
            "mean_rps": round(mean_rps, 6),
            "season_rps": {k: round(v, 6) for k, v in season_rps.items()},
        }
        all_entries.append(entry)
        if mean_rps < best_rps:
            best_rps = mean_rps
            best_entry = entry

    p = Path(config_path)
    existing: dict[str, Any] = {}
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            existing = yaml.safe_load(f) or {}

    existing["logistic_regression"] = {
        "C": best_entry["C"],
        "tuned_on_seasons": list(tune_seasons),
        "selection_metric": "rps",
        "best_pre_dev_mean_rps": best_entry["mean_rps"],
        "best_pre_dev_season_rps": best_entry["season_rps"],
        "grid_search_space": {"C": [float(x) for x in c_grid]},
        "grid_results": all_entries,
    }
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        yaml.dump(existing, f, default_flow_style=False, sort_keys=False)

    return existing["logistic_regression"]
