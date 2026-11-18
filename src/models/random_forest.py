"""
Random Forest match outcome prediction model.

Specification:
- Classifier: RandomForestClassifier with 500 trees (`n_estimators=500`) and fixed random
  seed from configs/seed.yaml.
- Features: all 100 whitelisted pre-match features from configs/feature_columns.yaml.
- Preprocessing pipeline (fitted strictly on active training rows):
  1. Median imputation (`SimpleImputer(strategy='median')`) on all 100 features.
  2. Concatenate the 5 missing-value indicator flags for the NaN pattern groups:
     (`isna_roll_5`, `isna_roll_10`, `isna_venue_roll_5`, `isna_ewm_5`, `isna_ewm_10`).
- Explicit label mapping: H -> 0, D -> 1, A -> 2; outputs [pH, pD, pA] summing to 1.
- Sample weights: drops zero-weight rows prior to fitting imputer and forest.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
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


def load_rf_config(config_path: str | Path = MODELS_YAML) -> dict[str, Any]:
    """Load tuned Random Forest hyperparameters from configs/models.yaml if present."""
    p = Path(config_path)
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        cfg = data.get("random_forest", {})
        if all(k in cfg for k in ("max_depth", "min_samples_leaf", "max_features")):
            mf = cfg["max_features"]
            mf_parsed: str | float = "sqrt" if str(mf) == "sqrt" else float(mf)
            return {
                "max_depth": int(cfg["max_depth"]),
                "min_samples_leaf": int(cfg["min_samples_leaf"]),
                "max_features": mf_parsed,
            }
    return {
        "max_depth": 6,
        "min_samples_leaf": 20,
        "max_features": "sqrt",
    }


class RandomForestModel(MatchModel):
    """
    Random Forest classifier on all 100 pre-kickoff features plus 5 NaN pattern indicators.
    """

    name: str = "random_forest"

    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: int | None = None,
        min_samples_leaf: int | None = None,
        max_features: str | float | None = None,
        n_jobs: int = -1,
        features_path: str | Path = FEATURES_PATH,
        feature_config_path: str | Path = FEATURE_COLUMNS_YAML,
        models_config_path: str | Path = MODELS_YAML,
        seed_path: str | Path = SEED_YAML,
        features_df: pd.DataFrame | None = None,
    ) -> None:
        cfg = load_rf_config(models_config_path)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(cfg["max_depth"] if max_depth is None else max_depth)
        self.min_samples_leaf = int(
            cfg["min_samples_leaf"] if min_samples_leaf is None else min_samples_leaf
        )
        mf_raw = cfg["max_features"] if max_features is None else max_features
        self.max_features: str | float = "sqrt" if str(mf_raw) == "sqrt" else float(mf_raw)
        self.n_jobs = int(n_jobs)
        self.features_path = Path(features_path)
        self.feature_config_path = Path(feature_config_path)
        self.seed = load_project_seed(seed_path)
        self._custom_features_df = features_df

        feat_table, whitelist = load_and_validate_features_table(
            self.features_path, self.feature_config_path, self._custom_features_df
        )
        self._features_table = feat_table
        self.whitelist_ = whitelist
        self.feature_names_: list[str] = list(whitelist)
        self.indicator_names_: list[str] = []
        self.expanded_feature_names_: list[str] = []

        self.imputer_: SimpleImputer | None = None
        self.clf_: RandomForestClassifier | None = None
        self.single_class_: int | None = None
        self.is_fitted_: bool = False

    def _transform_features(self, X_df: pd.DataFrame, fit_transformers: bool) -> np.ndarray:
        """
        Apply median imputation on all 100 features and append the 5 NaN pattern group indicators.
        """
        indicators, ind_names = compute_nan_group_indicators(X_df, self.feature_names_)
        X_raw = X_df[self.feature_names_].to_numpy(dtype=np.float64)

        if fit_transformers:
            self.indicator_names_ = ind_names
            self.expanded_feature_names_ = list(self.feature_names_) + list(ind_names)
            self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True)
            X_imp = self.imputer_.fit_transform(X_raw)
        else:
            if self.imputer_ is None:
                raise RuntimeError("Imputer has not been fitted.")
            X_imp = self.imputer_.transform(X_raw)

        return np.hstack([X_imp, indicators])

    def fit(
        self,
        train_matches: pd.DataFrame,
        sample_weight: np.ndarray | None = None,
    ) -> RandomForestModel:
        """
        Fit median imputer and 500-tree RandomForestClassifier strictly on active training rows.
        """
        if "match_id" not in train_matches.columns or "FTR" not in train_matches.columns:
            raise ValueError("train_matches must contain 'match_id' and 'FTR'.")

        active_df, active_w = filter_positive_weights(train_matches, sample_weight)
        X_df = resolve_match_features(
            active_df, self.feature_names_, self._features_table, self.whitelist_
        )
        y = encode_labels(active_df["FTR"])

        X_proc = self._transform_features(X_df, fit_transformers=True)

        unique_classes = np.unique(y)
        if len(unique_classes) == 1:
            self.single_class_ = int(unique_classes[0])
            self.clf_ = None
        else:
            self.single_class_ = None
            self.clf_ = RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=self.seed,
                n_jobs=self.n_jobs,
            )
            self.clf_.fit(X_proc, y, sample_weight=active_w)

        self.is_fitted_ = True
        return self

    def predict_proba(self, matches: pd.DataFrame) -> np.ndarray:
        """
        Predict [pH, pD, pA] outcome probabilities for `matches`.
        Never reads FTHG, FTAG, or FTR from `matches`.
        """
        if not self.is_fitted_:
            raise RuntimeError("RandomForestModel must be fitted before predict_proba.")
        if matches.empty:
            return np.empty((0, 3), dtype=np.float64)

        X_df = resolve_match_features(
            matches, self.feature_names_, self._features_table, self.whitelist_
        )
        X_proc = self._transform_features(X_df, fit_transformers=False)
        return map_classifier_probabilities(self.clf_, X_proc, self.single_class_)


def tune_rf_hyperparameters(
    matches_core: pd.DataFrame,
    tune_seasons: Sequence[str] = PRE_DEV_TUNE_SEASONS,
    max_depth_grid: Sequence[int] = (4, 6, 8),
    min_samples_leaf_grid: Sequence[int] = (10, 20, 40),
    max_features_grid: Sequence[str | float] = ("sqrt", 0.3),
    config_path: str | Path = MODELS_YAML,
) -> dict[str, Any]:
    """
    Tune RandomForestModel hyperparameters strictly on pre-development seasons
    (2008/09 to 2012/13) via expanding walk-forward evaluation, selecting by mean RPS.
    """
    assert_selection_allowed(tune_seasons)
    forbidden = set(tune_seasons).intersection(set(DEV_SEASONS).union(set(FINAL_TEST_SEASONS)))
    if forbidden:
        raise ValueError(f"Cannot tune on dev or final-test seasons: {sorted(forbidden)}")

    best_rps = float("inf")
    best_entry: dict[str, Any] = {}
    all_entries: list[dict[str, Any]] = []

    for depth in max_depth_grid:
        for leaf in min_samples_leaf_grid:
            for mf in max_features_grid:
                season_rps: dict[str, float] = {}
                for s in tune_seasons:
                    tr_idx = train_indices(matches_core, s)
                    tr_df = matches_core.iloc[tr_idx]
                    te_df = matches_core[matches_core["season"] == s]

                    model = RandomForestModel(
                        n_estimators=500,
                        max_depth=int(depth),
                        min_samples_leaf=int(leaf),
                        max_features=mf,
                    )
                    model.fit(tr_df)
                    probs = model.predict_proba(te_df)
                    season_rps[s] = float(ranked_probability_score(probs, te_df["FTR"].to_numpy()))

                mean_rps = float(np.mean(list(season_rps.values())))
                entry = {
                    "max_depth": int(depth),
                    "min_samples_leaf": int(leaf),
                    "max_features": mf,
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

    existing["random_forest"] = {
        "n_estimators": 500,
        "max_depth": best_entry["max_depth"],
        "min_samples_leaf": best_entry["min_samples_leaf"],
        "max_features": best_entry["max_features"],
        "tuned_on_seasons": list(tune_seasons),
        "selection_metric": "rps",
        "best_pre_dev_mean_rps": best_entry["mean_rps"],
        "best_pre_dev_season_rps": best_entry["season_rps"],
        "grid_search_space": {
            "max_depth": [int(x) for x in max_depth_grid],
            "min_samples_leaf": [int(x) for x in min_samples_leaf_grid],
            "max_features": list(max_features_grid),
        },
    }
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        yaml.dump(existing, f, default_flow_style=False, sort_keys=False)

    return existing["random_forest"]
