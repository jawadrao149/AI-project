"""
LightGBM gradient-boosted decision trees match outcome prediction model.

Specification:
- Classifier: LGBMClassifier with `objective='multiclass'`, `num_class=3`,
  `learning_rate=0.03`, `bagging_fraction=0.8`, `bagging_freq=1`, `deterministic=True`,
  and fixed random seed from configs/seed.yaml.
- Features: all 100 whitelisted pre-match features from configs/feature_columns.yaml,
  leaving NaN values as NaN for native missing-value split handling.
- Early stopping protocol: selects optimal boosting rounds by holding out the last
  training season as temporal validation (early stopping patience 30 rounds on multi_logloss),
  then refits on 100% of active training matches using the chosen number of boosting rounds.
- System library check: if `lightgbm` cannot be imported due to a missing system shared
  library (such as `libomp.dylib` on macOS), records `LIGHTGBM_AVAILABLE = False` and
  `LIGHTGBM_IMPORT_ERROR` with the exact dynamic linker error instead of installing
  system packages.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import numpy as np
import pandas as pd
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
    encode_labels,
    filter_positive_weights,
    load_and_validate_features_table,
    load_project_seed,
    map_classifier_probabilities,
    resolve_match_features,
)

try:
    import lightgbm as lgb
    from lightgbm import LGBMClassifier

    LIGHTGBM_AVAILABLE: bool = True
    LIGHTGBM_IMPORT_ERROR: str | None = None
except (ImportError, OSError) as exc:
    lgb = None  # type: ignore[assignment]
    LGBMClassifier = None  # type: ignore[assignment,misc]
    LIGHTGBM_AVAILABLE = False
    LIGHTGBM_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

PRE_DEV_TUNE_SEASONS: tuple[str, ...] = (
    "2008/09",
    "2009/10",
    "2010/11",
    "2011/12",
    "2012/13",
)


def ensure_lightgbm_available() -> None:
    """Raise RuntimeError with the exact dynamic linker / import error if LightGBM cannot load."""
    if not LIGHTGBM_AVAILABLE:
        raise RuntimeError(
            f"LightGBM cannot be imported due to missing system library: {LIGHTGBM_IMPORT_ERROR}"
        )


def load_lgbm_config(config_path: str | Path = MODELS_YAML) -> dict[str, Any]:
    """Load tuned LightGBM hyperparameters from configs/models.yaml if present."""
    p = Path(config_path)
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        cfg = data.get("lightgbm", {})
        if all(
            k in cfg
            for k in ("num_leaves", "min_data_in_leaf", "feature_fraction", "lambda_l2")
        ):
            return {
                "num_leaves": int(cfg["num_leaves"]),
                "min_data_in_leaf": int(cfg["min_data_in_leaf"]),
                "feature_fraction": float(cfg["feature_fraction"]),
                "lambda_l2": float(cfg["lambda_l2"]),
            }
    return {
        "num_leaves": 8,
        "min_data_in_leaf": 50,
        "feature_fraction": 0.8,
        "lambda_l2": 1.0,
    }


class LightGBMModel(MatchModel):
    """
    Multiclass LightGBM model with native NaN handling and last-training-season early stopping.
    """

    name: str = "lightgbm"

    def __init__(
        self,
        num_leaves: int | None = None,
        min_data_in_leaf: int | None = None,
        feature_fraction: float | None = None,
        lambda_l2: float | None = None,
        learning_rate: float = 0.03,
        bagging_fraction: float = 0.8,
        bagging_freq: int = 1,
        max_n_estimators: int = 500,
        early_stopping_rounds: int = 30,
        features_path: str | Path = FEATURES_PATH,
        feature_config_path: str | Path = FEATURE_COLUMNS_YAML,
        models_config_path: str | Path = MODELS_YAML,
        seed_path: str | Path = SEED_YAML,
        features_df: pd.DataFrame | None = None,
    ) -> None:
        cfg = load_lgbm_config(models_config_path)
        self.num_leaves = int(cfg["num_leaves"] if num_leaves is None else num_leaves)
        self.min_data_in_leaf = int(
            cfg["min_data_in_leaf"] if min_data_in_leaf is None else min_data_in_leaf
        )
        self.feature_fraction = float(
            cfg["feature_fraction"] if feature_fraction is None else feature_fraction
        )
        self.lambda_l2 = float(cfg["lambda_l2"] if lambda_l2 is None else lambda_l2)
        self.learning_rate = float(learning_rate)
        self.bagging_fraction = float(bagging_fraction)
        self.bagging_freq = int(bagging_freq)
        self.max_n_estimators = int(max_n_estimators)
        self.early_stopping_rounds = int(early_stopping_rounds)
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

        self.best_n_estimators_: int = 100
        self.clf_: Any = None
        self.single_class_: int | None = None
        self.is_fitted_: bool = False

    def _build_estimator(self, n_estimators: int) -> Any:
        ensure_lightgbm_available()
        return LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=int(n_estimators),
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_data_in_leaf=self.min_data_in_leaf,
            feature_fraction=self.feature_fraction,
            lambda_l2=self.lambda_l2,
            bagging_fraction=self.bagging_fraction,
            bagging_freq=self.bagging_freq,
            deterministic=True,
            force_col_wise=True,
            random_state=self.seed,
            n_jobs=1,
            verbose=-1,
        )

    def fit(
        self,
        train_matches: pd.DataFrame,
        sample_weight: np.ndarray | None = None,
    ) -> LightGBMModel:
        """
        Choose number of boosting rounds by early stopping on the last training season as
        validation, then refit on all active training data with that number of rounds.
        """
        ensure_lightgbm_available()
        if "match_id" not in train_matches.columns or "FTR" not in train_matches.columns:
            raise ValueError("train_matches must contain 'match_id' and 'FTR'.")

        active_df, active_w = filter_positive_weights(train_matches, sample_weight)
        X_df = resolve_match_features(
            active_df, self.feature_names_, self._features_table, self.whitelist_
        )
        X_raw = X_df[self.feature_names_].to_numpy(dtype=np.float64)
        y = encode_labels(active_df["FTR"])

        unique_classes = np.unique(y)
        if len(unique_classes) == 1:
            self.single_class_ = int(unique_classes[0])
            self.clf_ = None
            self.best_n_estimators_ = 1
            self.is_fitted_ = True
            return self

        self.single_class_ = None

        # Choose boosting rounds via early stopping on the last training season if >=2 seasons exist
        seasons = sorted(active_df["season"].unique()) if "season" in active_df.columns else []
        chosen_rounds = 100
        if len(seasons) >= 2:
            val_season = seasons[-1]
            val_mask = (active_df["season"] == val_season).to_numpy()
            sub_mask = ~val_mask
            if np.sum(sub_mask) >= 20 and np.sum(val_mask) >= 10 and len(np.unique(y[sub_mask])) >= 2:
                X_sub, y_sub = X_raw[sub_mask], y[sub_mask]
                X_val, y_val = X_raw[val_mask], y[val_mask]
                w_sub = active_w[sub_mask] if active_w is not None else None
                w_val = active_w[val_mask] if active_w is not None else None

                es_clf = self._build_estimator(self.max_n_estimators)
                es_clf.fit(
                    X_sub,
                    y_sub,
                    sample_weight=w_sub,
                    eval_X=X_val,
                    eval_y=y_val,
                    eval_sample_weight=[w_val] if w_val is not None else None,
                    callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
                )
                best_iter = getattr(es_clf, "best_iteration_", None)
                if best_iter is not None and int(best_iter) >= 1:
                    chosen_rounds = int(best_iter)

        self.best_n_estimators_ = chosen_rounds
        self.clf_ = self._build_estimator(self.best_n_estimators_)
        self.clf_.fit(X_raw, y, sample_weight=active_w)
        self.is_fitted_ = True
        return self

    def predict_proba(self, matches: pd.DataFrame) -> np.ndarray:
        """
        Predict [pH, pD, pA] outcome probabilities for `matches`.
        Never reads FTHG, FTAG, or FTR from `matches`.
        """
        ensure_lightgbm_available()
        if not self.is_fitted_:
            raise RuntimeError("LightGBMModel must be fitted before predict_proba.")
        if matches.empty:
            return np.empty((0, 3), dtype=np.float64)

        X_df = resolve_match_features(
            matches, self.feature_names_, self._features_table, self.whitelist_
        )
        X_raw = X_df[self.feature_names_].to_numpy(dtype=np.float64)
        return map_classifier_probabilities(self.clf_, X_raw, self.single_class_)

    def get_top_gain_importances(self, top_n: int = 15) -> pd.DataFrame:
        """
        Return the top `top_n` features ranked by LightGBM total gain importance.
        """
        ensure_lightgbm_available()
        if not self.is_fitted_ or self.clf_ is None:
            raise RuntimeError("LightGBMModel must be fitted before extracting feature importances.")

        booster = self.clf_.booster_
        gain = booster.feature_importance(importance_type="gain")
        split = booster.feature_importance(importance_type="split")
        df = pd.DataFrame({
            "feature": self.feature_names_,
            "gain_importance": gain,
            "split_importance": split,
        })
        return df.sort_values("gain_importance", ascending=False).head(top_n).reset_index(drop=True)


def tune_lgbm_hyperparameters(
    matches_core: pd.DataFrame,
    tune_seasons: Sequence[str] = PRE_DEV_TUNE_SEASONS,
    num_leaves_grid: Sequence[int] = (4, 8, 16),
    min_data_in_leaf_grid: Sequence[int] = (20, 50, 100),
    feature_fraction_grid: Sequence[float] = (0.5, 0.8),
    lambda_l2_grid: Sequence[float] = (1.0, 10.0),
    config_path: str | Path = MODELS_YAML,
) -> dict[str, Any]:
    """
    Tune LightGBMModel hyperparameters strictly on pre-development seasons
    (2008/09 to 2012/13) via expanding walk-forward evaluation, selecting by mean RPS.
    """
    ensure_lightgbm_available()
    assert_selection_allowed(tune_seasons)
    forbidden = set(tune_seasons).intersection(set(DEV_SEASONS).union(set(FINAL_TEST_SEASONS)))
    if forbidden:
        raise ValueError(f"Cannot tune on dev or final-test seasons: {sorted(forbidden)}")

    best_rps = float("inf")
    best_entry: dict[str, Any] = {}

    for nl in num_leaves_grid:
        for mdl in min_data_in_leaf_grid:
            for ff in feature_fraction_grid:
                for l2 in lambda_l2_grid:
                    season_rps: dict[str, float] = {}
                    for s in tune_seasons:
                        tr_idx = train_indices(matches_core, s)
                        tr_df = matches_core.iloc[tr_idx]
                        te_df = matches_core[matches_core["season"] == s]

                        model = LightGBMModel(
                            num_leaves=int(nl),
                            min_data_in_leaf=int(mdl),
                            feature_fraction=float(ff),
                            lambda_l2=float(l2),
                        )
                        model.fit(tr_df)
                        probs = model.predict_proba(te_df)
                        season_rps[s] = float(
                            ranked_probability_score(probs, te_df["FTR"].to_numpy())
                        )

                    mean_rps = float(np.mean(list(season_rps.values())))
                    if mean_rps < best_rps:
                        best_rps = mean_rps
                        best_entry = {
                            "num_leaves": int(nl),
                            "min_data_in_leaf": int(mdl),
                            "feature_fraction": float(ff),
                            "lambda_l2": float(l2),
                            "mean_rps": round(mean_rps, 6),
                            "season_rps": {k: round(v, 6) for k, v in season_rps.items()},
                        }

    p = Path(config_path)
    existing: dict[str, Any] = {}
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            existing = yaml.safe_load(f) or {}

    existing["lightgbm"] = {
        "num_leaves": best_entry["num_leaves"],
        "min_data_in_leaf": best_entry["min_data_in_leaf"],
        "feature_fraction": best_entry["feature_fraction"],
        "lambda_l2": best_entry["lambda_l2"],
        "tuned_on_seasons": list(tune_seasons),
        "selection_metric": "rps",
        "best_pre_dev_mean_rps": best_entry["mean_rps"],
        "best_pre_dev_season_rps": best_entry["season_rps"],
        "grid_search_space": {
            "num_leaves": [int(x) for x in num_leaves_grid],
            "min_data_in_leaf": [int(x) for x in min_data_in_leaf_grid],
            "feature_fraction": [float(x) for x in feature_fraction_grid],
            "lambda_l2": [float(x) for x in lambda_l2_grid],
        },
    }
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        yaml.dump(existing, f, default_flow_style=False, sort_keys=False)

    return existing["lightgbm"]
