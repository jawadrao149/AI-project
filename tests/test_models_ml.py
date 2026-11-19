"""
Unit and anti-leakage tests for Phase 4b machine-learning base models
(LogisticRegressionModel, RandomForestModel, and LightGBMModel).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import yaml

from src.models.lightgbm_model import (
    LIGHTGBM_AVAILABLE,
    LIGHTGBM_IMPORT_ERROR,
    LightGBMModel,
)
from src.models.logistic_regression import LogisticRegressionModel
from src.models.ml_utils import (
    get_logreg_feature_columns,
    load_feature_whitelist,
)
from src.models.random_forest import RandomForestModel

CORE_PATH = Path("data/interim/matches_core.parquet")
FEATURES_PATH = Path("data/processed/features.parquet")
SEED_PATH = Path("configs/seed.yaml")


@pytest.fixture(scope="session")
def seed() -> int:
    with open(SEED_PATH, "r", encoding="utf-8") as f:
        return int(yaml.safe_load(f)["seed"])


@pytest.fixture(scope="session")
def matches_core() -> pd.DataFrame:
    return pd.read_parquet(CORE_PATH)


@pytest.fixture(scope="session")
def features_df() -> pd.DataFrame:
    return pd.read_parquet(FEATURES_PATH)


def _available_ml_models(**kwargs):
    """Instantiate available ML models (fast tree count for unit tests where overridable)."""
    rf_trees = kwargs.pop("rf_n_estimators", 50)
    models = [
        LogisticRegressionModel(**kwargs),
        RandomForestModel(n_estimators=rf_trees, **kwargs),
    ]
    if LIGHTGBM_AVAILABLE:
        models.append(LightGBMModel(max_n_estimators=60, **kwargs))
    return models


def test_ml_output_shape_no_nan_and_simplex(matches_core: pd.DataFrame):
    """
    Verify output shape (n, 3), no NaN/Inf, probabilities in [0, 1], and rows sum to 1
    for all available ML models (including cold-start seasons with NaNs in features).
    """
    tr_df = matches_core[matches_core["season"].isin(["2011/12", "2012/13"])]
    te_df = matches_core[matches_core["season"] == "2013/14"]

    for model in _available_ml_models():
        model.fit(tr_df)
        probs = model.predict_proba(te_df)

        assert isinstance(probs, np.ndarray)
        assert probs.shape == (len(te_df), 3)
        assert not np.isnan(probs).any()
        assert not np.isinf(probs).any()
        assert (probs >= 0.0).all() and (probs <= 1.0).all()
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    if not LIGHTGBM_AVAILABLE:
        assert LIGHTGBM_IMPORT_ERROR is not None and "libomp" in LIGHTGBM_IMPORT_ERROR
        with pytest.raises(RuntimeError, match="missing system library"):
            LightGBMModel().fit(tr_df)


def test_ml_class_order_h_d_a(matches_core: pd.DataFrame):
    """
    Class-order test: build a synthetic dataset where the home team always wins (and dominant-class
    variant so sklearn multi-class clf_.classes_ mapping is exercised) and assert pH is the largest
    probability; repeat for always-away (pA largest) and always-draw (pD largest).
    """
    tr_base = matches_core[matches_core["season"].isin(["2011/12", "2012/13"])].copy().reset_index(drop=True)
    te_df = matches_core[matches_core["season"] == "2013/14"].head(50).copy()

    target_Specs = [
        ("H", 0),
        ("D", 1),
        ("A", 2),
    ]

    for dominant_label, expected_col in target_Specs:
        # 1. Pure single-class dataset (100% dominant_label)
        tr_pure = tr_base.copy()
        tr_pure["FTR"] = dominant_label
        for model in _available_ml_models():
            model.fit(tr_pure)
            probs_pure = model.predict_proba(te_df)
            assert (np.argmax(probs_pure, axis=1) == expected_col).all(), (
                f"{model.name} failed pure single-class order check for '{dominant_label}'"
            )

        # 2. Dominant-class dataset with all 3 classes present (98% dominant, 1% each other class)
        # so multi-class fitting and explicit H->0, D->1, A->2 column mapping are exercised
        tr_dom = tr_base.copy()
        tr_dom["FTR"] = dominant_label
        other_labels = [lbl for lbl in ("H", "D", "A") if lbl != dominant_label]
        tr_dom.loc[0:4, "FTR"] = other_labels[0]
        tr_dom.loc[5:9, "FTR"] = other_labels[1]

        for model in _available_ml_models():
            model.fit(tr_dom)
            probs_dom = model.predict_proba(te_df)
            mean_probs = probs_dom.mean(axis=0)
            assert int(np.argmax(mean_probs)) == expected_col, (
                f"{model.name} failed dominant-class order check for '{dominant_label}': {mean_probs}"
            )
            assert (np.argmax(probs_dom, axis=1) == expected_col).all(), (
                f"{model.name} did not assign largest probability to col {expected_col} for '{dominant_label}'"
            )


def test_ml_predict_proba_ignores_outcomes(matches_core: pd.DataFrame, seed: int):
    """
    Prediction must not read outcomes: shuffle FTHG, FTAG, and FTR in the matches
    passed to predict_proba and assert predictions are strictly unchanged.
    """
    rng = np.random.default_rng(seed)
    tr_df = matches_core[matches_core["season"].isin(["2011/12", "2012/13"])]
    te_df = matches_core[matches_core["season"] == "2013/14"].copy().reset_index(drop=True)

    te_shuffled = te_df.copy()
    perm = rng.permutation(len(te_shuffled))
    te_shuffled["FTHG"] = te_shuffled["FTHG"].to_numpy()[perm]
    te_shuffled["FTAG"] = te_shuffled["FTAG"].to_numpy()[perm]
    te_shuffled["FTR"] = te_shuffled["FTR"].to_numpy()[perm]

    for model in _available_ml_models():
        model.fit(tr_df)
        p_orig = model.predict_proba(te_df)
        p_shuf = model.predict_proba(te_shuffled)
        assert np.allclose(p_orig, p_shuf, atol=1e-15), (
            f"{model.name} predictions changed when target FTHG/FTAG/FTR were shuffled!"
        )


def test_imputer_and_scaler_fitted_on_training_rows_only(
    matches_core: pd.DataFrame,
    features_df: pd.DataFrame,
    seed: int,
):
    """
    Perturb the feature values of the target season (and all future seasons) in a copy
    of the features table and assert the fitted imputer medians and scaler mean/scale
    statistics are strictly unchanged.
    """
    rng = np.random.default_rng(seed + 99)
    tr_df = matches_core[matches_core["season"].isin(["2011/12", "2012/13"])]
    whitelist = load_feature_whitelist()

    feat_pert = features_df.copy()
    target_mask = feat_pert["season"] >= "2013/14"
    n_target = int(target_mask.sum())
    for col in whitelist:
        feat_pert.loc[target_mask, col] = rng.normal(loc=5000.0, scale=1000.0, size=n_target)

    # 1. Logistic Regression imputer & scaler
    lr_clean = LogisticRegressionModel(features_df=features_df).fit(tr_df)
    lr_pert = LogisticRegressionModel(features_df=feat_pert).fit(tr_df)

    assert np.allclose(
        lr_clean.imputer_.statistics_,
        lr_pert.imputer_.statistics_,
        atol=1e-15,
        equal_nan=True,
    )
    assert np.allclose(lr_clean.scaler_.mean_, lr_pert.scaler_.mean_, atol=1e-15)
    assert np.allclose(lr_clean.scaler_.scale_, lr_pert.scaler_.scale_, atol=1e-15)

    # 2. Random Forest imputer
    rf_clean = RandomForestModel(n_estimators=20, features_df=features_df).fit(tr_df)
    rf_pert = RandomForestModel(n_estimators=20, features_df=feat_pert).fit(tr_df)

    assert np.allclose(
        rf_clean.imputer_.statistics_,
        rf_pert.imputer_.statistics_,
        atol=1e-15,
        equal_nan=True,
    )


def test_ml_sample_weighting(matches_core: pd.DataFrame):
    """
    Weighting test:
    1. sample_weight of all ones equals None for all available ML models.
    2. For logistic regression (and random forest), zero weights on old seasons gives
       the same predictions as training only on the recent seasons.
    """
    four_seasons = ["2009/10", "2010/11", "2011/12", "2012/13"]
    recent_two = ["2011/12", "2012/13"]

    df_four = matches_core[matches_core["season"].isin(four_seasons)].copy().reset_index(drop=True)
    df_recent = matches_core[matches_core["season"].isin(recent_two)].copy().reset_index(drop=True)
    te_df = matches_core[matches_core["season"] == "2013/14"].copy()

    # 1. All ones == None
    for m_none, m_ones in zip(_available_ml_models(), _available_ml_models()):
        m_none.fit(df_recent, sample_weight=None)
        m_ones.fit(df_recent, sample_weight=np.ones(len(df_recent)))

        p_none = m_none.predict_proba(te_df)
        p_ones = m_ones.predict_proba(te_df)
        assert np.allclose(p_none, p_ones, atol=1e-12), (
            f"{m_none.name} differed between sample_weight=None and sample_weight=ones"
        )

    # 2. Zero weights on old seasons == training only on recent seasons
    w_zero_old = df_four["season"].isin(recent_two).astype(np.float64).to_numpy()

    lr_recent = LogisticRegressionModel().fit(df_recent, sample_weight=None)
    lr_zeroed = LogisticRegressionModel().fit(df_four, sample_weight=w_zero_old)
    assert np.allclose(
        lr_recent.predict_proba(te_df),
        lr_zeroed.predict_proba(te_df),
        atol=1e-10,
    )

    rf_recent = RandomForestModel(n_estimators=50).fit(df_recent, sample_weight=None)
    rf_zeroed = RandomForestModel(n_estimators=50).fit(df_four, sample_weight=w_zero_old)
    assert np.allclose(
        rf_recent.predict_proba(te_df),
        rf_zeroed.predict_proba(te_df),
        atol=1e-10,
    )

    lgbm_recent = LightGBMModel(max_n_estimators=60).fit(df_recent, sample_weight=None)
    lgbm_zeroed = LightGBMModel(max_n_estimators=60).fit(df_four, sample_weight=w_zero_old)
    assert lgbm_recent.best_n_estimators_ == lgbm_zeroed.best_n_estimators_
    assert np.allclose(
        lgbm_recent.predict_proba(te_df),
        lgbm_zeroed.predict_proba(te_df),
        atol=1e-10,
    )


def test_ml_feature_whitelist_enforcement(features_df: pd.DataFrame):
    """
    Feature whitelist test:
    - All models only use columns from configs/feature_columns.yaml.
    - LogisticRegressionModel uses all diff_* columns except diff_matchweek (32 columns).
    - RandomForestModel and LightGBMModel use all 100 whitelisted columns.
    - Passing a feature table with an unwhitelisted column (e.g. B365H) raises AssertionError.
    """
    whitelist = load_feature_whitelist()
    whitelist_set = set(whitelist)
    assert len(whitelist) == 100

    lr = LogisticRegressionModel()
    rf = RandomForestModel(n_estimators=10)
    lgbm = LightGBMModel()

    expected_lr_cols = get_logreg_feature_columns(whitelist)
    assert len(expected_lr_cols) == 32
    assert "diff_matchweek" not in expected_lr_cols
    assert all(c.startswith("diff_") for c in expected_lr_cols)
    assert lr.feature_names_ == expected_lr_cols
    assert set(lr.feature_names_).issubset(whitelist_set)

    assert rf.feature_names_ == whitelist
    assert lgbm.feature_names_ == whitelist

    # Tamper with feature table by injecting a bookmaker odds column
    tampered = features_df.copy()
    tampered["B365H"] = 1.95
    with pytest.raises(AssertionError, match="do not match whitelist"):
        LogisticRegressionModel(features_df=tampered)
    with pytest.raises(AssertionError, match="do not match whitelist"):
        RandomForestModel(features_df=tampered)
    with pytest.raises(AssertionError, match="do not match whitelist"):
        LightGBMModel(features_df=tampered)


def test_lightgbm_early_stopping_and_gain_importances(matches_core: pd.DataFrame):
    """
    Verify LightGBM is available (not skipped), selects positive boosting rounds via
    last-training-season early stopping, and returns top 15 gain importances from whitelisted features.
    """
    assert LIGHTGBM_AVAILABLE, f"LightGBM must be importable, got error: {LIGHTGBM_IMPORT_ERROR}"
    whitelist = set(load_feature_whitelist())

    tr_df = matches_core[matches_core["season"].isin(["2010/11", "2011/12", "2012/13"])]
    te_df = matches_core[matches_core["season"] == "2013/14"]

    model = LightGBMModel(max_n_estimators=150, early_stopping_rounds=20).fit(tr_df)
    assert 1 <= model.best_n_estimators_ <= 150

    probs = model.predict_proba(te_df)
    assert probs.shape == (len(te_df), 3)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    top_imp = model.get_top_gain_importances(top_n=15)
    assert len(top_imp) == 15
    assert set(top_imp["feature"]).issubset(whitelist)
    assert (top_imp["gain_importance"] >= 0.0).all()
    assert top_imp["gain_importance"].is_monotonic_decreasing

