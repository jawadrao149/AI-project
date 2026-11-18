"""
Tests for evaluation harness: walkforward helpers, benchmarks, baselines, and scoring guards.
"""
import numpy as np
import pandas as pd
import pytest

from src.evaluation.baselines import (
    predict_always_home,
    predict_expanding_class_frequency,
    predict_uniform,
)
from src.evaluation.benchmarks import (
    compute_implied_probabilities,
    compute_overround_report,
    get_bookmaker_benchmark,
    load_benchmark_data,
)
from src.evaluation.walkforward import (
    paired_bootstrap_ci,
    score,
    train_indices,
    validate_predictions,
)

CORE_PATH = "data/interim/matches_core.parquet"


@pytest.fixture(scope="session")
def matches_core() -> pd.DataFrame:
    return pd.read_parquet(CORE_PATH)


def test_train_indices_and_strict_earlier_date(matches_core: pd.DataFrame):
    """
    Test train_indices returns indices strictly earlier than the target season,
    respects window_seasons, and raises AssertionError if temporal leakage occurs.
    """
    # 1. Normal expanding window
    idx_expanding = train_indices(matches_core, "2013/14")
    train_df = matches_core.iloc[idx_expanding]
    first_target_date = matches_core[matches_core["season"] == "2013/14"]["Date"].min()

    assert len(train_df) == 13 * 380  # 13 prior seasons
    assert (train_df["Date"] < first_target_date).all()
    assert "2013/14" not in train_df["season"].values

    # 2. Rolling window (e.g. window_seasons=3)
    idx_rolling = train_indices(matches_core, "2013/14", window_seasons=3)
    train_rolling = matches_core.iloc[idx_rolling]
    assert len(train_rolling) == 3 * 380
    assert set(train_rolling["season"].unique()) == {"2010/11", "2011/12", "2012/13"}
    assert (train_rolling["Date"] < first_target_date).all()

    # 3. Assert leakage guard triggers when a training row violates Date < first_target_date
    corrupt_df = matches_core.copy()
    # Artificially set a row in 2012/13 to have a future date
    future_date = first_target_date + pd.Timedelta(days=5)
    row_idx = corrupt_df[corrupt_df["season"] == "2012/13"].index[0]
    corrupt_df.loc[row_idx, "Date"] = future_date

    with pytest.raises(AssertionError, match="Temporal leakage detected"):
        train_indices(corrupt_df, "2013/14")


def test_validate_predictions_accepts_valid_and_rejects_bad_tables(matches_core: pd.DataFrame):
    """
    Test predictions table validator rejects bad tables (wrong columns, NaNs, bad sums,
    unknown match_ids, incomplete coverage, duplicates) and accepts clean predictions.
    """
    dev_matches = matches_core[matches_core["season"] == "2013/14"]
    valid_table = predict_uniform(dev_matches)

    # 1. Valid table passes
    validate_predictions(valid_table, matches_core)

    # 2. Missing columns
    with pytest.raises(ValueError, match="missing required columns"):
        validate_predictions(valid_table.drop(columns=["pH"]), matches_core)

    # 3. Rows not summing to 1
    bad_sum = valid_table.copy()
    bad_sum.loc[0, "pH"] = 0.9
    with pytest.raises(ValueError, match="do not sum to 1.0"):
        validate_predictions(bad_sum, matches_core)

    # 4. Out of bounds probabilities
    bad_bounds = valid_table.copy()
    bad_bounds.loc[0, "pH"] = -0.1
    bad_bounds.loc[0, "pD"] = 0.6
    bad_bounds.loc[0, "pA"] = 0.5
    with pytest.raises(ValueError, match="within"):
        validate_predictions(bad_bounds, matches_core)

    # 5. Contains NaN
    bad_nan = valid_table.copy()
    bad_nan.loc[0, "pH"] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        validate_predictions(bad_nan, matches_core)

    # 6. Unknown match_id
    bad_id = valid_table.copy()
    bad_id.loc[0, "match_id"] = "FAKE_MATCH_ID_9999"
    with pytest.raises(ValueError, match="unknown match_ids"):
        validate_predictions(bad_id, matches_core)

    # 7. Incomplete season coverage (e.g. dropped 1 match)
    incomplete = valid_table.iloc[:-1].copy()
    with pytest.raises(ValueError, match="Incomplete season coverage"):
        validate_predictions(incomplete, matches_core)

    # 8. Duplicate match_ids
    duplicate = pd.concat([valid_table, valid_table.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate match_ids"):
        validate_predictions(duplicate, matches_core)


def test_score_selection_guard(matches_core: pd.DataFrame, monkeypatch):
    """
    Test score() raises ValueError for final-test seasons unless ALLOW_FINAL_TEST=1.
    """
    monkeypatch.delenv("ALLOW_FINAL_TEST", raising=False)

    # 1. Dev season scoring succeeds
    dev_matches = matches_core[matches_core["season"] == "2013/14"]
    dev_preds = predict_uniform(dev_matches)
    res = score(dev_preds, matches_core[["match_id", "FTR"]], seasons=["2013/14"])
    assert len(res) == 1
    assert res.iloc[0]["model"] == "uniform"

    # 2. Final test season scoring raises ValueError
    test_matches = matches_core[matches_core["season"] == "2018/19"]
    test_preds = predict_uniform(test_matches)

    with pytest.raises(ValueError, match="not allowed on FINAL_TEST_SEASONS"):
        score(test_preds, matches_core[["match_id", "FTR"]], seasons=["2018/19"])

    with pytest.raises(ValueError, match="not allowed on FINAL_TEST_SEASONS"):
        score(test_preds, matches_core[["match_id", "FTR"]])

    # 3. Setting ALLOW_FINAL_TEST=1 allows scoring
    monkeypatch.setenv("ALLOW_FINAL_TEST", "1")
    res_allowed = score(test_preds, matches_core[["match_id", "FTR"]], seasons=["2018/19"])
    assert len(res_allowed) == 1
    assert res_allowed.iloc[0]["model"] == "uniform"


def test_paired_bootstrap_ci():
    """
    Test paired_bootstrap_ci:
    - Identical loss arrays return exactly (0.0, 0.0, 0.0)
    - Distinct loss arrays return valid 95% confidence intervals
    """
    # 1. Identical arrays
    loss = np.array([0.5, 0.2, 0.8, 0.1, 0.4])
    mean_diff, ci_l, ci_u = paired_bootstrap_ci(loss, loss)
    assert mean_diff == 0.0
    assert ci_l == 0.0
    assert ci_u == 0.0

    # 2. Known differing arrays
    loss_a = np.array([1.0] * 100)
    loss_b = np.array([0.5] * 100)
    m_diff, l_ci, u_ci = paired_bootstrap_ci(loss_a, loss_b, n_boot=500)
    assert np.isclose(m_diff, 0.5)
    assert np.isclose(l_ci, 0.5)
    assert np.isclose(u_ci, 0.5)

    # 3. Stochastic differing arrays
    rng = np.random.default_rng(42)
    a = rng.normal(1.0, 0.2, 500)
    b = rng.normal(0.8, 0.2, 500)
    mean_d, ci_low, ci_high = paired_bootstrap_ci(a, b, n_boot=1000, seed=42)
    assert ci_low < mean_d < ci_high
    assert ci_low > 0.0  # a is significantly worse than b


def test_bookmaker_benchmarks_and_baselines_dev_coverage(matches_core: pd.DataFrame):
    """
    Verify Bet365, Pinnacle, Betbrain, uniform, always_home, expanding class frequency
    produce valid predictions for all 1,900 matches across dev seasons.
    """
    dev_seasons = ["2013/14", "2014/15", "2015/16", "2016/17", "2017/18"]
    dev_matches = matches_core[matches_core["season"].isin(dev_seasons)]

    bench_df = load_benchmark_data()

    # 1. Bookmakers
    b365 = get_bookmaker_benchmark("Bet365", seasons=dev_seasons, df=bench_df)
    pinn = get_bookmaker_benchmark("Pinnacle", seasons=dev_seasons, df=bench_df)
    bb_avg = get_bookmaker_benchmark("Betbrain_Avg", seasons=dev_seasons, df=bench_df)

    assert len(b365) == 1900
    assert len(pinn) == 1900
    assert len(bb_avg) == 1900

    validate_predictions(b365, matches_core)
    validate_predictions(pinn, matches_core)
    validate_predictions(bb_avg, matches_core)

    # 2. Baselines
    u = predict_uniform(dev_matches)
    ah = predict_always_home(dev_matches)
    ecf = predict_expanding_class_frequency(dev_matches, matches_core)

    assert len(u) == 1900
    assert len(ah) == 1900
    assert len(ecf) == 1900

    validate_predictions(u, matches_core)
    validate_predictions(ah, matches_core)
    validate_predictions(ecf, matches_core)

    # 3. Overround stats
    ovr_df = compute_overround_report(bench_df, seasons=dev_seasons)
    assert len(ovr_df) == 15  # 5 seasons * 3 bookmakers
    assert (ovr_df["mean_overround"] >= 1.01).all()
    assert (ovr_df["mean_overround"] <= 1.10).all()
