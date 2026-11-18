"""
Temporal and data leakage tests for the feature engineering pipeline.

Verifies:
1. Truncation invariance: computing features from strictly earlier matches produces identical results.
2. Perturbation invariance: perturbing outcomes/shots on and after match day does not affect pre-match features.
3. Column whitelist: no post-kickoff or odds columns appear as features, and columns match config.
4. Dataset integrity: no duplicate match_ids and 1:1 row alignment with matches_core.
5. Hiatus reset (200-day rule): for every match where a team's previous match was >200 days earlier,
   that team's rolling features are NaN.
6. Hull and Crystal Palace 2013/14 cold-start: verifies rolling features are NaN in their opening 2013/14 fixtures.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import yaml

from src.features.build import (
    build_features,
    compute_match_features,
    get_feature_column_names,
)

CORE_PATH = Path("data/interim/matches_core.parquet")
ODDS_PATH = Path("data/interim/odds.parquet")
FEATURES_PATH = Path("data/processed/features.parquet")
CONFIG_PATH = Path("configs/feature_columns.yaml")
SEED_PATH = Path("configs/seed.yaml")


@pytest.fixture(scope="session")
def seed() -> int:
    assert SEED_PATH.exists(), f"Seed config {SEED_PATH} not found"
    with open(SEED_PATH, "r", encoding="utf-8") as f:
        conf = yaml.safe_load(f)
    return int(conf["seed"])


@pytest.fixture(scope="session")
def matches_core() -> pd.DataFrame:
    assert CORE_PATH.exists(), f"{CORE_PATH} not found"
    return pd.read_parquet(CORE_PATH)


@pytest.fixture(scope="session")
def features_df() -> pd.DataFrame:
    assert FEATURES_PATH.exists(), f"{FEATURES_PATH} not found"
    return pd.read_parquet(FEATURES_PATH)


@pytest.fixture(scope="session")
def feature_columns() -> list[str]:
    assert CONFIG_PATH.exists(), f"{CONFIG_PATH} not found"
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        conf = yaml.safe_load(f)
    return conf["features"]


def test_row_count_and_unique_ids(matches_core: pd.DataFrame, features_df: pd.DataFrame):
    """
    Test 2d: Assert there are no duplicate match_ids and the row count equals matches_core.
    """
    assert len(features_df) == len(matches_core), (
        f"Row count mismatch: features has {len(features_df)}, core has {len(matches_core)}"
    )
    assert features_df["match_id"].nunique() == len(features_df), (
        "Duplicate match_ids found in features dataframe"
    )
    assert set(features_df["match_id"]) == set(matches_core["match_id"]), (
        "Mismatch in set of match_ids between features and core"
    )


def test_column_whitelist(features_df: pd.DataFrame, feature_columns: list[str]):
    """
    Test 2c: Assert no feature column comes from FT*, odds, or current-match shot columns,
    and that the feature column list equals configs/feature_columns.yaml.
    """
    assert ODDS_PATH.exists(), f"{ODDS_PATH} not found"
    odds_df = pd.read_parquet(ODDS_PATH)
    odds_cols = set(odds_df.columns) - {"match_id"}

    forbidden_exact = {"FTHG", "FTAG", "FTR", "HS", "AS", "HST", "AST"}

    # Actual feature columns in parquet (excluding 6 metadata columns)
    meta_cols = {"match_id", "season", "Date", "HomeTeam", "AwayTeam", "FTR"}
    actual_features = [c for c in features_df.columns if c not in meta_cols]

    assert actual_features == feature_columns, (
        f"Features in parquet do not match configs/feature_columns.yaml. Diff: "
        f"{set(actual_features) ^ set(feature_columns)}"
    )

    for col in actual_features:
        assert not col.startswith("FT"), f"Feature column '{col}' starts with forbidden prefix 'FT'"
        assert col not in forbidden_exact, f"Feature column '{col}' is a post-kickoff core match column"
        assert col not in odds_cols, f"Feature column '{col}' is a bookmaker odds column"


def test_truncation_invariance(
    matches_core: pd.DataFrame,
    features_df: pd.DataFrame,
    feature_columns: list[str],
    seed: int,
):
    """
    Test 2a: For at least 300 randomly chosen matches (seeded) plus every match in the
    first matchweek of every season, recompute the match's features from only the rows
    with Date strictly earlier than that match's date, using the same feature function,
    and assert they equal the stored values (within floating-point tolerance, NaNs equal NaNs).
    """
    rng = np.random.default_rng(seed)
    all_seasons = sorted(matches_core["season"].unique())

    # 1. Matchweek 1 of every season (first 10 matches of each season)
    mw1_indices: list[int] = []
    for _, sdf in matches_core.groupby("season"):
        sdf_sorted = sdf.sort_values(["Date", "match_id"])
        mw1_indices.extend(sdf_sorted.head(10).index.tolist())

    # 2. 300 randomly chosen matches
    random_indices = rng.choice(len(matches_core), size=300, replace=False).tolist()

    test_indices = sorted(list(set(mw1_indices).union(set(random_indices))))
    assert len(test_indices) >= 500, f"Expected >= 500 test matches, got {len(test_indices)}"

    stored_by_id = features_df.set_index("match_id")

    for idx in test_indices:
        row = matches_core.loc[idx]
        m_id = row["match_id"]
        m_date = row["Date"]

        # Only rows strictly earlier than match date
        prior_matches = matches_core[matches_core["Date"] < m_date]

        recomputed = compute_match_features(row, prior_matches, known_seasons=all_seasons)
        stored_row = stored_by_id.loc[m_id]

        for col in feature_columns:
            val_rec = recomputed[col]
            val_sto = stored_row[col]

            if pd.isna(val_rec) and pd.isna(val_sto):
                continue

            assert not pd.isna(val_rec) and not pd.isna(val_sto), (
                f"NaN mismatch on match {m_id}, feature '{col}': recomputed={val_rec}, stored={val_sto}"
            )
            assert np.isclose(val_rec, val_sto, rtol=1e-7, atol=1e-7), (
                f"Value mismatch on match {m_id}, feature '{col}': recomputed={val_rec}, stored={val_sto}"
            )


def test_perturbation_invariance(
    matches_core: pd.DataFrame,
    features_df: pd.DataFrame,
    feature_columns: list[str],
    seed: int,
):
    """
    Test 2b: Pick 50 random matches. In a copy of the data, randomly change FTHG, FTAG, FTR
    and shots of the chosen match itself and of all later matches, rebuild features,
    and assert the features for the chosen matches did not change.
    """
    rng = np.random.default_rng(seed + 100)
    all_seasons = sorted(matches_core["season"].unique())

    chosen_indices = rng.choice(len(matches_core), size=50, replace=False).tolist()
    stored_by_id = features_df.set_index("match_id")

    for idx in chosen_indices:
        target_row = matches_core.loc[idx]
        m_id = target_row["match_id"]
        m_date = target_row["Date"]
        stored_row = stored_by_id.loc[m_id]

        # Copy data and perturb target match and all later matches
        pert_df = matches_core.copy()
        later_mask = pert_df["Date"] >= m_date

        n_pert = later_mask.sum()
        pert_df.loc[later_mask, "FTHG"] = rng.integers(10, 25, size=n_pert)
        pert_df.loc[later_mask, "FTAG"] = rng.integers(10, 25, size=n_pert)
        pert_df.loc[later_mask, "FTR"] = rng.choice(["H", "D", "A"], size=n_pert)
        pert_df.loc[later_mask, "HS"] = rng.integers(30, 60, size=n_pert)
        pert_df.loc[later_mask, "AS"] = rng.integers(30, 60, size=n_pert)
        pert_df.loc[later_mask, "HST"] = rng.integers(15, 30, size=n_pert)
        pert_df.loc[later_mask, "AST"] = rng.integers(15, 30, size=n_pert)

        # Recompute features for target match from perturbed dataset
        pert_prior = pert_df[pert_df["Date"] < m_date]
        pert_target_row = pert_df.loc[idx]

        new_features = compute_match_features(pert_target_row, pert_prior, known_seasons=all_seasons)

        for col in feature_columns:
            val_new = new_features[col]
            val_sto = stored_row[col]

            if pd.isna(val_new) and pd.isna(val_sto):
                continue

            assert not pd.isna(val_new) and not pd.isna(val_sto), (
                f"Perturbation caused NaN discrepancy on match {m_id}, feature '{col}': "
                f"new={val_new}, stored={val_sto}"
            )
            assert np.isclose(val_new, val_sto, rtol=1e-7, atol=1e-7), (
                f"Perturbation changed feature value on match {m_id}, feature '{col}': "
                f"new={val_new}, stored={val_sto}"
            )


def test_post_gap_reset_rolling_nans(matches_core: pd.DataFrame, features_df: pd.DataFrame):
    """
    Test: For every match where a team's previous match is more than 200 days earlier,
    assert that team's matches_since_reset is 0 and its rolling form features are NaN.
    """
    sorted_core = matches_core.sort_values(["Date", "match_id"]).reset_index(drop=True)
    stored_by_id = features_df.set_index("match_id")

    team_dates: dict[str, list[pd.Timestamp]] = {}
    for _, row in sorted_core.iterrows():
        d = row["Date"]
        for t in [row["HomeTeam"], row["AwayTeam"]]:
            if t not in team_dates:
                team_dates[t] = []
            team_dates[t].append(d)

    rolling_metrics = ["pts", "gf", "ga", "shots", "shots_against", "sot", "sot_against"]
    tested_count = 0

    for _, row in sorted_core.iterrows():
        m_id = row["match_id"]
        d = row["Date"]
        ht = row["HomeTeam"]
        at = row["AwayTeam"]
        feat_row = stored_by_id.loc[m_id]

        # Check HomeTeam
        h_dates = [x for x in team_dates[ht] if x < d]
        if len(h_dates) > 0 and (d - h_dates[-1]).days > 200:
            tested_count += 1
            assert feat_row["home_matches_since_reset"] == 0.0, (
                f"Expected 0.0 matches_since_reset for home team {ht} in match {m_id}"
            )
            for m in rolling_metrics:
                assert pd.isna(feat_row[f"home_roll_{m}_5"]), (
                    f"Expected NaN home_roll_{m}_5 for {ht} in match {m_id}"
                )
                assert pd.isna(feat_row[f"home_roll_{m}_10"]), (
                    f"Expected NaN home_roll_{m}_10 for {ht} in match {m_id}"
                )
                assert pd.isna(feat_row[f"home_venue_roll_{m}_5"]), (
                    f"Expected NaN home_venue_roll_{m}_5 for {ht} in match {m_id}"
                )

        # Check AwayTeam
        a_dates = [x for x in team_dates[at] if x < d]
        if len(a_dates) > 0 and (d - a_dates[-1]).days > 200:
            tested_count += 1
            assert feat_row["away_matches_since_reset"] == 0.0, (
                f"Expected 0.0 matches_since_reset for away team {at} in match {m_id}"
            )
            for m in rolling_metrics:
                assert pd.isna(feat_row[f"away_roll_{m}_5"]), (
                    f"Expected NaN away_roll_{m}_5 for {at} in match {m_id}"
                )
                assert pd.isna(feat_row[f"away_roll_{m}_10"]), (
                    f"Expected NaN away_roll_{m}_10 for {at} in match {m_id}"
                )
                assert pd.isna(feat_row[f"away_venue_roll_{m}_5"]), (
                    f"Expected NaN away_venue_roll_{m}_5 for {at} in match {m_id}"
                )

    assert tested_count == 49, f"Expected exactly 49 post-gap team matches, found {tested_count}"


def test_hull_and_crystal_palace_2013_nan_rolling(features_df: pd.DataFrame):
    """
    Test: Assert Hull and Crystal Palace have NaN rolling features in their first 2013/14 matches.
    """
    m1314 = features_df[features_df["season"] == "2013/14"].sort_values(["Date", "match_id"])
    rolling_metrics = ["pts", "gf", "ga", "shots", "shots_against", "sot", "sot_against"]

    # Hull's first match of 2013/14: Chelsea vs Hull (2013-08-18)
    hull_m1 = m1314[(m1314["HomeTeam"] == "Hull") | (m1314["AwayTeam"] == "Hull")].iloc[0]
    assert hull_m1["AwayTeam"] == "Hull"
    assert hull_m1["away_matches_since_reset"] == 0.0
    for m in rolling_metrics:
        assert pd.isna(hull_m1[f"away_roll_{m}_5"]), f"Expected NaN away_roll_{m}_5 for Hull in match {hull_m1['match_id']}"
        assert pd.isna(hull_m1[f"away_roll_{m}_10"]), f"Expected NaN away_roll_{m}_10 for Hull in match {hull_m1['match_id']}"
        assert pd.isna(hull_m1[f"away_venue_roll_{m}_5"]), f"Expected NaN away_venue_roll_{m}_5 for Hull in match {hull_m1['match_id']}"

    # Crystal Palace's first match of 2013/14: Crystal Palace vs Tottenham (2013-08-18)
    palace_m1 = m1314[(m1314["HomeTeam"] == "Crystal Palace") | (m1314["AwayTeam"] == "Crystal Palace")].iloc[0]
    assert palace_m1["HomeTeam"] == "Crystal Palace"
    assert palace_m1["home_matches_since_reset"] == 0.0
    for m in rolling_metrics:
        assert pd.isna(palace_m1[f"home_roll_{m}_5"]), f"Expected NaN home_roll_{m}_5 for Palace in match {palace_m1['match_id']}"
        assert pd.isna(palace_m1[f"home_roll_{m}_10"]), f"Expected NaN home_roll_{m}_10 for Palace in match {palace_m1['match_id']}"
        assert pd.isna(palace_m1[f"home_venue_roll_{m}_5"]), f"Expected NaN home_venue_roll_{m}_5 for Palace in match {palace_m1['match_id']}"
