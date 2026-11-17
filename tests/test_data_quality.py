"""
Pytest validation suite for cleaned EPL match dataset (data/interim/matches.parquet).

Validates:
1. Exactly 380 matches per season.
2. No duplicate (Date, HomeTeam, AwayTeam) fixtures.
3. FTR agrees with FTHG and FTAG for every row.
4. Every team plays exactly 38 matches per season (19 home, 19 away).
5. No team appears under two different names.
"""
from pathlib import Path
import pytest
import pandas as pd
import yaml

PARQUET_PATH = Path("data/interim/matches.parquet")
CONFIG_PATH = Path("configs/team_names.yaml")


@pytest.fixture(scope="session")
def matches_df() -> pd.DataFrame:
    """Load the cleaned matches parquet dataset."""
    assert PARQUET_PATH.exists(), f"Parquet file {PARQUET_PATH} does not exist. Run ingest first."
    df = pd.read_parquet(PARQUET_PATH)
    return df


@pytest.fixture(scope="session")
def team_mapping() -> dict[str, str]:
    """Load canonical team name mapping."""
    assert CONFIG_PATH.exists(), f"Config file {CONFIG_PATH} does not exist."
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        mapping = yaml.safe_load(f)
    return mapping


def test_total_matches_and_seasons(matches_df: pd.DataFrame):
    """Verify total match count and season count across 2000/01 to 2025/26 (26 seasons)."""
    assert len(matches_df) == 9880, f"Expected 9880 matches, got {len(matches_df)}"
    seasons = matches_df["season"].unique()
    assert len(seasons) == 26, f"Expected 26 seasons, got {len(seasons)}"


def test_each_season_has_380_matches(matches_df: pd.DataFrame):
    """Validation: Each season has exactly 380 matches. List any that does not."""
    counts = matches_df.groupby("season").size()
    non_380 = counts[counts != 380]
    assert len(non_380) == 0, f"Seasons with non-380 matches: {non_380.to_dict()}"


def test_no_duplicate_fixtures(matches_df: pd.DataFrame):
    """Validation: No duplicate (Date, HomeTeam, AwayTeam)."""
    dup_fixtures = matches_df.duplicated(subset=["Date", "HomeTeam", "AwayTeam"], keep=False)
    assert not dup_fixtures.any(), f"Found duplicate fixtures:\n{matches_df[dup_fixtures]}"

    dup_ids = matches_df["match_id"].duplicated(keep=False)
    assert not dup_ids.any(), f"Found duplicate match_ids:\n{matches_df[dup_ids]}"


def test_ftr_agrees_with_goals(matches_df: pd.DataFrame):
    """Validation: FTR agrees with FTHG and FTAG for every row."""
    # Expected FTR
    expected_ftr = pd.Series("D", index=matches_df.index)
    expected_ftr[matches_df["FTHG"] > matches_df["FTAG"]] = "H"
    expected_ftr[matches_df["FTAG"] > matches_df["FTHG"]] = "A"

    mismatches = matches_df[matches_df["FTR"] != expected_ftr]
    assert len(mismatches) == 0, (
        f"Found {len(mismatches)} rows where FTR disagrees with FTHG/FTAG:\n"
        f"{mismatches[['match_id', 'Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR']]}"
    )


def test_every_team_plays_38_matches_per_season(matches_df: pd.DataFrame):
    """Validation: Every team plays 38 matches in every season (19 home, 19 away)."""
    for season, sdf in matches_df.groupby("season"):
        teams = set(sdf["HomeTeam"]).union(set(sdf["AwayTeam"]))
        assert len(teams) == 20, f"Season {season} has {len(teams)} teams instead of 20: {teams}"

        home_counts = sdf["HomeTeam"].value_counts()
        away_counts = sdf["AwayTeam"].value_counts()

        for team in teams:
            h_count = home_counts.get(team, 0)
            a_count = away_counts.get(team, 0)
            total_count = h_count + a_count

            assert h_count == 19, (
                f"Season {season}, team '{team}' played {h_count} home matches (expected 19)"
            )
            assert a_count == 19, (
                f"Season {season}, team '{team}' played {a_count} away matches (expected 19)"
            )
            assert total_count == 38, (
                f"Season {season}, team '{team}' played {total_count} total matches (expected 38)"
            )


def test_no_team_appears_under_two_different_names(
    matches_df: pd.DataFrame, team_mapping: dict[str, str]
):
    """
    Validation: No team appears under two different names.
    - Canonical mapping is consistent.
    - In the dataset, only canonical team names appear.
    - Exactly 46 unique canonical clubs appear across all 26 seasons.
    """
    all_teams_in_data = set(matches_df["HomeTeam"]).union(set(matches_df["AwayTeam"]))
    canonical_names = set(team_mapping.values())

    # Every team in data must be in canonical mapping
    unknown_teams = all_teams_in_data - canonical_names
    assert len(unknown_teams) == 0, f"Unknown teams in dataset: {unknown_teams}"

    # Across all seasons, exactly 46 distinct teams participate
    assert len(all_teams_in_data) == 46, (
        f"Expected exactly 46 distinct teams across 2000/01-2025/26, got {len(all_teams_in_data)}: {sorted(all_teams_in_data)}"
    )


def test_core_columns_non_null(matches_df: pd.DataFrame):
    """Verify that core match statistics and metadata have zero nulls."""
    core_cols = [
        "match_id",
        "season",
        "Date",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG",
        "FTR",
        "HS",
        "AS",
        "HST",
        "AST",
    ]
    for col in core_cols:
        null_count = matches_df[col].isnull().sum()
        assert null_count == 0, f"Column '{col}' has {null_count} nulls (expected 0)"


def test_sorting_order(matches_df: pd.DataFrame):
    """Verify matches are sorted by Date ascending, then by HomeTeam ascending."""
    sorted_df = matches_df.sort_values(
        by=["Date", "HomeTeam"], ascending=[True, True]
    ).reset_index(drop=True)

    pd.testing.assert_series_equal(matches_df["match_id"], sorted_df["match_id"])
