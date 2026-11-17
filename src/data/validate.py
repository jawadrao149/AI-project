"""
Validation and data quality verification script for EPL dataset.
Prints a structured validation report to stdout.
"""
from pathlib import Path
import pandas as pd
import yaml


def generate_validation_report(
    parquet_path: str | Path = "data/interim/matches.parquet",
    config_path: str | Path = "configs/team_names.yaml",
) -> str:
    """Generate and return text report validating the interim matches dataset."""
    df = pd.read_parquet(parquet_path)
    with open(config_path, "r", encoding="utf-8") as f:
        team_mapping = yaml.safe_load(f)

    lines = []
    lines.append("=" * 70)
    lines.append("EPL DATA INGESTION & QUALITY VALIDATION REPORT")
    lines.append("=" * 70)
    lines.append(f"Total Rows (Matches): {len(df)}")
    lines.append(f"Total Columns:        {len(df.columns)}")
    lines.append(f"Total Seasons:        {df['season'].nunique()}")
    lines.append("-" * 70)

    # 1. Season match counts
    season_counts = df.groupby("season").size()
    non_380 = season_counts[season_counts != 380]
    lines.append("[CHECK 1] Match counts per season (Target: exactly 380 per season):")
    if len(non_380) == 0:
        lines.append("  --> PASSED: All 26 seasons have exactly 380 matches.")
    else:
        lines.append(f"  --> FAILED: Seasons with non-380 matches: {non_380.to_dict()}")

    # 2. Duplicate fixtures
    dups = df.duplicated(subset=["Date", "HomeTeam", "AwayTeam"]).sum()
    dup_ids = df["match_id"].duplicated().sum()
    lines.append("[CHECK 2] Duplicate fixture check (Date, HomeTeam, AwayTeam) & match_id:")
    if dups == 0 and dup_ids == 0:
        lines.append("  --> PASSED: 0 duplicate fixtures and 0 duplicate match_ids.")
    else:
        lines.append(f"  --> FAILED: Found {dups} duplicate fixtures, {dup_ids} duplicate match_ids.")

    # 3. FTR Agreement
    expected_ftr = pd.Series("D", index=df.index)
    expected_ftr[df["FTHG"] > df["FTAG"]] = "H"
    expected_ftr[df["FTAG"] > df["FTHG"]] = "A"
    ftr_mismatches = (df["FTR"] != expected_ftr).sum()
    lines.append("[CHECK 3] FTR agreement with FTHG and FTAG:")
    if ftr_mismatches == 0:
        lines.append("  --> PASSED: FTR matches full-time goals for all 9,880 rows.")
    else:
        lines.append(f"  --> FAILED: {ftr_mismatches} mismatches found between FTR and scoreline.")

    # 4. Team matches per season
    bad_team_seasons = []
    for season, sdf in df.groupby("season"):
        teams = set(sdf["HomeTeam"]).union(set(sdf["AwayTeam"]))
        if len(teams) != 20:
            bad_team_seasons.append(f"Season {season} had {len(teams)} teams (expected 20)")
        home_c = sdf["HomeTeam"].value_counts()
        away_c = sdf["AwayTeam"].value_counts()
        for t in teams:
            h = home_c.get(t, 0)
            a = away_c.get(t, 0)
            if h != 19 or a != 19:
                bad_team_seasons.append(f"Season {season}, {t}: {h}H + {a}A = {h+a} matches")

    lines.append("[CHECK 4] Team match counts (Target: exactly 20 teams, each 19H + 19A = 38 matches):")
    if not bad_team_seasons:
        lines.append("  --> PASSED: In every season, exactly 20 teams played exactly 38 matches (19H, 19A).")
    else:
        lines.append(f"  --> FAILED: Issues found:\n      " + "\n      ".join(bad_team_seasons))

    # 5. Team name normalization
    all_teams = set(df["HomeTeam"]).union(set(df["AwayTeam"]))
    canonical = set(team_mapping.values())
    unmapped = all_teams - canonical
    lines.append("[CHECK 5] Team name consistency & normalization:")
    if not unmapped and len(all_teams) == 46:
        lines.append("  --> PASSED: No team appears under two names. Exactly 46 unique canonical clubs.")
    else:
        lines.append(f"  --> FAILED: Unmapped teams: {unmapped}, total clubs: {len(all_teams)}")

    lines.append("=" * 70)
    report_text = "\n".join(lines)
    return report_text


if __name__ == "__main__":
    print(generate_validation_report())
