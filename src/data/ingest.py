"""
Data ingestion and cleaning pipeline for EPL match data.

Transforms raw season CSVs from football-data.co.uk into a single,
clean, standardized match table saved in Parquet format.
"""
from __future__ import annotations

import csv
from datetime import datetime
import io
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Core non-odds columns present in football-data files
CORE_KEEP_COLUMNS = [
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

# Non-odds columns to exclude from the odds column collection
NON_ODDS_COLUMNS = {
    "Div",
    "Date",
    "Time",
    "HomeTeam",
    "AwayTeam",
    "Referee",
    "Attendance",
    "FTHG",
    "FTAG",
    "FTR",
    "HTHG",
    "HTAG",
    "HTR",
    "HS",
    "AS",
    "HST",
    "AST",
    "HHW",
    "AHW",
    "HC",
    "AC",
    "HF",
    "AF",
    "HY",
    "AY",
    "HR",
    "AR",
    "HBP",
    "ABP",
    "HO",
    "AO",
}


def slugify(text: str) -> str:
    """Create an alphanumeric slug from a string."""
    return re.sub(r"[^a-zA-Z0-9]+", "", text)


def season_code_to_label(season_code: str) -> str:
    """
    Convert a 4-digit season code like '0001' or '1314' to '2000/01' or '2013/14'.
    
    Parameters
    ----------
    season_code : str
        4-digit season string, e.g. '0001' or '2526'.
        
    Returns
    -------
    str
        Human-readable season label like '2000/01' or '2025/26'.
    """
    if len(season_code) != 4 or not season_code.isdigit():
        raise ValueError(f"Invalid season code: {season_code}. Expected 4 digits.")
    s_start = int(season_code[:2])
    # 00..68 maps to 2000..2068, 69..99 maps to 1969..1999
    start_year = 2000 + s_start if s_start < 70 else 1900 + s_start
    return f"{start_year}/{season_code[2:]}"


def load_team_mapping(config_path: Path | str = "configs/team_names.yaml") -> Dict[str, str]:
    """Load canonical team name mapping from YAML config."""
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Team mapping file not found: {config_file}")
    with open(config_file, "r", encoding="utf-8") as f:
        mapping = yaml.safe_load(f)
    if not isinstance(mapping, dict):
        raise ValueError(f"Expected dict in {config_file}, got {type(mapping)}")
    return mapping


def parse_date(date_str: str, file_name: str = "", line_num: int = 0) -> datetime:
    """
    Parse date string supporting 2-digit and 4-digit years (%d/%m/%Y and %d/%m/%y).
    
    Raises ValueError with details if parsing fails.
    """
    cleaned = date_str.strip()
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(cleaned, fmt)
        except ValueError:
            pass
    err_msg = f"Failed to parse date '{date_str}' in {file_name} at row {line_num}"
    logger.error(err_msg)
    raise ValueError(err_msg)


def read_raw_csv_lines(file_path: Path) -> Tuple[List[str], List[List[str]], int]:
    """
    Read raw CSV file with UTF-8 and latin-1 fallback, stripping BOM and trailing commas.
    
    Returns (header, non_empty_rows, empty_rows_count).
    """
    encoding = "utf-8"
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
    except UnicodeDecodeError:
        logger.info("Falling back to latin-1 encoding for %s", file_path.name)
        encoding = "latin-1"
        with open(file_path, "r", encoding="latin-1") as f:
            content = f.read()

    reader = csv.reader(io.StringIO(content))
    try:
        header = next(reader)
    except StopIteration:
        raise ValueError(f"Empty raw CSV file: {file_path}")

    # Strip BOM and whitespace from column names
    header = [c.lstrip("\ufeff").strip() for c in header]
    # Remove any completely empty column names at trailing edge of header
    while header and not header[-1]:
        header.pop()

    header_len = len(header)
    rows: List[List[str]] = []
    empty_rows_count = 0

    for line_idx, row in enumerate(reader, start=2):
        # Check if row is entirely empty
        if not row or not any(cell.strip() for cell in row):
            empty_rows_count += 1
            continue

        # If row has extra trailing columns (empty commas), trim to header length
        if len(row) > header_len:
            extra = row[header_len:]
            non_empty_extra = [c for c in extra if c.strip()]
            if non_empty_extra:
                logger.warning(
                    "%s row %d has non-empty extra fields beyond header: %s",
                    file_path.name,
                    line_idx,
                    non_empty_extra,
                )
            row = row[:header_len]
        elif len(row) < header_len:
            # Pad row if shorter than header
            row = row + [""] * (header_len - len(row))

        rows.append(row)

    return header, rows, empty_rows_count


def ingest_season(
    file_path: Path,
    team_mapping: Dict[str, str],
) -> pd.DataFrame:
    """
    Ingest and clean a single season raw CSV file.
    """
    season_code = file_path.stem
    season_label = season_code_to_label(season_code)
    header, raw_rows, empty_count = read_raw_csv_lines(file_path)

    if empty_count > 0:
        logger.info(
            "Season %s (%s): dropped %d fully empty row(s)",
            season_code,
            season_label,
            empty_count,
        )

    col_to_idx = {col: i for i, col in enumerate(header)}

    # Ensure required core columns are present
    for req_col in CORE_KEEP_COLUMNS:
        if req_col not in col_to_idx:
            raise KeyError(f"Required column '{req_col}' missing from {file_path.name}")

    # Discover bookmaker odds columns in this season
    season_odds_cols = [c for c in header if c and c not in NON_ODDS_COLUMNS]

    records = []
    for line_idx, row in enumerate(raw_rows, start=2):
        raw_date = row[col_to_idx["Date"]]
        parsed_dt = parse_date(raw_date, file_path.name, line_idx)

        raw_home = row[col_to_idx["HomeTeam"]].strip()
        raw_away = row[col_to_idx["AwayTeam"]].strip()

        if raw_home not in team_mapping:
            raise KeyError(
                f"Unknown team '{raw_home}' in {file_path.name} row {line_idx}. "
                "Update configs/team_names.yaml."
            )
        if raw_away not in team_mapping:
            raise KeyError(
                f"Unknown team '{raw_away}' in {file_path.name} row {line_idx}. "
                "Update configs/team_names.yaml."
            )

        home_team = team_mapping[raw_home]
        away_team = team_mapping[raw_away]

        fthg = int(row[col_to_idx["FTHG"]].strip())
        ftag = int(row[col_to_idx["FTAG"]].strip())
        ftr = row[col_to_idx["FTR"]].strip()

        hs = float(row[col_to_idx["HS"]].strip()) if row[col_to_idx["HS"]].strip() else np.nan
        as_ = float(row[col_to_idx["AS"]].strip()) if row[col_to_idx["AS"]].strip() else np.nan
        hst = float(row[col_to_idx["HST"]].strip()) if row[col_to_idx["HST"]].strip() else np.nan
        ast = float(row[col_to_idx["AST"]].strip()) if row[col_to_idx["AST"]].strip() else np.nan

        record: Dict[str, Any] = {
            "season": season_label,
            "season_code": season_code,
            "Date": parsed_dt,
            "HomeTeam": home_team,
            "AwayTeam": away_team,
            "FTHG": fthg,
            "FTAG": ftag,
            "FTR": ftr,
            "HS": hs,
            "AS": as_,
            "HST": hst,
            "AST": ast,
        }

        # Populate odds columns
        for o_col in season_odds_cols:
            val_str = row[col_to_idx[o_col]].strip()
            if val_str:
                try:
                    record[o_col] = float(val_str)
                except ValueError:
                    logger.warning(
                        "Could not parse float in %s row %d col %s: '%s'",
                        file_path.name,
                        line_idx,
                        o_col,
                        val_str,
                    )
                    record[o_col] = np.nan
            else:
                record[o_col] = np.nan

        records.append(record)

    df_season = pd.DataFrame(records)
    logger.info(
        "Season %s (%s): ingested %d matches, %d odds columns",
        season_code,
        season_label,
        len(df_season),
        len(season_odds_cols),
    )
    return df_season


def ingest_all_matches(
    raw_dir: Path | str = "data/raw",
    config_path: Path | str = "configs/team_names.yaml",
    output_path: Optional[Path | str] = "data/interim/matches.parquet",
) -> pd.DataFrame:
    """
    Ingest all raw season files, normalize teams, construct stable match_ids,
    sort, and write to Parquet.
    """
    raw_path = Path(raw_dir)
    team_mapping = load_team_mapping(config_path)

    season_files = sorted(raw_path.glob("*.csv"))
    if not season_files:
        raise FileNotFoundError(f"No CSV files found in {raw_path}")

    season_dfs = []
    all_odds_cols: Set[str] = set()

    for sf in season_files:
        # Skip current incomplete season if any 2627 file is accidentally placed
        if sf.stem == "2627":
            logger.warning("Skipping current incomplete season 2627: %s", sf.name)
            continue
        sdf = ingest_season(sf, team_mapping)
        season_dfs.append(sdf)
        odds_in_df = {
            c
            for c in sdf.columns
            if c not in CORE_KEEP_COLUMNS and c not in ("season", "season_code")
        }
        all_odds_cols.update(odds_in_df)

    combined_df = pd.concat(season_dfs, ignore_index=True)
    combined_df = combined_df.copy()  # Defragment DataFrame

    # Generate stable deterministic match_id
    # Format: EPL_{season_code}_{YYYYMMDD}_{HomeTeamSlug}_{AwayTeamSlug}
    date_strs = combined_df["Date"].dt.strftime("%Y%m%d")
    home_slugs = combined_df["HomeTeam"].apply(slugify)
    away_slugs = combined_df["AwayTeam"].apply(slugify)
    combined_df["match_id"] = (
        "EPL_"
        + combined_df["season_code"]
        + "_"
        + date_strs
        + "_"
        + home_slugs
        + "_"
        + away_slugs
    )

    # Sort by Date ascending, then by HomeTeam ascending
    combined_df = combined_df.sort_values(
        by=["Date", "HomeTeam"], ascending=[True, True]
    ).reset_index(drop=True)

    # Organize column order: match_id, season, Date, HomeTeam, AwayTeam, core stats, then sorted odds
    sorted_odds = sorted(list(all_odds_cols))
    column_order = [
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
    ] + sorted_odds

    # Any missing odds column in a season naturally becomes NaN
    for col in sorted_odds:
        if col not in combined_df.columns:
            combined_df[col] = np.nan

    combined_df = combined_df[column_order]

    # Save to parquet if requested
    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        combined_df.to_parquet(out_file, engine="pyarrow", index=False)
        logger.info(
            "Wrote cleaned dataset to %s (%d rows, %d columns)",
            out_file,
            len(combined_df),
            len(combined_df.columns),
        )

    return combined_df


def get_team_appearances(
    raw_dir: Path | str = "data/raw",
    config_path: Path | str = "configs/team_names.yaml",
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """
    Inspect raw data and team mapping to report teams appearing in all vs only some seasons.
    
    Returns (all_season_teams, some_season_teams).
    """
    raw_path = Path(raw_dir)
    team_mapping = load_team_mapping(config_path)
    season_files = sorted(raw_path.glob("*.csv"))
    season_files = [f for f in season_files if f.stem != "2627"]
    total_seasons = len(season_files)

    appearances: Dict[str, Set[str]] = {canonical: set() for canonical in set(team_mapping.values())}

    for sf in season_files:
        label = season_code_to_label(sf.stem)
        header, rows, _ = read_raw_csv_lines(sf)
        h_idx = header.index("HomeTeam")
        a_idx = header.index("AwayTeam")
        for r in rows:
            raw_h = r[h_idx].strip()
            raw_a = r[a_idx].strip()
            appearances[team_mapping[raw_h]].add(label)
            appearances[team_mapping[raw_a]].add(label)

    all_seasons_teams = {
        team: sorted(list(seasons))
        for team, seasons in appearances.items()
        if len(seasons) == total_seasons
    }
    some_seasons_teams = {
        team: sorted(list(seasons))
        for team, seasons in appearances.items()
        if 0 < len(seasons) < total_seasons
    }

    return all_seasons_teams, some_seasons_teams


if __name__ == "__main__":
    df = ingest_all_matches()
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
    odds_cols = ["match_id"] + [c for c in df.columns if c not in core_cols]
    df[core_cols].to_parquet("data/interim/matches_core.parquet", engine="pyarrow", index=False)
    df[odds_cols].to_parquet("data/interim/odds.parquet", engine="pyarrow", index=False)
    print(f"Successfully processed {len(df)} matches across {df['season'].nunique()} seasons.")
    print("Columns:", len(df.columns))
