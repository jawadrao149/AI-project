"""
Phase 8 Step 1: Live 2026/27 Results & Upcoming Fixtures Fetcher (`python -m src.live.fetch`).

Responsibilities:
- Download the current-season results CSV (`https://www.football-data.co.uk/mmz4281/2627/E0.csv`)
  and discover/download the upcoming EPL fixtures CSV linked from
  `https://www.football-data.co.uk/matches.php` (`https://www.football-data.co.uk/fixtures.csv`),
  verifying `Div = E0` rows with `Date, HomeTeam, AwayTeam` and optional `Time, B365H, B365D, B365A`.
- If automatic fixtures download fails or has no upcoming unplayed `Div = E0` fixtures,
  support a manual fallback file `data/live/manual_fixtures.csv` with columns
  `Date, Time (optional), HomeTeam, AwayTeam, B365H, B365D, B365A (odds optional)`.
- Save every raw download unchanged under `data/live/raw/` with a UTC timestamp in the
  file name (`E0_2627_<UTC_TS>.csv`, `fixtures_<UTC_TS>.csv`), never overwriting an
  existing raw file.
- Reuse the cleaning logic from `src/data/ingest.py` (`read_raw_csv_lines`, `parse_date`,
  `slugify`, `season_code_to_label`, `load_team_mapping`).
- Normalise team names using `configs/team_names.yaml` merged with
  `configs/live/live_team_names.yaml`. Raise a loud `ValueError` listing all unmapped
  team names if any team cannot be mapped.
- Write `data/live/results_2026_27.parquet` (exact 12 columns of `matches_core.parquet`,
  containing only played matches) and `data/live/fixtures_upcoming.parquet` (containing
  only matches not yet played in `results_2026_27.parquet`, with no outcome columns at all).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any
from urllib.parse import urljoin

import numpy as np
import pandas as pd
import requests
import yaml

from src.data.ingest import (
    load_team_mapping,
    parse_date,
    read_raw_csv_lines,
    season_code_to_label,
    slugify,
)
from src.experiments.run_final import compute_file_sha256

LIVE_SEASON_CODE = "2627"
LIVE_SEASON_LABEL = season_code_to_label(LIVE_SEASON_CODE)  # "2026/27"

RESULTS_2627_URL = "https://www.football-data.co.uk/mmz4281/2627/E0.csv"
MATCHES_PAGE_URL = "https://www.football-data.co.uk/matches.php"
DEFAULT_FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"

TEAM_NAMES_YAML = Path("configs/team_names.yaml")
LIVE_TEAM_NAMES_YAML = Path("configs/live/live_team_names.yaml")

LIVE_RAW_DIR = Path("data/live/raw")
MANUAL_FIXTURES_CSV = Path("data/live/manual_fixtures.csv")
RESULTS_2026_27_PARQUET = Path("data/live/results_2026_27.parquet")
FIXTURES_UPCOMING_PARQUET = Path("data/live/fixtures_upcoming.parquet")
FETCH_METADATA_YAML = Path("data/live/fetch_metadata.yaml")

CORE_COLUMNS: list[str] = [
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

UPCOMING_FIXTURE_COLUMNS: list[str] = [
    "match_id",
    "season",
    "Date",
    "Time",
    "HomeTeam",
    "AwayTeam",
    "B365H",
    "B365D",
    "B365A",
]

OUTCOME_FORBIDDEN_COLUMNS: frozenset[str] = frozenset({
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
})


def load_combined_team_mapping(
    base_config_path: str | Path = TEAM_NAMES_YAML,
    live_config_path: str | Path = LIVE_TEAM_NAMES_YAML,
) -> dict[str, str]:
    """
    Load canonical team name mapping from `configs/team_names.yaml` and merge
    `configs/live/live_team_names.yaml` on top of it.
    """
    mapping = dict(load_team_mapping(base_config_path))
    live_p = Path(live_config_path)
    if live_p.exists():
        with open(live_p, "r", encoding="utf-8") as f:
            live_map = yaml.safe_load(f) or {}
        if not isinstance(live_map, dict):
            raise ValueError(f"Expected dict in {live_p}, got {type(live_map)}")
        for raw_name, canonical_name in live_map.items():
            mapping[str(raw_name)] = str(canonical_name)
    return mapping


def validate_and_map_teams(
    raw_names: list[str],
    team_mapping: dict[str, str],
    source_name: str = "",
) -> list[str]:
    """
    Map a list of raw team names to canonical team names.
    Raises ValueError listing ALL unmapped names if any name is unknown.
    """
    unmapped = sorted({name.strip() for name in raw_names if name.strip() not in team_mapping})
    if unmapped:
        src_note = f" in {source_name}" if source_name else ""
        raise ValueError(
            f"Unmapped team name(s){src_note}: {unmapped}. "
            "Add them to configs/live/live_team_names.yaml without guessing."
        )
    return [team_mapping[name.strip()] for name in raw_names]


def build_match_id(
    season_code: str,
    match_date: pd.Timestamp | datetime,
    home_team: str,
    away_team: str,
) -> str:
    """
    Build deterministic `match_id` identical to `src/data/ingest.py`:
        EPL_{season_code}_{YYYYMMDD}_{HomeTeamSlug}_{AwayTeamSlug}
    """
    dt = pd.to_datetime(match_date)
    return f"EPL_{season_code}_{dt.strftime('%Y%m%d')}_{slugify(home_team)}_{slugify(away_team)}"


def save_raw_bytes_immutable(
    content: bytes,
    prefix: str,
    raw_dir: str | Path = LIVE_RAW_DIR,
    utc_now: datetime | None = None,
) -> Path:
    """
    Save raw downloaded bytes unchanged under `data/live/raw/` with a UTC timestamp
    in the filename. Never overwrites an existing raw file.
    """
    out_dir = Path(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    now = utc_now or datetime.now(timezone.utc)
    ts_str = now.strftime("%Y%m%dT%H%M%SZ")
    candidate = out_dir / f"{prefix}_{ts_str}.csv"
    suffix_idx = 1
    while candidate.exists():
        candidate = out_dir / f"{prefix}_{ts_str}_{suffix_idx}.csv"
        suffix_idx += 1
    candidate.write_bytes(content)
    return candidate


def discover_fixtures_url(
    matches_page_url: str = MATCHES_PAGE_URL,
    default_url: str = DEFAULT_FIXTURES_URL,
    timeout: int = 15,
) -> str:
    """
    Inspect `https://www.football-data.co.uk/matches.php` to find the linked main-leagues
    fixtures CSV URL (`https://www.football-data.co.uk/fixtures.csv`).
    """
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(matches_page_url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    links = re.findall(r'href=["\']([^"\']*fixtures\.csv[^"\']*)["\']', resp.text, flags=re.IGNORECASE)
    if links:
        return urljoin(matches_page_url, links[0])
    return default_url


def parse_live_results_csv(
    csv_path: str | Path,
    team_mapping: dict[str, str],
    season_code: str = LIVE_SEASON_CODE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Parse a raw `E0.csv` file using `read_raw_csv_lines` and `parse_date` from `src/data/ingest.py`.
    Returns:
      - `played_df`: DataFrame of played matches with the exact 12 `matches_core.parquet` columns.
      - `unplayed_from_e0_df`: Any rows in `E0.csv` that lack `FTHG/FTAG/FTR` outcomes, formatted as
        upcoming fixtures (`UPCOMING_FIXTURE_COLUMNS`).
    """
    file_p = Path(csv_path)
    season_label = season_code_to_label(season_code)
    header, raw_rows, _ = read_raw_csv_lines(file_p)
    col_to_idx = {col: i for i, col in enumerate(header)}

    for req_col in ("Date", "HomeTeam", "AwayTeam"):
        if req_col not in col_to_idx:
            raise KeyError(f"Required column '{req_col}' missing from {file_p.name}")

    # Filter to Div == E0 if Div column exists (or rows where Date & teams are non-empty)
    candidate_rows: list[tuple[int, list[str]]] = []
    raw_team_list: list[str] = []
    for line_idx, row in enumerate(raw_rows, start=2):
        if "Div" in col_to_idx:
            div_val = row[col_to_idx["Div"]].strip()
            if div_val and div_val != "E0":
                continue
        raw_d = row[col_to_idx["Date"]].strip()
        raw_h = row[col_to_idx["HomeTeam"]].strip()
        raw_a = row[col_to_idx["AwayTeam"]].strip()
        if not raw_d or not raw_h or not raw_a:
            continue
        candidate_rows.append((line_idx, row))
        raw_team_list.extend([raw_h, raw_a])

    # Validate all team names upfront so any unmapped names are reported together
    validate_and_map_teams(raw_team_list, team_mapping, source_name=file_p.name)

    played_records: list[dict[str, Any]] = []
    unplayed_records: list[dict[str, Any]] = []

    for line_idx, row in candidate_rows:
        parsed_dt = pd.Timestamp(parse_date(row[col_to_idx["Date"]], file_p.name, line_idx))
        home_team = team_mapping[row[col_to_idx["HomeTeam"]].strip()]
        away_team = team_mapping[row[col_to_idx["AwayTeam"]].strip()]
        mid = build_match_id(season_code, parsed_dt, home_team, away_team)

        fthg_str = row[col_to_idx["FTHG"]].strip() if "FTHG" in col_to_idx else ""
        ftag_str = row[col_to_idx["FTAG"]].strip() if "FTAG" in col_to_idx else ""
        ftr_str = row[col_to_idx["FTR"]].strip() if "FTR" in col_to_idx else ""

        if fthg_str and ftag_str and ftr_str in ("H", "D", "A"):
            fthg = int(float(fthg_str))
            ftag = int(float(ftag_str))
            hs = (
                float(row[col_to_idx["HS"]].strip())
                if "HS" in col_to_idx and row[col_to_idx["HS"]].strip()
                else np.nan
            )
            as_ = (
                float(row[col_to_idx["AS"]].strip())
                if "AS" in col_to_idx and row[col_to_idx["AS"]].strip()
                else np.nan
            )
            hst = (
                float(row[col_to_idx["HST"]].strip())
                if "HST" in col_to_idx and row[col_to_idx["HST"]].strip()
                else np.nan
            )
            ast = (
                float(row[col_to_idx["AST"]].strip())
                if "AST" in col_to_idx and row[col_to_idx["AST"]].strip()
                else np.nan
            )
            played_records.append({
                "match_id": mid,
                "season": season_label,
                "Date": parsed_dt,
                "HomeTeam": home_team,
                "AwayTeam": away_team,
                "FTHG": fthg,
                "FTAG": ftag,
                "FTR": ftr_str,
                "HS": hs,
                "AS": as_,
                "HST": hst,
                "AST": ast,
            })
        else:
            time_str = row[col_to_idx["Time"]].strip() if "Time" in col_to_idx else ""
            b365h = _parse_optional_float(row[col_to_idx["B365H"]]) if "B365H" in col_to_idx else np.nan
            b365d = _parse_optional_float(row[col_to_idx["B365D"]]) if "B365D" in col_to_idx else np.nan
            b365a = _parse_optional_float(row[col_to_idx["B365A"]]) if "B365A" in col_to_idx else np.nan
            unplayed_records.append({
                "match_id": mid,
                "season": season_label,
                "Date": parsed_dt,
                "Time": time_str,
                "HomeTeam": home_team,
                "AwayTeam": away_team,
                "B365H": b365h,
                "B365D": b365d,
                "B365A": b365a,
            })

    if played_records:
        played_df = (
            pd.DataFrame(played_records)[CORE_COLUMNS]
            .sort_values(["Date", "HomeTeam"])
            .drop_duplicates(subset=["match_id"], keep="last")
            .reset_index(drop=True)
        )
    else:
        played_df = pd.DataFrame(columns=CORE_COLUMNS)

    if unplayed_records:
        unplayed_df = (
            pd.DataFrame(unplayed_records)[UPCOMING_FIXTURE_COLUMNS]
            .sort_values(["Date", "HomeTeam"])
            .drop_duplicates(subset=["match_id"], keep="last")
            .reset_index(drop=True)
        )
    else:
        unplayed_df = pd.DataFrame(columns=UPCOMING_FIXTURE_COLUMNS)

    return played_df, unplayed_df


def _parse_optional_float(val_str: str) -> float:
    cleaned = val_str.strip()
    if not cleaned:
        return float("nan")
    try:
        return float(cleaned)
    except ValueError:
        return float("nan")


def parse_live_fixtures_csv(
    csv_path: str | Path,
    team_mapping: dict[str, str],
    played_match_ids: set[str] | None = None,
    require_div_e0: bool = True,
    season_code: str = LIVE_SEASON_CODE,
) -> pd.DataFrame:
    """
    Parse a raw `fixtures.csv` (or `manual_fixtures.csv`) file using `read_raw_csv_lines`
    and `parse_date` from `src/data/ingest.py`.
    - Filters to `Div == 'E0'` when `Div` column is present (or requires `Div == 'E0'` when
      `require_div_e0=True`).
    - Excludes any fixture whose `match_id` is already in `played_match_ids` or whose row
      already contains a completed outcome (`FTR` in `{'H', 'D', 'A'}`).
    - Returns a DataFrame with `UPCOMING_FIXTURE_COLUMNS` and ZERO outcome columns.
    """
    file_p = Path(csv_path)
    season_label = season_code_to_label(season_code)
    header, raw_rows, _ = read_raw_csv_lines(file_p)
    col_to_idx = {col: i for i, col in enumerate(header)}

    for req_col in ("Date", "HomeTeam", "AwayTeam"):
        if req_col not in col_to_idx:
            raise KeyError(f"Required column '{req_col}' missing from {file_p.name}")

    has_div = "Div" in col_to_idx
    if require_div_e0 and not has_div:
        raise KeyError(f"Expected 'Div' column in {file_p.name} to verify Div = E0 rows.")

    candidate_rows: list[tuple[int, list[str]]] = []
    raw_team_list: list[str] = []
    for line_idx, row in enumerate(raw_rows, start=2):
        if has_div:
            div_val = row[col_to_idx["Div"]].strip()
            if div_val != "E0":
                continue
        raw_d = row[col_to_idx["Date"]].strip()
        raw_h = row[col_to_idx["HomeTeam"]].strip()
        raw_a = row[col_to_idx["AwayTeam"]].strip()
        if not raw_d or not raw_h or not raw_a:
            continue
        candidate_rows.append((line_idx, row))
        raw_team_list.extend([raw_h, raw_a])

    validate_and_map_teams(raw_team_list, team_mapping, source_name=file_p.name)

    played_ids = played_match_ids or set()
    records: list[dict[str, Any]] = []

    for line_idx, row in candidate_rows:
        # If the row already has a full-time result recorded in the CSV, it is not upcoming
        if "FTR" in col_to_idx and row[col_to_idx["FTR"]].strip() in ("H", "D", "A"):
            continue

        parsed_dt = pd.Timestamp(parse_date(row[col_to_idx["Date"]], file_p.name, line_idx))
        home_team = team_mapping[row[col_to_idx["HomeTeam"]].strip()]
        away_team = team_mapping[row[col_to_idx["AwayTeam"]].strip()]
        mid = build_match_id(season_code, parsed_dt, home_team, away_team)

        if mid in played_ids:
            continue

        time_str = row[col_to_idx["Time"]].strip() if "Time" in col_to_idx else ""
        b365h = _parse_optional_float(row[col_to_idx["B365H"]]) if "B365H" in col_to_idx else np.nan
        b365d = _parse_optional_float(row[col_to_idx["B365D"]]) if "B365D" in col_to_idx else np.nan
        b365a = _parse_optional_float(row[col_to_idx["B365A"]]) if "B365A" in col_to_idx else np.nan

        records.append({
            "match_id": mid,
            "season": season_label,
            "Date": parsed_dt,
            "Time": time_str,
            "HomeTeam": home_team,
            "AwayTeam": away_team,
            "B365H": b365h,
            "B365D": b365d,
            "B365A": b365a,
        })

    if records:
        fixtures_df = (
            pd.DataFrame(records)[UPCOMING_FIXTURE_COLUMNS]
            .sort_values(["Date", "HomeTeam"])
            .drop_duplicates(subset=["match_id"], keep="last")
            .reset_index(drop=True)
        )
    else:
        fixtures_df = pd.DataFrame(columns=UPCOMING_FIXTURE_COLUMNS)

    # Hard check: no outcome columns in upcoming fixtures table
    forbidden_present = set(fixtures_df.columns).intersection(OUTCOME_FORBIDDEN_COLUMNS)
    if forbidden_present:
        raise AssertionError(f"Outcome columns must not appear in upcoming fixtures: {forbidden_present}")

    return fixtures_df


def fetch_live_data(
    results_url: str = RESULTS_2627_URL,
    fixtures_url: str | None = None,
    raw_dir: str | Path = LIVE_RAW_DIR,
    manual_fixtures_path: str | Path = MANUAL_FIXTURES_CSV,
    results_out_path: str | Path = RESULTS_2026_27_PARQUET,
    fixtures_out_path: str | Path = FIXTURES_UPCOMING_PARQUET,
    metadata_out_path: str | Path = FETCH_METADATA_YAML,
    base_team_config: str | Path = TEAM_NAMES_YAML,
    live_team_config: str | Path = LIVE_TEAM_NAMES_YAML,
    local_results_csv: str | Path | None = None,
    local_fixtures_csv: str | Path | None = None,
) -> dict[str, Any]:
    """
    Download (or read from local overrides/manual fallback) the 2026/27 played results
    and upcoming fixtures, archive raw downloads with UTC timestamps under `data/live/raw/`,
    normalize team names, and write `data/live/results_2026_27.parquet` and
    `data/live/fixtures_upcoming.parquet`.
    """
    utc_now = datetime.now(timezone.utc)
    team_mapping = load_combined_team_mapping(base_team_config, live_team_config)
    headers = {"User-Agent": "Mozilla/5.0"}

    # 1. Fetch or read current-season 2026/27 results CSV
    if local_results_csv is not None:
        raw_results_bytes = Path(local_results_csv).read_bytes()
        used_results_source = str(local_results_csv)
    else:
        resp_res = requests.get(results_url, headers=headers, timeout=20)
        resp_res.raise_for_status()
        raw_results_bytes = resp_res.content
        used_results_source = results_url

    saved_results_raw_path = save_raw_bytes_immutable(
        raw_results_bytes, prefix="E0_2627", raw_dir=raw_dir, utc_now=utc_now
    )
    played_df, unplayed_from_e0 = parse_live_results_csv(saved_results_raw_path, team_mapping)
    played_ids = set(played_df["match_id"].astype(str))

    # 2. Fetch or read upcoming fixtures CSV (with automatic discovery + manual_fixtures.csv fallback)
    used_fixtures_source = ""
    saved_fixtures_raw_path: Path | None = None
    fixtures_df = pd.DataFrame(columns=UPCOMING_FIXTURE_COLUMNS)
    auto_fetch_error: str | None = None

    if local_fixtures_csv is not None:
        raw_fix_bytes = Path(local_fixtures_csv).read_bytes()
        used_fixtures_source = str(local_fixtures_csv)
        saved_fixtures_raw_path = save_raw_bytes_immutable(
            raw_fix_bytes, prefix="fixtures", raw_dir=raw_dir, utc_now=utc_now
        )
        fixtures_df = parse_live_fixtures_csv(
            saved_fixtures_raw_path,
            team_mapping,
            played_match_ids=played_ids,
            require_div_e0=False,
        )
    else:
        try:
            resolved_fix_url = fixtures_url or discover_fixtures_url()
            resp_fix = requests.get(resolved_fix_url, headers=headers, timeout=20)
            resp_fix.raise_for_status()
            used_fixtures_source = resolved_fix_url
            saved_fixtures_raw_path = save_raw_bytes_immutable(
                resp_fix.content, prefix="fixtures", raw_dir=raw_dir, utc_now=utc_now
            )
            fixtures_df = parse_live_fixtures_csv(
                saved_fixtures_raw_path,
                team_mapping,
                played_match_ids=played_ids,
                require_div_e0=True,
            )
        except Exception as exc:
            auto_fetch_error = f"{type(exc).__name__}: {exc}"

    # Combine any unplayed rows from E0.csv that are not already in fixtures_df
    if len(unplayed_from_e0) > 0:
        existing_ids = set(fixtures_df["match_id"].astype(str))
        extra_unplayed = unplayed_from_e0[~unplayed_from_e0["match_id"].isin(existing_ids)]
        if len(extra_unplayed) > 0:
            fixtures_df = (
                pd.concat([fixtures_df, extra_unplayed], ignore_index=True)[UPCOMING_FIXTURE_COLUMNS]
                .sort_values(["Date", "HomeTeam"])
                .reset_index(drop=True)
            )

    # Check manual_fixtures.csv if automatic fixtures had an error or if manual_fixtures.csv exists
    manual_p = Path(manual_fixtures_path)
    if manual_p.exists():
        raw_manual_bytes = manual_p.read_bytes()
        saved_manual_raw = save_raw_bytes_immutable(
            raw_manual_bytes, prefix="manual_fixtures", raw_dir=raw_dir, utc_now=utc_now
        )
        manual_df = parse_live_fixtures_csv(
            saved_manual_raw,
            team_mapping,
            played_match_ids=played_ids,
            require_div_e0=False,
        )
        if len(manual_df) > 0:
            existing_ids = set(fixtures_df["match_id"].astype(str))
            new_manual = manual_df[~manual_df["match_id"].isin(existing_ids)]
            fixtures_df = (
                pd.concat([fixtures_df, new_manual], ignore_index=True)[UPCOMING_FIXTURE_COLUMNS]
                .sort_values(["Date", "HomeTeam"])
                .reset_index(drop=True)
            )
            used_fixtures_source = (
                f"{used_fixtures_source} + {manual_p}" if used_fixtures_source else str(manual_p)
            )

    # Write output parquet tables
    res_out = Path(results_out_path)
    fix_out = Path(fixtures_out_path)
    res_out.parent.mkdir(parents=True, exist_ok=True)
    fix_out.parent.mkdir(parents=True, exist_ok=True)

    played_df.to_parquet(res_out, index=False)
    fixtures_df.to_parquet(fix_out, index=False)

    res_sha256 = compute_file_sha256(res_out)
    fix_sha256 = compute_file_sha256(fix_out)

    meta_payload = {
        "fetched_at_utc": utc_now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "season": LIVE_SEASON_LABEL,
        "results_source": used_results_source,
        "fixtures_source": used_fixtures_source,
        "auto_fetch_error": auto_fetch_error,
        "saved_results_raw_csv": str(saved_results_raw_path),
        "saved_fixtures_raw_csv": str(saved_fixtures_raw_path) if saved_fixtures_raw_path else None,
        "results_parquet_path": str(res_out),
        "results_parquet_sha256": res_sha256,
        "n_played_matches": int(len(played_df)),
        "fixtures_parquet_path": str(fix_out),
        "fixtures_parquet_sha256": fix_sha256,
        "n_upcoming_fixtures": int(len(fixtures_df)),
    }
    meta_out = Path(metadata_out_path)
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_out, "w", encoding="utf-8") as f:
        yaml.dump(meta_payload, f, default_flow_style=False, sort_keys=False)

    print(f"[LIVE FETCH] Results URL/source:  {used_results_source}")
    print(f"[LIVE FETCH] Fixtures URL/source: {used_fixtures_source}")
    print(f"[LIVE FETCH] Raw results archived:  {saved_results_raw_path}")
    if saved_fixtures_raw_path is not None:
        print(f"[LIVE FETCH] Raw fixtures archived: {saved_fixtures_raw_path}")
    print(
        f"[LIVE FETCH] Wrote {res_out} ({len(played_df)} played matches, sha256={res_sha256[:12]}...)"
    )
    print(
        f"[LIVE FETCH] Wrote {fix_out} ({len(fixtures_df)} upcoming unplayed fixtures, sha256={fix_sha256[:12]}...)"
    )
    if len(fixtures_df) == 0:
        print(
            "[LIVE FETCH] Notice: 0 upcoming unplayed E0 fixtures found. Note that football-data.co.uk "
            "publishes weekend fixtures on Fridays; when fixtures.csv rows are already in 2627/E0.csv, "
            "you may provide upcoming fixtures in data/live/manual_fixtures.csv with columns: "
            "Date (DD/MM/YYYY), Time (HH:MM, optional), HomeTeam, AwayTeam, B365H, B365D, B365A (odds optional)."
        )

    return meta_payload


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Fetch 2026/27 EPL played results and upcoming fixtures from football-data.co.uk."
    )
    parser.add_argument(
        "--results-url",
        type=str,
        default=RESULTS_2627_URL,
        help="URL for 2026/27 EPL results CSV.",
    )
    parser.add_argument(
        "--fixtures-url",
        type=str,
        default=None,
        help="Optional explicit URL for upcoming fixtures CSV (otherwise discovered from matches.php).",
    )
    parser.add_argument(
        "--manual-fixtures",
        type=str,
        default=str(MANUAL_FIXTURES_CSV),
        help="Path to optional manual_fixtures.csv fallback.",
    )
    args = parser.parse_args(argv)
    return fetch_live_data(
        results_url=args.results_url,
        fixtures_url=args.fixtures_url,
        manual_fixtures_path=args.manual_fixtures,
    )


if __name__ == "__main__":
    main()
