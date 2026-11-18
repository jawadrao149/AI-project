"""
Feature engineering pipeline for EPL match outcome prediction.

Strict temporal safety rules:
- For a match on date D, a feature uses ONLY matches with Date strictly earlier than D.
- Never uses row order.
- Never uses current match information (shots, goals, result).
- Leaves NaN where history is insufficient (no imputation here; imputation fitted on train only).
- Stale history reset: if a team's previous match was > 200 days before the current match,
  all form features (rolling, EWM, venue-restricted) discard pre-gap matches and use only post-gap matches.
"""
from __future__ import annotations

import bisect
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml

METRICS: list[str] = [
    "pts",
    "gf",
    "ga",
    "shots",
    "shots_against",
    "sot",
    "sot_against",
]

EWM_METRICS: list[str] = [
    "pts",
    "gf",
    "ga",
]


def get_feature_column_names() -> list[str]:
    """
    Return the ordered list of all engineered feature column names (excluding metadata/label).
    Total: 100 features.
    """
    cols: list[str] = []

    # 1. Rolling 5 (all venues)
    for m in METRICS:
        cols.extend([f"home_roll_{m}_5", f"away_roll_{m}_5", f"diff_roll_{m}_5"])

    # 2. Rolling 10 (all venues)
    for m in METRICS:
        cols.extend([f"home_roll_{m}_10", f"away_roll_{m}_10", f"diff_roll_{m}_10"])

    # 3. Venue rolling 5 (home matches for home, away matches for away)
    for m in METRICS:
        cols.extend([f"home_venue_roll_{m}_5", f"away_venue_roll_{m}_5", f"diff_venue_roll_{m}_5"])

    # 4. Exponentially weighted averages (half-life 5 and 10)
    for m in EWM_METRICS:
        cols.extend([f"home_ewm_{m}_5", f"away_ewm_{m}_5", f"diff_ewm_{m}_5"])
    for m in EWM_METRICS:
        cols.extend([f"home_ewm_{m}_10", f"away_ewm_{m}_10", f"diff_ewm_{m}_10"])

    # 5. Rest days (capped at 14 and flag > 14)
    cols.extend(["home_rest_days", "away_rest_days", "diff_rest_days"])
    cols.extend(["home_rest_days_gt_14", "away_rest_days_gt_14", "diff_rest_days_gt_14"])

    # 6. Cold-start counters: n_prior_matches and matches_since_reset
    cols.extend(["home_n_prior_matches", "away_n_prior_matches", "diff_n_prior_matches"])
    cols.extend(["home_matches_since_reset", "away_matches_since_reset", "diff_matches_since_reset"])

    # 7. is_promoted
    cols.extend(["home_is_promoted", "away_is_promoted", "diff_is_promoted"])

    # 8. Matchweek
    cols.extend(["home_matchweek", "away_matchweek", "diff_matchweek", "matchweek"])

    return cols


def _compute_team_history_arrays(
    matches_df: pd.DataFrame,
) -> tuple[
    dict[str, list[pd.Timestamp]],
    dict[str, dict[str, list[pd.Timestamp]]],
    dict[str, np.ndarray],
    dict[str, dict[str, np.ndarray]],
    dict[str, list[str]],
]:
    """
    Extract per-team chronological match histories and metric arrays.
    """
    team_history_records = defaultdict(list)
    team_venue_records = defaultdict(lambda: {"H": [], "A": []})
    team_dates = defaultdict(list)
    team_venue_dates = defaultdict(lambda: {"H": [], "A": []})
    team_seasons = defaultdict(list)

    # Sort strictly by Date, then match_id for deterministic tie-breaking
    sorted_df = matches_df.sort_values(["Date", "match_id"]).reset_index(drop=True)

    for _, row in sorted_df.iterrows():
        d: pd.Timestamp = row["Date"]
        s: str = row["season"]
        ht: str = row["HomeTeam"]
        at: str = row["AwayTeam"]
        fthg: float = float(row["FTHG"])
        ftag: float = float(row["FTAG"])
        hs: float = float(row["HS"])
        as_: float = float(row["AS"])
        hst: float = float(row["HST"])
        ast: float = float(row["AST"])
        ftr: str = str(row["FTR"])

        h_pts = 3.0 if ftr == "H" else (1.0 if ftr == "D" else 0.0)
        a_pts = 3.0 if ftr == "A" else (1.0 if ftr == "D" else 0.0)

        # Home team record: [pts, gf, ga, shots, shots_against, sot, sot_against]
        h_vals = [h_pts, fthg, ftag, hs, as_, hst, ast]
        team_history_records[ht].append(h_vals)
        team_dates[ht].append(d)
        team_seasons[ht].append(s)
        team_venue_records[ht]["H"].append(h_vals)
        team_venue_dates[ht]["H"].append(d)

        # Away team record
        a_vals = [a_pts, ftag, fthg, as_, hs, ast, hst]
        team_history_records[at].append(a_vals)
        team_dates[at].append(d)
        team_seasons[at].append(s)
        team_venue_records[at]["A"].append(a_vals)
        team_venue_dates[at]["A"].append(d)

    team_arrays: dict[str, np.ndarray] = {
        t: np.array(recs, dtype=np.float64) for t, recs in team_history_records.items()
    }
    team_venue_arrays: dict[str, dict[str, np.ndarray]] = {
        t: {
            "H": np.array(recs["H"], dtype=np.float64) if recs["H"] else np.empty((0, 7), dtype=np.float64),
            "A": np.array(recs["A"], dtype=np.float64) if recs["A"] else np.empty((0, 7), dtype=np.float64),
        }
        for t, recs in team_venue_records.items()
    }

    return team_dates, team_venue_dates, team_arrays, team_venue_arrays, team_seasons


def compute_match_features(
    match_row: pd.Series | dict[str, Any],
    prior_matches: pd.DataFrame,
    known_seasons: Sequence[str] | None = None,
) -> dict[str, Any]:
    """
    Compute features for a single match given a DataFrame of prior matches.
    Strictly filters prior matches to Date < match_row['Date'].
    Enforces the 200-day reset rule: if previous match was >200 days ago,
    discards pre-gap matches for form features.
    """
    m_date = pd.to_datetime(match_row["Date"])
    m_season = str(match_row["season"])
    ht = str(match_row["HomeTeam"])
    at = str(match_row["AwayTeam"])
    match_id = match_row.get("match_id", "")
    ftr = match_row.get("FTR", "")

    # Hard anti-leakage guarantee: filter strictly Date < m_date
    p_df = prior_matches[prior_matches["Date"] < m_date]

    if known_seasons is None:
        seasons_set = set(p_df["season"].unique()).union({m_season})
        known_seasons = sorted(list(seasons_set))
    else:
        known_seasons = sorted(list(known_seasons))

    # Seasons teams map for is_promoted
    season_idx = known_seasons.index(m_season) if m_season in known_seasons else 0
    if season_idx > 0:
        prev_season = known_seasons[season_idx - 1]
        prev_s_df = p_df[p_df["season"] == prev_season]
        prev_season_teams = set(prev_s_df["HomeTeam"]).union(set(prev_s_df["AwayTeam"]))
    else:
        prev_season_teams = None

    # Optimize: filter p_df for only matches involving ht or at
    rel_mask = (
        (p_df["HomeTeam"] == ht)
        | (p_df["AwayTeam"] == ht)
        | (p_df["HomeTeam"] == at)
        | (p_df["AwayTeam"] == at)
    )
    rel_p_df = p_df[rel_mask]

    (
        team_dates,
        team_venue_dates,
        team_arrays,
        team_venue_arrays,
        team_seasons,
    ) = _compute_team_history_arrays(rel_p_df)

    def _get_single_team(team: str, venue: str) -> dict[str, Any]:
        dates = team_dates.get(team, [])
        arr = team_arrays.get(team, np.empty((0, 7), dtype=np.float64))
        seasons = team_seasons.get(team, [])
        n_prior = len(dates)

        # rest days and reset tracking
        if n_prior == 0:
            rest_days = np.nan
            rest_gt_14 = np.nan
            matches_since_reset = 0.0
            active_start = 0
            reset_date = m_date
        else:
            prev_d = dates[-1]
            gap = (m_date - prev_d).days
            rest_days = min(float(gap), 14.0)
            rest_gt_14 = 1.0 if gap > 14 else 0.0

            if gap > 200:
                # Discard all pre-gap history
                active_start = n_prior
                matches_since_reset = 0.0
                reset_date = m_date
            else:
                active_start = 0
                for i in range(n_prior - 1, 0, -1):
                    if (dates[i] - dates[i - 1]).days > 200:
                        active_start = i
                        break
                matches_since_reset = float(n_prior - active_start)
                reset_date = dates[active_start]

        # is_promoted
        if prev_season_teams is None:
            is_prom = np.nan
        else:
            is_prom = 0.0 if team in prev_season_teams else 1.0

        # matchweek
        mw = float(sum(1 for s in seasons if s == m_season) + 1)

        # Active array for form features
        active_arr = arr[active_start:n_prior]
        n_active = len(active_arr)

        # rolling 5 & 10
        roll_5 = np.mean(active_arr[-5:], axis=0) if n_active >= 5 else np.full(7, np.nan)
        roll_10 = np.mean(active_arr[-10:], axis=0) if n_active >= 10 else np.full(7, np.nan)

        # venue rolling 5 (restricted to post-gap matches)
        if active_start == n_prior:
            venue_roll_5 = np.full(7, np.nan)
        else:
            v_dates = team_venue_dates.get(team, {}).get(venue, [])
            v_arr = team_venue_arrays.get(team, {}).get(venue, np.empty((0, 7), dtype=np.float64))
            v_end = len(v_dates)
            v_start = bisect.bisect_left(v_dates, reset_date)
            active_v_arr = v_arr[v_start:v_end]
            venue_roll_5 = np.mean(active_v_arr[-5:], axis=0) if len(active_v_arr) >= 5 else np.full(7, np.nan)

        # ewm
        if n_active >= 5:
            lags = np.arange(n_active - 1, -1, -1)
            w5 = 0.5 ** (lags / 5.0)
            ewm_5 = np.sum(active_arr[:, :3] * w5[:, None], axis=0) / np.sum(w5)
        else:
            ewm_5 = np.full(3, np.nan)

        if n_active >= 10:
            lags = np.arange(n_active - 1, -1, -1)
            w10 = 0.5 ** (lags / 10.0)
            ewm_10 = np.sum(active_arr[:, :3] * w10[:, None], axis=0) / np.sum(w10)
        else:
            ewm_10 = np.full(3, np.nan)

        return {
            "n_prior": float(n_prior),
            "matches_since_reset": matches_since_reset,
            "rest_days": rest_days,
            "rest_gt_14": rest_gt_14,
            "is_promoted": is_prom,
            "matchweek": mw,
            "roll_5": roll_5,
            "roll_10": roll_10,
            "venue_roll_5": venue_roll_5,
            "ewm_5": ewm_5,
            "ewm_10": ewm_10,
        }

    h = _get_single_team(ht, "H")
    a = _get_single_team(at, "A")

    feat: dict[str, Any] = {
        "match_id": match_id,
        "season": m_season,
        "Date": m_date,
        "HomeTeam": ht,
        "AwayTeam": at,
        "FTR": ftr,
        # Rest days
        "home_rest_days": h["rest_days"],
        "away_rest_days": a["rest_days"],
        "diff_rest_days": h["rest_days"] - a["rest_days"],
        "home_rest_days_gt_14": h["rest_gt_14"],
        "away_rest_days_gt_14": a["rest_gt_14"],
        "diff_rest_days_gt_14": h["rest_gt_14"] - a["rest_gt_14"],
        # n_prior_matches and matches_since_reset
        "home_n_prior_matches": h["n_prior"],
        "away_n_prior_matches": a["n_prior"],
        "diff_n_prior_matches": h["n_prior"] - a["n_prior"],
        "home_matches_since_reset": h["matches_since_reset"],
        "away_matches_since_reset": a["matches_since_reset"],
        "diff_matches_since_reset": h["matches_since_reset"] - a["matches_since_reset"],
        # is_promoted
        "home_is_promoted": h["is_promoted"],
        "away_is_promoted": a["is_promoted"],
        "diff_is_promoted": h["is_promoted"] - a["is_promoted"],
        # matchweek
        "home_matchweek": h["matchweek"],
        "away_matchweek": a["matchweek"],
        "diff_matchweek": h["matchweek"] - a["matchweek"],
        "matchweek": max(h["matchweek"], a["matchweek"]),
    }

    # Rolling metrics
    for i, m in enumerate(METRICS):
        feat[f"home_roll_{m}_5"] = h["roll_5"][i]
        feat[f"away_roll_{m}_5"] = a["roll_5"][i]
        feat[f"diff_roll_{m}_5"] = h["roll_5"][i] - a["roll_5"][i]

        feat[f"home_roll_{m}_10"] = h["roll_10"][i]
        feat[f"away_roll_{m}_10"] = a["roll_10"][i]
        feat[f"diff_roll_{m}_10"] = h["roll_10"][i] - a["roll_10"][i]

        feat[f"home_venue_roll_{m}_5"] = h["venue_roll_5"][i]
        feat[f"away_venue_roll_{m}_5"] = a["venue_roll_5"][i]
        feat[f"diff_venue_roll_{m}_5"] = h["venue_roll_5"][i] - a["venue_roll_5"][i]

    # EWM metrics
    for i, m in enumerate(EWM_METRICS):
        feat[f"home_ewm_{m}_5"] = h["ewm_5"][i]
        feat[f"away_ewm_{m}_5"] = a["ewm_5"][i]
        feat[f"diff_ewm_{m}_5"] = h["ewm_5"][i] - a["ewm_5"][i]

        feat[f"home_ewm_{m}_10"] = h["ewm_10"][i]
        feat[f"away_ewm_{m}_10"] = a["ewm_10"][i]
        feat[f"diff_ewm_{m}_10"] = h["ewm_10"][i] - a["ewm_10"][i]

    return feat


def build_features(matches_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the full feature matrix for matches_df.
    
    Hard rule: For every match on date D, computes features using ONLY matches
    with Date strictly earlier than D (never row order, never current match).
    Enforces 200-day gap reset for all form metrics.
    """
    # Sort chronologically by Date, then match_id for stable ordering
    df_sorted = matches_df.sort_values(["Date", "match_id"]).reset_index(drop=True)

    seasons_order = sorted(df_sorted["season"].unique())
    season_idx_map = {s: i for i, s in enumerate(seasons_order)}
    season_teams = {
        s: set(df_sorted[df_sorted["season"] == s]["HomeTeam"]).union(
            set(df_sorted[df_sorted["season"] == s]["AwayTeam"])
        )
        for s in seasons_order
    }

    (
        team_dates,
        team_venue_dates,
        team_arrays,
        team_venue_arrays,
        team_seasons,
    ) = _compute_team_history_arrays(df_sorted)

    rows: list[dict[str, Any]] = []

    for _, row in df_sorted.iterrows():
        d: pd.Timestamp = row["Date"]
        s: str = row["season"]
        ht: str = row["HomeTeam"]
        at: str = row["AwayTeam"]
        match_id: str = row["match_id"]
        ftr: str = row["FTR"]

        def _get_team_features(team: str, venue: str) -> dict[str, Any]:
            dates = team_dates.get(team, [])
            idx = bisect.bisect_left(dates, d)
            n_prior = idx

            # rest days and reset tracking
            if idx == 0:
                rest_days = np.nan
                rest_gt_14 = np.nan
                matches_since_reset = 0.0
                active_start = 0
                reset_date = d
            else:
                prev_d = dates[idx - 1]
                gap = (d - prev_d).days
                rest_days = min(float(gap), 14.0)
                rest_gt_14 = 1.0 if gap > 14 else 0.0

                if gap > 200:
                    active_start = idx
                    matches_since_reset = 0.0
                    reset_date = d
                else:
                    active_start = 0
                    for i in range(idx - 1, 0, -1):
                        if (dates[i] - dates[i - 1]).days > 200:
                            active_start = i
                            break
                    matches_since_reset = float(idx - active_start)
                    reset_date = dates[active_start]

            # is_promoted
            s_idx = season_idx_map.get(s, 0)
            if s_idx == 0:
                is_prom = np.nan
            else:
                prev_s = seasons_order[s_idx - 1]
                is_prom = 0.0 if team in season_teams.get(prev_s, set()) else 1.0

            # matchweek
            seasons_list = team_seasons.get(team, [])
            mw = float(sum(1 for s_item in seasons_list[:idx] if s_item == s) + 1)

            # active array for form features
            arr = team_arrays.get(team, np.empty((0, 7), dtype=np.float64))
            active_arr = arr[active_start:idx]
            n_active = len(active_arr)

            # rolling 5 & 10
            roll_5 = np.mean(active_arr[-5:], axis=0) if n_active >= 5 else np.full(7, np.nan)
            roll_10 = np.mean(active_arr[-10:], axis=0) if n_active >= 10 else np.full(7, np.nan)

            # venue rolling 5
            if active_start == idx:
                venue_roll_5 = np.full(7, np.nan)
            else:
                v_dates = team_venue_dates.get(team, {}).get(venue, [])
                v_end = bisect.bisect_left(v_dates, d)
                v_start = bisect.bisect_left(v_dates, reset_date)
                active_v_arr = team_venue_arrays.get(team, {}).get(venue, np.empty((0, 7), dtype=np.float64))[v_start:v_end]
                venue_roll_5 = np.mean(active_v_arr[-5:], axis=0) if len(active_v_arr) >= 5 else np.full(7, np.nan)

            # ewm
            if n_active >= 5:
                lags = np.arange(n_active - 1, -1, -1)
                w5 = 0.5 ** (lags / 5.0)
                ewm_5 = np.sum(active_arr[:, :3] * w5[:, None], axis=0) / np.sum(w5)
            else:
                ewm_5 = np.full(3, np.nan)

            if n_active >= 10:
                lags = np.arange(n_active - 1, -1, -1)
                w10 = 0.5 ** (lags / 10.0)
                ewm_10 = np.sum(active_arr[:, :3] * w10[:, None], axis=0) / np.sum(w10)
            else:
                ewm_10 = np.full(3, np.nan)

            return {
                "n_prior": float(n_prior),
                "matches_since_reset": matches_since_reset,
                "rest_days": rest_days,
                "rest_gt_14": rest_gt_14,
                "is_promoted": is_prom,
                "matchweek": mw,
                "roll_5": roll_5,
                "roll_10": roll_10,
                "venue_roll_5": venue_roll_5,
                "ewm_5": ewm_5,
                "ewm_10": ewm_10,
            }

        h = _get_team_features(ht, "H")
        a = _get_team_features(at, "A")

        rec: dict[str, Any] = {
            "match_id": match_id,
            "season": s,
            "Date": d,
            "HomeTeam": ht,
            "AwayTeam": at,
            "FTR": ftr,
            # Rest days
            "home_rest_days": h["rest_days"],
            "away_rest_days": a["rest_days"],
            "diff_rest_days": h["rest_days"] - a["rest_days"],
            "home_rest_days_gt_14": h["rest_gt_14"],
            "away_rest_days_gt_14": a["rest_gt_14"],
            "diff_rest_days_gt_14": h["rest_gt_14"] - a["rest_gt_14"],
            # n_prior_matches and matches_since_reset
            "home_n_prior_matches": h["n_prior"],
            "away_n_prior_matches": a["n_prior"],
            "diff_n_prior_matches": h["n_prior"] - a["n_prior"],
            "home_matches_since_reset": h["matches_since_reset"],
            "away_matches_since_reset": a["matches_since_reset"],
            "diff_matches_since_reset": h["matches_since_reset"] - a["matches_since_reset"],
            # is_promoted
            "home_is_promoted": h["is_promoted"],
            "away_is_promoted": a["is_promoted"],
            "diff_is_promoted": h["is_promoted"] - a["is_promoted"],
            # matchweek
            "home_matchweek": h["matchweek"],
            "away_matchweek": a["matchweek"],
            "diff_matchweek": h["matchweek"] - a["matchweek"],
            "matchweek": max(h["matchweek"], a["matchweek"]),
        }

        # Rolling metrics
        for i, m in enumerate(METRICS):
            rec[f"home_roll_{m}_5"] = h["roll_5"][i]
            rec[f"away_roll_{m}_5"] = a["roll_5"][i]
            rec[f"diff_roll_{m}_5"] = h["roll_5"][i] - a["roll_5"][i]

            rec[f"home_roll_{m}_10"] = h["roll_10"][i]
            rec[f"away_roll_{m}_10"] = a["roll_10"][i]
            rec[f"diff_roll_{m}_10"] = h["roll_10"][i] - a["roll_10"][i]

            rec[f"home_venue_roll_{m}_5"] = h["venue_roll_5"][i]
            rec[f"away_venue_roll_{m}_5"] = a["venue_roll_5"][i]
            rec[f"diff_venue_roll_{m}_5"] = h["venue_roll_5"][i] - a["venue_roll_5"][i]

        # EWM metrics
        for i, m in enumerate(EWM_METRICS):
            rec[f"home_ewm_{m}_5"] = h["ewm_5"][i]
            rec[f"away_ewm_{m}_5"] = a["ewm_5"][i]
            rec[f"diff_ewm_{m}_5"] = h["ewm_5"][i] - a["ewm_5"][i]

            rec[f"home_ewm_{m}_10"] = h["ewm_10"][i]
            rec[f"away_ewm_{m}_10"] = a["ewm_10"][i]
            rec[f"diff_ewm_{m}_10"] = h["ewm_10"][i] - a["ewm_10"][i]

        rows.append(rec)

    res_df = pd.DataFrame(rows)

    # Ensure metadata columns come first, followed by the feature columns
    meta_cols = ["match_id", "season", "Date", "HomeTeam", "AwayTeam", "FTR"]
    feature_cols = get_feature_column_names()
    ordered_cols = meta_cols + feature_cols
    return res_df[ordered_cols]


def save_features(
    features_df: pd.DataFrame,
    output_path: str | Path = "data/processed/features.parquet",
    config_path: str | Path = "configs/feature_columns.yaml",
) -> None:
    """
    Save the features DataFrame to Parquet and dump the column list to YAML.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_parquet(out_p, index=False)

    conf_p = Path(config_path)
    conf_p.parent.mkdir(parents=True, exist_ok=True)
    feature_names = get_feature_column_names()
    with open(conf_p, "w", encoding="utf-8") as f:
        yaml.dump(
            {
                "n_features": len(feature_names),
                "features": feature_names,
            },
            f,
            default_flow_style=False,
            sort_keys=False,
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build pre-match features for EPL dataset.")
    parser.add_argument(
        "--input",
        type=str,
        default="data/interim/matches_core.parquet",
        help="Input matches_core parquet path",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/processed/features.parquet",
        help="Output features parquet path",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/feature_columns.yaml",
        help="Output feature columns yaml path",
    )
    args = parser.parse_args()

    print(f"Loading matches from {args.input}...")
    core_df = pd.read_parquet(args.input)
    print(f"Building features for {len(core_df)} matches...")
    feat_df = build_features(core_df)
    print(f"Saving {feat_df.shape[1] - 6} features to {args.output}...")
    save_features(feat_df, args.output, args.config)
    print("Done!")
