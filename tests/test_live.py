"""
Unit, historical reproduction, perturbation, manifest-integrity, git-verification,
and scoring tests for Phase 8 Live Forward-Test Predictor (`tests/test_live.py`).

Covers:
1. Historical Reproduction Test (Key Test):
   For 12 historical dates `D` spread across 4 final-test seasons (`2018/19`, `2020/21`,
   `2023/24`, `2025/26`; 3 dates per season: early, mid, late), builds history strictly
   before `D` (models fitted once on seasons `< season(D)`, and earlier in-season matches
   with `Date < D` entering only through Elo ratings and features), removes outcomes from
   the fixtures played on `D`, runs the live predictor code path, and asserts that all
   five base learner probabilities and `simple_average` equal the stored rows of
   `data/predictions/final_base.parquet` and `data/predictions/final_ladder.parquet`
   within `1e-8` (without scoring or evaluating `FINAL_TEST_SEASONS`).
2. Wrapper Equivalence Test:
   Proves that `compute_fixture_features_table` (on fixtures without outcome columns)
   produces feature values identical to `data/processed/features.parquet` built by
   `src/features/build.py`.
3. Perturbation Invariance Test:
   Changing or removing any outcome column on batch fixtures does not change predictions;
   shuffling or flipping outcomes of played `2026/27` matches that occur ON or AFTER the
   batch date does not change predictions either.
4. Manifest Integrity, Unmapped Team Name, No-Overwrite, and Dirty Worktree Guards:
   - Locked manifest files have identical SHA-256 before and after a prediction run.
   - An unmapped team name raises `ValueError` listing the unmapped name.
   - Existing batch files are never overwritten (`FileExistsError`).
   - A dirty git worktree aborts prediction (`RuntimeError`).
5. Scorer Pre-Kickoff Git Commit Verification, Metrics Equivalence, and Wilson Interval:
   - A batch committed in a temporary git repository AFTER kickoff is classed as
     unverified and excluded from main tables, while a batch committed BEFORE kickoff
     is classed as verified and scored.
   - Scorer metrics on a synthetic example equal the existing `src/evaluation/metrics.py`
     functions' output (`ranked_probability_score`, `log_loss`, `brier_score`, `accuracy`).
   - `wilson_score_interval` matches the exact closed-form textbook Wilson 95% interval.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (
    accuracy,
    brier_score,
    log_loss,
    ranked_probability_score,
)
from src.experiments.run_final import (
    CORE_PATH,
    MANIFEST_YAML,
    verify_final_test_manifest,
)
from src.features.build import get_feature_column_names
from src.live.fetch import (
    LIVE_SEASON_LABEL,
    UPCOMING_FIXTURE_COLUMNS,
    fetch_live_data,
    load_combined_team_mapping,
    parse_live_fixtures_csv,
    validate_and_map_teams,
)
from src.live.predict import (
    compute_fixture_features_table,
    fit_frozen_season_learners,
    generate_batch_predictions,
    predict_batch_with_frozen_models,
)
from src.live.score import (
    score_forward_predictions,
    wilson_score_interval,
)
from src.models.ensemble import BASE_LEARNER_ORDER
from src.models.ml_utils import FEATURES_PATH


def test_historical_reproduction_across_12_dates_and_4_seasons() -> None:
    """
    For 12 historical dates D spread over 4 seasons in 2018/19 to 2025/26 (3 dates per
    season across 2018/19, 2020/21, 2023/24, 2025/26):
    - Fit the 5 base learners once on seasons strictly before the season of D.
    - Take all played matches in the season of D with Date < D as in-season history.
    - Take the fixtures played on Date == D with all outcome columns removed.
    - Run the live predictor code path (`predict_batch_with_frozen_models`) and assert
      that all 5 learner probability matrices and the `simple_average` headline probabilities
      equal the corresponding rows of `data/predictions/final_base.parquet` and
      `data/predictions/final_ladder.parquet` within `1e-8`.
    - Also verifies that `compute_fixture_features_table` reproduces the exact 100 feature
      columns in `data/processed/features.parquet` on those fixtures.
    """
    matches_core = pd.read_parquet(CORE_PATH)
    features_df = pd.read_parquet(FEATURES_PATH)
    final_base = pd.read_parquet("data/predictions/final_base.parquet")
    final_ladder = pd.read_parquet("data/predictions/final_ladder.parquet")

    test_seasons = ["2018/19", "2020/21", "2023/24", "2025/26"]
    feature_cols = get_feature_column_names()

    total_dates_checked = 0
    total_matches_checked = 0

    for s in test_seasons:
        s_matches = matches_core[matches_core["season"] == s].sort_values(["Date", "HomeTeam"]).reset_index(drop=True)
        unique_dates = sorted(pd.to_datetime(s_matches["Date"]).unique())
        # Pick 3 dates per season: opening date, mid-season date, late-season date (12 dates total)
        chosen_dates = [
            pd.Timestamp(unique_dates[0]),
            pd.Timestamp(unique_dates[len(unique_dates) // 2]),
            pd.Timestamp(unique_dates[-1]),
        ]
        first_s_date = pd.Timestamp(unique_dates[0])
        prior_seasons_df = matches_core[matches_core["season"] < s].copy()

        # Fit once for season s (identical to the train-once-per-season rule)
        fitted_models = fit_frozen_season_learners(
            prior_seasons_matches=prior_seasons_df,
            target_season=s,
            first_target_date=first_s_date,
            historical_features_df=features_df,
        )

        for d_target in chosen_dates:
            total_dates_checked += 1
            in_season_before_d = s_matches[pd.to_datetime(s_matches["Date"]) < d_target].copy()
            fixtures_on_d = s_matches[pd.to_datetime(s_matches["Date"]) == d_target][
                ["match_id", "season", "Date", "HomeTeam", "AwayTeam"]
            ].copy().reset_index(drop=True)
            assert not fixtures_on_d.empty

            pred_out = predict_batch_with_frozen_models(
                batch_fixtures=fixtures_on_d,
                prior_seasons_matches=prior_seasons_df,
                in_season_played_matches=in_season_before_d,
                target_season=s,
                fitted_models=fitted_models,
                historical_features_df=features_df,
                first_target_date=first_s_date,
                batch_cutoff_date=d_target,
            )

            # 1. Verify feature wrapper equivalence against stored features.parquet
            ref_feat = fixtures_on_d[["match_id"]].merge(features_df, on="match_id", how="left")
            calc_feat = pred_out["fixture_features_df"]
            np.testing.assert_allclose(
                calc_feat[feature_cols].to_numpy(dtype=np.float64),
                ref_feat[feature_cols].to_numpy(dtype=np.float64),
                atol=1e-12,
                rtol=0.0,
                equal_nan=True,
                err_msg=f"Feature wrapper mismatch on season {s} date {d_target}",
            )

            # 2. Verify all 5 base learners match final_base.parquet within 1e-8
            for m_name in BASE_LEARNER_ORDER:
                k_expected = "exp_h1" if m_name == "dixon_coles" else ("none" if m_name == "elo" else "full_uniform")
                ref_b = fixtures_on_d[["match_id"]].merge(
                    final_base[(final_base["model"] == m_name) & (final_base["kernel"] == k_expected)],
                    on="match_id",
                    how="left",
                )
                np.testing.assert_allclose(
                    pred_out["probs_by_learner"][m_name],
                    ref_b[["pH", "pD", "pA"]].to_numpy(dtype=np.float64),
                    atol=1e-8,
                    rtol=0.0,
                    err_msg=f"Base learner {m_name} mismatch on season {s} date {d_target}",
                )

            # 3. Verify simple_average headline matches final_ladder.parquet within 1e-8
            ref_l = fixtures_on_d[["match_id"]].merge(
                final_ladder[(final_ladder["model"] == "ensemble") & (final_ladder["kernel"] == "simple_average")],
                on="match_id",
                how="left",
            )
            np.testing.assert_allclose(
                pred_out["p_headline"],
                ref_l[["pH", "pD", "pA"]].to_numpy(dtype=np.float64),
                atol=1e-8,
                rtol=0.0,
                err_msg=f"Headline simple_average mismatch on season {s} date {d_target}",
            )
            total_matches_checked += len(fixtures_on_d)

    assert total_dates_checked == 12
    assert total_matches_checked >= 12


def test_perturbation_invariance_on_batch_outcomes_and_post_batch_played_matches() -> None:
    """
    Perturbation test:
    1. Adding or mutating outcome columns (`FTHG, FTAG, FTR, HS, AS, HST, AST`) on the
       batch fixtures does not change any learner or headline prediction.
    2. Shuffling or flipping the outcomes of played 2026/27 matches that occur ON or AFTER
       the batch date does not change any prediction either.
    """
    matches_core = pd.read_parquet(CORE_PATH)
    features_df = pd.read_parquet(FEATURES_PATH)

    first_2627_date = pd.Timestamp("2026-08-21")
    batch_date = pd.Timestamp("2026-09-12")

    fitted_models = fit_frozen_season_learners(
        prior_seasons_matches=matches_core,
        target_season=LIVE_SEASON_LABEL,
        first_target_date=first_2627_date,
        historical_features_df=features_df,
    )

    # Construct synthetic played 2026/27 matches before (Aug 21) and on/after batch_date (Sep 12, Sep 19)
    in_season_clean = pd.DataFrame([
        {
            "match_id": "EPL_2627_20260821_Arsenal_Chelsea",
            "season": LIVE_SEASON_LABEL,
            "Date": pd.Timestamp("2026-08-21"),
            "HomeTeam": "Arsenal",
            "AwayTeam": "Chelsea",
            "FTHG": 2,
            "FTAG": 1,
            "FTR": "H",
            "HS": 14.0,
            "AS": 9.0,
            "HST": 6.0,
            "AST": 3.0,
        },
        {
            "match_id": "EPL_2627_20260822_Liverpool_Everton",
            "season": LIVE_SEASON_LABEL,
            "Date": pd.Timestamp("2026-08-22"),
            "HomeTeam": "Liverpool",
            "AwayTeam": "Everton",
            "FTHG": 3,
            "FTAG": 0,
            "FTR": "H",
            "HS": 18.0,
            "AS": 5.0,
            "HST": 8.0,
            "AST": 1.0,
        },
        # Post-batch played match (on or after 2026-09-12) that must be ignored
        {
            "match_id": "EPL_2627_20260919_Arsenal_Liverpool",
            "season": LIVE_SEASON_LABEL,
            "Date": pd.Timestamp("2026-09-19"),
            "HomeTeam": "Arsenal",
            "AwayTeam": "Liverpool",
            "FTHG": 0,
            "FTAG": 4,
            "FTR": "A",
            "HS": 6.0,
            "AS": 20.0,
            "HST": 2.0,
            "AST": 10.0,
        },
    ])

    batch_clean = pd.DataFrame([
        {
            "match_id": "EPL_2627_20260912_Arsenal_Everton",
            "season": LIVE_SEASON_LABEL,
            "Date": batch_date,
            "HomeTeam": "Arsenal",
            "AwayTeam": "Everton",
        },
        {
            "match_id": "EPL_2627_20260913_Chelsea_Liverpool",
            "season": LIVE_SEASON_LABEL,
            "Date": pd.Timestamp("2026-09-13"),
            "HomeTeam": "Chelsea",
            "AwayTeam": "Liverpool",
        },
    ])

    # Perturbed version: add fake outcome columns to batch_fixtures AND flip post-batch outcomes
    batch_with_poison_outcomes = batch_clean.copy()
    batch_with_poison_outcomes["FTHG"] = [99, 0]
    batch_with_poison_outcomes["FTAG"] = [0, 99]
    batch_with_poison_outcomes["FTR"] = ["H", "A"]
    batch_with_poison_outcomes["HS"] = [50.0, 1.0]

    in_season_perturbed_after = in_season_clean.copy()
    post_mask = in_season_perturbed_after["Date"] >= batch_date
    in_season_perturbed_after.loc[post_mask, "FTHG"] = 10
    in_season_perturbed_after.loc[post_mask, "FTAG"] = 0
    in_season_perturbed_after.loc[post_mask, "FTR"] = "H"
    in_season_perturbed_after.loc[post_mask, "HS"] = 40.0

    res_a = predict_batch_with_frozen_models(
        batch_fixtures=batch_clean,
        prior_seasons_matches=matches_core,
        in_season_played_matches=in_season_clean,
        target_season=LIVE_SEASON_LABEL,
        fitted_models=fitted_models,
        historical_features_df=features_df,
        first_target_date=first_2627_date,
        batch_cutoff_date=batch_date,
    )
    res_b = predict_batch_with_frozen_models(
        batch_fixtures=batch_with_poison_outcomes,
        prior_seasons_matches=matches_core,
        in_season_played_matches=in_season_perturbed_after,
        target_season=LIVE_SEASON_LABEL,
        fitted_models=fitted_models,
        historical_features_df=features_df,
        first_target_date=first_2627_date,
        batch_cutoff_date=batch_date,
    )

    np.testing.assert_allclose(res_a["p_headline"], res_b["p_headline"], atol=1e-15, rtol=0.0)
    for m_name in BASE_LEARNER_ORDER:
        np.testing.assert_allclose(
            res_a["probs_by_learner"][m_name],
            res_b["probs_by_learner"][m_name],
            atol=1e-15,
            rtol=0.0,
        )


def test_manifest_integrity_unmapped_teams_no_overwrite_and_dirty_worktree_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verifies:
    1. An unmapped team name raises `ValueError` listing the unmapped name.
    2. A dirty git worktree aborts `generate_batch_predictions` before writing anything.
    3. Locked manifest files have identical SHA-256 before and after a prediction run.
    4. Existing batch files are never overwritten (`FileExistsError`).
    """
    team_mapping = load_combined_team_mapping()

    # 1. Unmapped team name raises ValueError listing the unmapped team
    with pytest.raises(ValueError, match="Galactic Rovers FC"):
        validate_and_map_teams(["Arsenal", "Galactic Rovers FC"], team_mapping)

    bad_csv = tmp_path / "bad_fixtures.csv"
    bad_csv.write_text(
        "Div,Date,Time,HomeTeam,AwayTeam,B365H,B365D,B365A\n"
        "E0,28/11/2026,15:00,Arsenal,Unknown Atlantis United,1.50,4.00,6.00\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown Atlantis United"):
        parse_live_fixtures_csv(bad_csv, team_mapping)

    # Prepare synthetic local results and upcoming fixtures for fetch + predict in tmp_path
    good_res_csv = tmp_path / "E0_2627_local.csv"
    good_res_csv.write_text(
        "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HS,AS,HST,AST,B365H,B365D,B365A\n"
        "E0,21/08/2026,20:00,Arsenal,Coventry,3,0,H,20,4,6,1,1.20,7.00,13.00\n",
        encoding="utf-8",
    )
    good_fix_csv = tmp_path / "fixtures_local.csv"
    good_fix_csv.write_text(
        "Div,Date,Time,HomeTeam,AwayTeam,B365H,B365D,B365A\n"
        "E0,28/11/2026,15:00,Arsenal,Chelsea,1.90,3.60,4.00\n"
        "E0,29/11/2026,16:30,Liverpool,Man City,2.40,3.40,2.90\n",
        encoding="utf-8",
    )

    raw_dir = tmp_path / "raw"
    res_pq = tmp_path / "results_2026_27.parquet"
    fix_pq = tmp_path / "fixtures_upcoming.parquet"
    meta_yaml = tmp_path / "fetch_metadata.yaml"
    preds_dir = tmp_path / "forward_predictions"
    reps_dir = tmp_path / "reports_forward"

    fetch_live_data(
        raw_dir=raw_dir,
        results_out_path=res_pq,
        fixtures_out_path=fix_pq,
        metadata_out_path=meta_yaml,
        local_results_csv=good_res_csv,
        local_fixtures_csv=good_fix_csv,
    )

    # 2. Dirty git worktree aborts prediction
    def _mock_dirty_git(args: list[str], cwd: object = ".") -> str:
        if args[:2] == ["status", "--porcelain"]:
            return " M configs/models.yaml"
        return "deadbeef"

    monkeypatch.setattr("src.live.predict._run_git_cmd", _mock_dirty_git)
    with pytest.raises(RuntimeError, match="working tree is dirty"):
        generate_batch_predictions(
            batch_date="2026-11-28",
            results_parquet_path=res_pq,
            fixtures_parquet_path=fix_pq,
            fetch_metadata_path=meta_yaml,
            predictions_out_dir=preds_dir,
            reports_out_dir=reps_dir,
            require_clean_git=True,
        )

    # 3. Clean git worktree succeeds, and locked manifest SHA-256 is identical before and after
    def _mock_clean_git(args: list[str], cwd: object = ".") -> str:
        if args[:2] == ["status", "--porcelain"]:
            return ""
        return "16971f8fafcaf6b10c70947d18d0b6bde0ff59c9"

    monkeypatch.setattr("src.live.predict._run_git_cmd", _mock_clean_git)
    sha_before = verify_final_test_manifest(manifest_path=MANIFEST_YAML)
    out = generate_batch_predictions(
        batch_date="2026-11-28",
        results_parquet_path=res_pq,
        fixtures_parquet_path=fix_pq,
        fetch_metadata_path=meta_yaml,
        predictions_out_dir=preds_dir,
        reports_out_dir=reps_dir,
        require_clean_git=True,
    )
    sha_after = verify_final_test_manifest(manifest_path=MANIFEST_YAML)
    assert sha_before == sha_after
    assert out["csv_path"].exists()
    assert out["report_path"].exists()
    assert len(out["batch_df"]) == 2

    # 4. Existing batch file is never overwritten
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        generate_batch_predictions(
            batch_date="2026-11-28",
            results_parquet_path=res_pq,
            fixtures_parquet_path=fix_pq,
            fetch_metadata_path=meta_yaml,
            predictions_out_dir=preds_dir,
            reports_out_dir=reps_dir,
            require_clean_git=True,
        )


def test_scorer_git_commit_verification_metrics_and_wilson_interval(tmp_path: Path) -> None:
    """
    Verifies:
    1. `wilson_score_interval` matches the exact closed-form Wilson 95% confidence interval.
    2. Using a temporary git repository:
       - A batch committed BEFORE its earliest kickoff is classed as `verified` and scored.
       - A batch committed AFTER its earliest kickoff is classed as `unverified`, listed
         separately, and excluded from main cumulative tables.
    3. Scorer metrics (`rps`, `log_loss`, `brier`, `accuracy`) on the verified batch equal
       the existing `src/evaluation/metrics.py` functions' output within `1e-12`.
    """
    # 1. Check Wilson 95% interval against known closed-form values:
    # For k = 50, n = 100, z = 1.959963984540054:
    # center = 0.5, half_width = (z * sqrt(0.25/100 + z^2/40000)) / (1 + z^2/100) = 0.0961637...
    w_low, w_high = wilson_score_interval(50, 100)
    assert np.isclose(w_low, 0.403836, atol=1e-5)
    assert np.isclose(w_high, 0.596164, atol=1e-5)

    # 2. Initialize a temporary git repository with two batch files:
    #    - batch_20261121.csv committed at 2026-11-20T18:00:00Z (BEFORE kickoff 2026-11-21T12:30:00Z -> VERIFIED)
    #    - batch_20261128.csv committed at 2026-11-28T16:00:00Z (AFTER kickoff 2026-11-28T15:00:00Z -> UNVERIFIED)
    repo_dir = tmp_path / "git_repo"
    preds_dir = repo_dir / "data" / "live" / "forward_predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=str(repo_dir), check=True)

    verified_batch_df = pd.DataFrame([
        {
            "batch_id": "batch_20261121",
            "generated_at_utc": "2026-11-20T17:00:00Z",
            "commit_hash": "aaaa",
            "results_sha256": "bbbb",
            "fixtures_sha256": "cccc",
            "match_id": "EPL_2627_20261121_ManCity_Fulham",
            "season": "2026/27",
            "date": "2026-11-21",
            "time": "12:30",
            "home_team": "Man City",
            "away_team": "Fulham",
            "pH": 0.65,
            "pD": 0.20,
            "pA": 0.15,
            "dixon_coles_pH": 0.64,
            "dixon_coles_pD": 0.21,
            "dixon_coles_pA": 0.15,
            "elo_pH": 0.66,
            "elo_pD": 0.19,
            "elo_pA": 0.15,
            "logistic_regression_pH": 0.65,
            "logistic_regression_pD": 0.20,
            "logistic_regression_pA": 0.15,
            "random_forest_pH": 0.65,
            "random_forest_pD": 0.20,
            "random_forest_pA": 0.15,
            "lightgbm_pH": 0.65,
            "lightgbm_pD": 0.20,
            "lightgbm_pA": 0.15,
            "max_prob": 0.65,
            "disagreement": 0.005,
            "B365H": 1.40,
            "B365D": 5.00,
            "B365A": 7.00,
        },
        {
            "batch_id": "batch_20261121",
            "generated_at_utc": "2026-11-20T17:00:00Z",
            "commit_hash": "aaaa",
            "results_sha256": "bbbb",
            "fixtures_sha256": "cccc",
            "match_id": "EPL_2627_20261121_Arsenal_Chelsea",
            "season": "2026/27",
            "date": "2026-11-21",
            "time": "15:00",
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "pH": 0.50,
            "pD": 0.28,
            "pA": 0.22,
            "dixon_coles_pH": 0.50,
            "dixon_coles_pD": 0.28,
            "dixon_coles_pA": 0.22,
            "elo_pH": 0.50,
            "elo_pD": 0.28,
            "elo_pA": 0.22,
            "logistic_regression_pH": 0.50,
            "logistic_regression_pD": 0.28,
            "logistic_regression_pA": 0.22,
            "random_forest_pH": 0.50,
            "random_forest_pD": 0.28,
            "random_forest_pA": 0.22,
            "lightgbm_pH": 0.50,
            "lightgbm_pD": 0.28,
            "lightgbm_pA": 0.22,
            "max_prob": 0.50,
            "disagreement": 0.000,
            "B365H": 1.95,
            "B365D": 3.50,
            "B365A": 3.80,
        },
    ])
    v_csv = preds_dir / "batch_20261121.csv"
    verified_batch_df.to_csv(v_csv, index=False)

    subprocess.run(["git", "add", str(v_csv)], cwd=str(repo_dir), check=True)
    env_before = {
        "GIT_AUTHOR_DATE": "2026-11-20T18:00:00Z",
        "GIT_COMMITTER_DATE": "2026-11-20T18:00:00Z",
        "PATH": "/usr/bin:/bin:/usr/local/bin",
    }
    subprocess.run(
        ["git", "commit", "-m", "commit verified batch before kickoff"],
        cwd=str(repo_dir),
        env=env_before,
        check=True,
        capture_output=True,
    )

    # Second batch committed AFTER kickoff
    unverified_batch_df = verified_batch_df.iloc[:1].copy()
    unverified_batch_df["batch_id"] = "batch_20261128"
    unverified_batch_df["match_id"] = "EPL_2627_20261128_Liverpool_Everton"
    unverified_batch_df["date"] = "2026-11-28"
    unverified_batch_df["time"] = "15:00"
    u_csv = preds_dir / "batch_20261128.csv"
    unverified_batch_df.to_csv(u_csv, index=False)

    subprocess.run(["git", "add", str(u_csv)], cwd=str(repo_dir), check=True)
    env_after = {
        "GIT_AUTHOR_DATE": "2026-11-28T16:00:00Z",
        "GIT_COMMITTER_DATE": "2026-11-28T16:00:00Z",
        "PATH": "/usr/bin:/bin:/usr/local/bin",
    }
    subprocess.run(
        ["git", "commit", "-m", "commit late batch after kickoff"],
        cwd=str(repo_dir),
        env=env_after,
        check=True,
        capture_output=True,
    )

    # Synthetic played results for all 3 matches
    results_df = pd.DataFrame([
        {
            "match_id": "EPL_2627_20261121_ManCity_Fulham",
            "season": "2026/27",
            "Date": pd.Timestamp("2026-11-21"),
            "HomeTeam": "Man City",
            "AwayTeam": "Fulham",
            "FTHG": 1,
            "FTAG": 1,
            "FTR": "D",
            "HS": 15.0,
            "AS": 8.0,
            "HST": 5.0,
            "AST": 3.0,
        },
        {
            "match_id": "EPL_2627_20261121_Arsenal_Chelsea",
            "season": "2026/27",
            "Date": pd.Timestamp("2026-11-21"),
            "HomeTeam": "Arsenal",
            "AwayTeam": "Chelsea",
            "FTHG": 2,
            "FTAG": 0,
            "FTR": "H",
            "HS": 14.0,
            "AS": 7.0,
            "HST": 6.0,
            "AST": 2.0,
        },
        {
            "match_id": "EPL_2627_20261128_Liverpool_Everton",
            "season": "2026/27",
            "Date": pd.Timestamp("2026-11-28"),
            "HomeTeam": "Liverpool",
            "AwayTeam": "Everton",
            "FTHG": 3,
            "FTAG": 1,
            "FTR": "H",
            "HS": 19.0,
            "AS": 6.0,
            "HST": 8.0,
            "AST": 2.0,
        },
    ])
    res_pq = repo_dir / "results_2026_27.parquet"
    results_df.to_parquet(res_pq, index=False)
    rep_md = repo_dir / "forward_report.md"

    score_res = score_forward_predictions(
        predictions_dir=preds_dir,
        results_parquet_path=res_pq,
        report_path=rep_md,
        repo_root=repo_dir,
    )

    assert len(score_res["verified_batches"]) == 1
    assert score_res["verified_batches"][0]["batch_id"] == "batch_20261121"
    assert len(score_res["unverified_batches"]) == 1
    assert score_res["unverified_batches"][0]["batch_id"] == "batch_20261128"

    # 3. Verify cumulative headline metrics equal src/evaluation/metrics.py on the 2 verified matches
    p_expected = np.array([[0.65, 0.20, 0.15], [0.50, 0.28, 0.22]], dtype=np.float64)
    y_expected = np.array(["D", "H"], dtype=str)
    head_m = score_res["cumulative_metrics"]["headline"]
    assert head_m["n_matches"] == 2
    assert np.isclose(head_m["rps"], float(ranked_probability_score(p_expected, y_expected)), atol=1e-12)
    assert np.isclose(head_m["log_loss"], float(log_loss(p_expected, y_expected)), atol=1e-12)
    assert np.isclose(head_m["brier"], float(brier_score(p_expected, y_expected)), atol=1e-12)
    assert np.isclose(head_m["accuracy"], float(accuracy(p_expected, y_expected)), atol=1e-12)
    assert score_res["bootstrap_headline_vs_b365"]["message"] == "sample too small for an interval"
    assert "sample too small for an interval" in rep_md.read_text(encoding="utf-8")
