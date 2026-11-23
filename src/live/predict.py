"""
Phase 8 Step 2: Live Forward-Test Predictor (`python -m src.live.predict --batch-date YYYY-MM-DD`).

Responsibilities:
- Select upcoming fixtures in the 7-day batch window `[batch_date, batch_date + 6 days]`
  from `data/live/fixtures_upcoming.parquet`.
- Enforce pre-prediction safety checks:
  1. Clean git worktree (`git status --porcelain` empty; note that untracked `data/live/`
     files created by `src.live.fetch` are verified via `data/live/fetch_metadata.yaml`,
     while any modified or untracked non-live file aborts immediately).
  2. Every file listed in `configs/final_test_manifest.yaml` matches its recorded SHA-256
     digest via `verify_final_test_manifest`.
  3. The live files (`data/live/results_2026_27.parquet` and `data/live/fixtures_upcoming.parquet`)
     exist and match the SHA-256 digests recorded by `src.live.fetch` in
     `data/live/fetch_metadata.yaml`.
  4. The output batch file `data/live/forward_predictions/batch_YYYYMMDD.csv` does not
     already exist (append-only; refuses to overwrite).
- Build history for the batch: all matches in `data/interim/matches_core.parquet` (`2000/01`
  to `2025/26`) plus played `2026/27` matches from `data/live/results_2026_27.parquet` with
  `Date < batch_date`.
- Fit each of the five locked base learners ONCE on seasons through the season preceding the
  target season (`2025/26` for `2026/27`) with its chosen kernel (exponential weights relative
  to the first match date of the target season) and tuned hyperparameters:
  - `Dixon-Coles` (`exp_h1`, `l2_penalty=1.0, max_goals=10`): uses its season-start fit.
  - `Elo + Ordered Logit` (`none`, `K=10.0, H=0.0, reg=0.2`): processes played target-season
    matches (`Date < batch_date`) in date-grouped chronological order and predicts the batch
    from the resulting ratings.
  - `Logistic Regression`, `Random Forest`, `LightGBM` (`full_uniform`): compute pre-kickoff
    features for each fixture via `compute_match_features` from `src/features/build.py` using
    strictly earlier played matches (`Date < fixture_date`), and predict using the season-start
    fitted models.
- Combine the five learner probabilities via `SimpleAverageCombiner` (`simple_average`,
  uncalibrated headline), and compute `max_prob` and `disagreement`.
- Write `data/live/forward_predictions/batch_YYYYMMDD.csv` and
  `reports/forward/batch_YYYYMMDD.md`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml

from src.evaluation.benchmarks import compute_implied_probabilities
from src.experiments.run_final import (
    CORE_PATH,
    MANIFEST_YAML,
    _run_git_cmd,
    compute_file_sha256,
    verify_final_test_manifest,
)
from src.features.build import (
    compute_match_features,
    get_feature_column_names,
)
from src.kernels import compute_kernel_weights
from src.live.fetch import (
    FETCH_METADATA_YAML,
    FIXTURES_UPCOMING_PARQUET,
    LIVE_SEASON_LABEL,
    OUTCOME_FORBIDDEN_COLUMNS,
    RESULTS_2026_27_PARQUET,
)
from src.models.calibration import compute_disagreement, compute_max_prob
from src.models.dixon_coles import DixonColesModel
from src.models.elo import EloModel
from src.models.ensemble import (
    BASE_LEARNER_ORDER,
    BASE_LEARNERS_YAML,
    CHOSEN_KERNELS_YAML,
    SimpleAverageCombiner,
    load_base_learners_config,
)
from src.models.lightgbm_model import LightGBMModel
from src.models.logistic_regression import LogisticRegressionModel
from src.models.ml_utils import FEATURE_COLUMNS_YAML, FEATURES_PATH, MODELS_YAML
from src.models.random_forest import RandomForestModel

FORWARD_PREDICTIONS_DIR = Path("data/live/forward_predictions")
FORWARD_REPORTS_DIR = Path("reports/forward")

BATCH_CSV_COLUMNS: list[str] = [
    "batch_id",
    "generated_at_utc",
    "commit_hash",
    "results_sha256",
    "fixtures_sha256",
    "match_id",
    "season",
    "date",
    "time",
    "home_team",
    "away_team",
    "pH",
    "pD",
    "pA",
    "dixon_coles_pH",
    "dixon_coles_pD",
    "dixon_coles_pA",
    "elo_pH",
    "elo_pD",
    "elo_pA",
    "logistic_regression_pH",
    "logistic_regression_pD",
    "logistic_regression_pA",
    "random_forest_pH",
    "random_forest_pD",
    "random_forest_pA",
    "lightgbm_pH",
    "lightgbm_pD",
    "lightgbm_pA",
    "max_prob",
    "disagreement",
    "B365H",
    "B365D",
    "B365A",
]


def compute_fixture_features_table(
    fixtures_df: pd.DataFrame,
    prior_played_matches: pd.DataFrame,
    known_seasons: Sequence[str] | None = None,
) -> pd.DataFrame:
    """
    Thin wrapper around `compute_match_features` in `src/features/build.py` to compute
    the 100 pre-kickoff features for upcoming unplayed fixtures (which have no outcome
    columns `FTHG, FTAG, FTR, HS, AS, HST, AST`) from `prior_played_matches`.

    Strictly drops any outcome columns from `fixtures_df` before calling
    `compute_match_features`, so even if a caller passes a DataFrame containing outcome
    columns, they can never be read.
    """
    feature_cols = get_feature_column_names()
    meta_cols = ["match_id", "season", "Date", "HomeTeam", "AwayTeam", "FTR"]
    ordered_cols = meta_cols + feature_cols

    if fixtures_df.empty:
        return pd.DataFrame(columns=ordered_cols)

    # Strip any outcome columns from fixtures_df so outcomes cannot be read
    clean_fixtures = fixtures_df[["match_id", "season", "Date", "HomeTeam", "AwayTeam"]].copy()
    clean_fixtures["Date"] = pd.to_datetime(clean_fixtures["Date"])

    prior_work = prior_played_matches.copy()
    prior_work["Date"] = pd.to_datetime(prior_work["Date"])

    if known_seasons is None:
        all_seasons = sorted(
            set(prior_work["season"].astype(str).unique()).union(
                set(clean_fixtures["season"].astype(str).unique())
            )
        )
    else:
        all_seasons = sorted(str(s) for s in known_seasons)

    feat_records: list[dict[str, Any]] = []
    for _, f_row in clean_fixtures.iterrows():
        # compute_match_features internally filters prior_work to Date < f_row['Date']
        rec = compute_match_features(
            match_row=f_row,
            prior_matches=prior_work,
            known_seasons=all_seasons,
        )
        feat_records.append(rec)

    res_df = pd.DataFrame(feat_records)
    return res_df[ordered_cols]


def verify_live_prediction_safety(
    repo_root: str | Path = ".",
    manifest_path: str | Path = MANIFEST_YAML,
    results_parquet_path: str | Path = RESULTS_2026_27_PARQUET,
    fixtures_parquet_path: str | Path = FIXTURES_UPCOMING_PARQUET,
    fetch_metadata_path: str | Path = FETCH_METADATA_YAML,
    require_clean_git: bool = True,
) -> dict[str, str]:
    """
    Safety checks before predicting a live batch:
    1. Clean git worktree (`git status --porcelain` has no modified tracked files;
       untracked files outside `data/live/` are also forbidden).
    2. Every file listed in `configs/final_test_manifest.yaml` matches its recorded SHA-256.
    3. The live parquet files (`results_2026_27.parquet`, `fixtures_upcoming.parquet`) exist
       and were produced by `src.live.fetch` (matching the SHA-256 digests recorded in
       `data/live/fetch_metadata.yaml`).
    """
    if require_clean_git:
        porcelain = _run_git_cmd(["status", "--porcelain"], cwd=repo_root)
        if porcelain:
            disallowed_lines = []
            for raw_line in porcelain.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                # Allow untracked files inside data/live/ created by the fetch step itself
                if line.startswith("?? ") and line[3:].strip().startswith("data/live/"):
                    continue
                disallowed_lines.append(raw_line)
            if disallowed_lines:
                raise RuntimeError(
                    "Live prediction safety guard failed: git working tree is dirty:\n"
                    + "\n".join(disallowed_lines)
                )

    manifest_sha = verify_final_test_manifest(repo_root=repo_root, manifest_path=manifest_path)

    res_p = Path(results_parquet_path)
    fix_p = Path(fixtures_parquet_path)
    meta_p = Path(fetch_metadata_path)

    if not res_p.exists():
        raise FileNotFoundError(
            f"Live results file not found at {res_p}. Run `python -m src.live.fetch` first."
        )
    if not fix_p.exists():
        raise FileNotFoundError(
            f"Live upcoming fixtures file not found at {fix_p}. Run `python -m src.live.fetch` first."
        )
    if not meta_p.exists():
        raise FileNotFoundError(
            f"Live fetch metadata file not found at {meta_p}. Run `python -m src.live.fetch` first."
        )

    with open(meta_p, "r", encoding="utf-8") as f:
        fetch_meta = yaml.safe_load(f) or {}

    res_sha = compute_file_sha256(res_p)
    fix_sha = compute_file_sha256(fix_p)

    expected_res_sha = str(fetch_meta.get("results_parquet_sha256", ""))
    expected_fix_sha = str(fetch_meta.get("fixtures_parquet_sha256", ""))

    if expected_res_sha and res_sha != expected_res_sha:
        raise RuntimeError(
            f"Live results parquet SHA-256 ({res_sha}) does not match fetch_metadata.yaml "
            f"({expected_res_sha}). Re-run `python -m src.live.fetch`."
        )
    if expected_fix_sha and fix_sha != expected_fix_sha:
        raise RuntimeError(
            f"Live fixtures parquet SHA-256 ({fix_sha}) does not match fetch_metadata.yaml "
            f"({expected_fix_sha}). Re-run `python -m src.live.fetch`."
        )

    try:
        commit_hash = _run_git_cmd(["rev-parse", "HEAD"], cwd=repo_root)
    except Exception:
        commit_hash = "unknown"

    return {
        "commit_hash": commit_hash,
        "manifest_sha256": manifest_sha,
        "results_sha256": res_sha,
        "fixtures_sha256": fix_sha,
    }


def fit_frozen_season_learners(
    prior_seasons_matches: pd.DataFrame,
    target_season: str,
    first_target_date: pd.Timestamp,
    historical_features_df: pd.DataFrame,
    base_learners: dict[str, dict[str, Any]] | None = None,
    base_learners_path: str | Path = BASE_LEARNERS_YAML,
    chosen_kernels_path: str | Path = CHOSEN_KERNELS_YAML,
    models_config_path: str | Path = MODELS_YAML,
    feature_config_path: str | Path = FEATURE_COLUMNS_YAML,
) -> dict[str, Any]:
    """
    Fit each of the five locked base learners ONCE on all completed seasons strictly
    before `target_season` (`prior_seasons_matches`), with sample-weight kernels computed
    relative to `first_target_date` (the first match Date of `target_season`).
    """
    if base_learners is None:
        base_learners = load_base_learners_config(
            base_learners_path=base_learners_path,
            chosen_kernels_path=chosen_kernels_path,
            models_path=models_config_path,
        )

    train_df = prior_seasons_matches[
        prior_seasons_matches["season"].astype(str) < str(target_season)
    ].copy().reset_index(drop=True)
    if train_df.empty:
        raise ValueError(f"No prior season matches found before target_season='{target_season}'.")

    fitted_models: dict[str, Any] = {}
    for m_name in BASE_LEARNER_ORDER:
        spec = base_learners[m_name]
        k_name = str(spec["kernel"])
        hp = spec["hyperparameters"]

        if k_name == "none":
            w_vec = None
        else:
            w_vec = compute_kernel_weights(
                train_df=train_df,
                target_season=target_season,
                kernel=k_name,
                first_target_date=first_target_date,
            )

        if m_name == "dixon_coles":
            model = DixonColesModel(
                l2_penalty=float(hp["l2_penalty"]),
                max_goals=int(hp.get("max_goals", 10)),
            ).fit(train_df, sample_weight=w_vec)
            fitted_models[m_name] = model

        elif m_name == "elo":
            model = EloModel(
                k_factor=float(hp["k_factor"]),
                home_advantage=float(hp["home_advantage"]),
                season_regression=float(hp["season_regression"]),
                freeze_in_season=False,
                config_path=models_config_path,
            ).fit(train_df, sample_weight=None)
            fitted_models[m_name] = model

        elif m_name == "logistic_regression":
            model = LogisticRegressionModel(
                C=float(hp["C"]),
                features_df=historical_features_df,
                feature_config_path=feature_config_path,
                models_config_path=models_config_path,
            ).fit(train_df, sample_weight=w_vec)
            fitted_models[m_name] = model

        elif m_name == "random_forest":
            model = RandomForestModel(
                n_estimators=int(hp.get("n_estimators", 500)),
                max_depth=int(hp["max_depth"]),
                min_samples_leaf=int(hp["min_samples_leaf"]),
                max_features=hp["max_features"],
                features_df=historical_features_df,
                feature_config_path=feature_config_path,
                models_config_path=models_config_path,
            ).fit(train_df, sample_weight=w_vec)
            fitted_models[m_name] = model

        elif m_name == "lightgbm":
            model = LightGBMModel(
                num_leaves=int(hp["num_leaves"]),
                min_data_in_leaf=int(hp["min_data_in_leaf"]),
                feature_fraction=float(hp["feature_fraction"]),
                lambda_l2=float(hp["lambda_l2"]),
                features_df=historical_features_df,
                feature_config_path=feature_config_path,
                models_config_path=models_config_path,
            ).fit(train_df, sample_weight=w_vec)
            fitted_models[m_name] = model

        else:
            raise ValueError(f"Unknown base learner '{m_name}'")

    return fitted_models


def predict_batch_with_frozen_models(
    batch_fixtures: pd.DataFrame,
    prior_seasons_matches: pd.DataFrame,
    in_season_played_matches: pd.DataFrame,
    target_season: str,
    fitted_models: dict[str, Any] | None = None,
    historical_features_df: pd.DataFrame | None = None,
    first_target_date: pd.Timestamp | None = None,
    batch_cutoff_date: pd.Timestamp | str | None = None,
    base_learners_path: str | Path = BASE_LEARNERS_YAML,
    chosen_kernels_path: str | Path = CHOSEN_KERNELS_YAML,
    models_config_path: str | Path = MODELS_YAML,
    feature_config_path: str | Path = FEATURE_COLUMNS_YAML,
) -> dict[str, Any]:
    """
    Core prediction engine shared by live `2026/27` forward prediction and historical
    date-by-date reproduction tests:
    - Strips any outcome columns from `batch_fixtures`.
    - Filters `in_season_played_matches` strictly to `Date < cutoff_date` (where `cutoff_date`
      is `batch_cutoff_date` if given, otherwise `min(batch_fixtures['Date'])`), so played
      in-season matches on or after the batch date are never seen.
    - Fits the 5 base learners once on `prior_seasons_matches` (`season < target_season`) if
      `fitted_models` is not already supplied.
    - Predicts `batch_fixtures` with:
      1. `dixon_coles`: season-start fitted model.
      2. `elo`: passes `[in_season_played_before_batch, batch_fixtures]` in chronological
         date-grouped order through `EloModel.predict_proba` (with `freeze_in_season=False`
         for the played history and no outcome reading on the unplayed batch fixtures) and
         slices the batch fixture rows. If the batch spans multiple dates, each fixture on
         Date `d` sees only played matches with `Date < batch_cutoff_date` (since upcoming
         fixtures in the batch have no outcomes, no ratings update occurs across unplayed
         dates in the batch).
      3. `logistic_regression`, `random_forest`, `lightgbm`: computes the 100 pre-kickoff
         features for `batch_fixtures` via `compute_fixture_features_table` using
         `prior_seasons_matches + in_season_played_before_batch`, updates each ML model's
         `_features_table` reference to that fixture feature table, and calls `predict_proba`.
    - Combines the 5 learner probability matrices via `SimpleAverageCombiner`, and returns
      per-learner probabilities, headline `[pH, pD, pA]`, `max_prob`, and `disagreement`.
    """
    if batch_fixtures.empty:
        raise ValueError("batch_fixtures cannot be empty.")

    # Never keep or inspect any outcome column on batch_fixtures
    keep_cols = [c for c in batch_fixtures.columns if c not in OUTCOME_FORBIDDEN_COLUMNS]
    clean_batch = batch_fixtures[keep_cols].copy().reset_index(drop=True)
    clean_batch["Date"] = pd.to_datetime(clean_batch["Date"])

    min_batch_date = pd.to_datetime(clean_batch["Date"].min())
    cutoff_dt = pd.to_datetime(batch_cutoff_date) if batch_cutoff_date is not None else min_batch_date
    if min_batch_date < cutoff_dt:
        raise ValueError(
            f"Batch fixture Date ({min_batch_date}) is earlier than batch_cutoff_date ({cutoff_dt})."
        )

    prior_s_df = prior_seasons_matches[
        prior_seasons_matches["season"].astype(str) < str(target_season)
    ].copy().reset_index(drop=True)
    prior_s_df["Date"] = pd.to_datetime(prior_s_df["Date"])

    in_s_df = in_season_played_matches.copy()
    if not in_s_df.empty:
        in_s_df["Date"] = pd.to_datetime(in_s_df["Date"])
        in_s_df = in_s_df[
            (in_s_df["season"].astype(str) == str(target_season))
            & (in_s_df["Date"] < cutoff_dt)
        ].sort_values(["Date", "HomeTeam"]).reset_index(drop=True)
    else:
        in_s_df = pd.DataFrame(columns=prior_s_df.columns)

    # Resolve first match date of target_season (for exponential kernel weights)
    if first_target_date is not None:
        resolved_first_date = pd.to_datetime(first_target_date)
    else:
        candidate_dates = []
        if not in_season_played_matches.empty:
            s_played = in_season_played_matches[
                in_season_played_matches["season"].astype(str) == str(target_season)
            ]
            if not s_played.empty:
                candidate_dates.append(pd.to_datetime(s_played["Date"].min()))
        candidate_dates.append(min_batch_date)
        resolved_first_date = min(candidate_dates)

    if fitted_models is None:
        if historical_features_df is None:
            historical_features_df = pd.read_parquet(FEATURES_PATH)
        fitted_models = fit_frozen_season_learners(
            prior_seasons_matches=prior_s_df,
            target_season=target_season,
            first_target_date=resolved_first_date,
            historical_features_df=historical_features_df,
            base_learners_path=base_learners_path,
            chosen_kernels_path=chosen_kernels_path,
            models_config_path=models_config_path,
            feature_config_path=feature_config_path,
        )

    # 1. Dixon-Coles prediction (season-start fit)
    dc_model: DixonColesModel = fitted_models["dixon_coles"]
    p_dc = dc_model.predict_proba(clean_batch)

    # 2. Elo prediction: process played in-season matches (< cutoff_dt) in date-grouped order,
    # then predict every fixture in clean_batch from the resulting ratings without updating ratings
    # across unplayed fixtures.
    elo_model: EloModel = fitted_models["elo"]
    if in_s_df.empty:
        # Advance Elo state for the season transition if no matches have been played yet
        _, ratings_now, cur_s, cur_teams, fb_now = elo_model._run_elo_sequence(
            df=clean_batch[["match_id", "season", "Date", "HomeTeam", "AwayTeam"]],
            ratings=elo_model.ratings_,
            current_season=elo_model.last_season_,
            current_season_teams=elo_model.last_season_teams_,
            fallback_rating=elo_model.fallback_rating_,
            require_outcomes_on_last_date=False,
            update_ratings=False,
        )
        diffs_batch, _, _, _, _ = elo_model._run_elo_sequence(
            df=clean_batch[["match_id", "season", "Date", "HomeTeam", "AwayTeam"]],
            ratings=ratings_now,
            current_season=cur_s,
            current_season_teams=cur_teams,
            fallback_rating=fb_now,
            require_outcomes_on_last_date=False,
            update_ratings=False,
        )
    else:
        # Advance Elo ratings through all played in-season matches strictly before cutoff_dt
        _, ratings_after_played, cur_s, cur_teams, fb_after_played = elo_model._run_elo_sequence(
            df=in_s_df,
            ratings=elo_model.ratings_,
            current_season=elo_model.last_season_,
            current_season_teams=elo_model.last_season_teams_,
            fallback_rating=elo_model.fallback_rating_,
            require_outcomes_on_last_date=True,
            update_ratings=True,
        )
        # Predict the unplayed batch fixtures with update_ratings=False (outcomes do not exist)
        diffs_batch, _, _, _, _ = elo_model._run_elo_sequence(
            df=clean_batch[["match_id", "season", "Date", "HomeTeam", "AwayTeam"]],
            ratings=ratings_after_played,
            current_season=cur_s,
            current_season_teams=cur_teams,
            fallback_rating=fb_after_played,
            require_outcomes_on_last_date=False,
            update_ratings=False,
        )

    from scipy.special import expit
    from src.models.base import validate_predicted_probabilities

    z1 = elo_model.theta1_ - elo_model.beta_ * diffs_batch
    z2 = elo_model.theta2_ - elo_model.beta_ * diffs_batch
    pA_elo = expit(z1)
    pAD_elo = expit(z2)
    pD_elo = np.maximum(pAD_elo - pA_elo, 0.0)
    pH_elo = np.maximum(1.0 - pAD_elo, 0.0)
    p_elo = validate_predicted_probabilities(
        np.column_stack([pH_elo, pD_elo, pA_elo]), n_expected=len(clean_batch)
    )

    # 3. ML models: compute pre-kickoff features for clean_batch from prior_s_df + in_s_df
    history_for_features = (
        pd.concat([prior_s_df, in_s_df], ignore_index=True)
        if not in_s_df.empty
        else prior_s_df
    )
    known_seasons = sorted(
        set(history_for_features["season"].astype(str).unique()).union({str(target_season)})
    )
    fixture_features_df = compute_fixture_features_table(
        fixtures_df=clean_batch,
        prior_played_matches=history_for_features,
        known_seasons=known_seasons,
    )

    ml_probs: dict[str, np.ndarray] = {}
    for m_name in ("logistic_regression", "random_forest", "lightgbm"):
        ml_model = fitted_models[m_name]
        orig_table = ml_model._features_table
        try:
            ml_model._features_table = fixture_features_df
            ml_probs[m_name] = ml_model.predict_proba(clean_batch)
        finally:
            ml_model._features_table = orig_table

    probs_by_learner: dict[str, np.ndarray] = {
        "dixon_coles": p_dc,
        "elo": p_elo,
        "logistic_regression": ml_probs["logistic_regression"],
        "random_forest": ml_probs["random_forest"],
        "lightgbm": ml_probs["lightgbm"],
    }

    # Stack into shape (N, 5, 3) in canonical BASE_LEARNER_ORDER
    learner_tensor = np.stack(
        [probs_by_learner[m] for m in BASE_LEARNER_ORDER],
        axis=1,
    )
    combiner = SimpleAverageCombiner(learner_order=BASE_LEARNER_ORDER)
    p_headline = combiner.predict_proba(learner_tensor)
    max_prob = compute_max_prob(p_headline)
    disagreement = compute_disagreement(learner_tensor, ensemble_probs=p_headline)

    return {
        "p_headline": p_headline,
        "probs_by_learner": probs_by_learner,
        "learner_tensor": learner_tensor,
        "max_prob": max_prob,
        "disagreement": disagreement,
        "fixture_features_df": fixture_features_df,
        "n_in_season_history_matches": int(len(in_s_df)),
    }


def _most_likely_label(p_row: np.ndarray) -> str:
    labels = ("H", "D", "A")
    return labels[int(np.argmax(p_row))]


def _confidence_tier(max_p: float) -> str:
    if max_p >= 0.65:
        return f"High ({max_p * 100:.1f}%)"
    if max_p >= 0.50:
        return f"Moderate ({max_p * 100:.1f}%)"
    return f"Low / Balanced ({max_p * 100:.1f}%)"


def generate_batch_predictions(
    batch_date: str,
    core_path: str | Path = CORE_PATH,
    features_path: str | Path = FEATURES_PATH,
    results_parquet_path: str | Path = RESULTS_2026_27_PARQUET,
    fixtures_parquet_path: str | Path = FIXTURES_UPCOMING_PARQUET,
    fetch_metadata_path: str | Path = FETCH_METADATA_YAML,
    manifest_path: str | Path = MANIFEST_YAML,
    predictions_out_dir: str | Path = FORWARD_PREDICTIONS_DIR,
    reports_out_dir: str | Path = FORWARD_REPORTS_DIR,
    repo_root: str | Path = ".",
    require_clean_git: bool = True,
) -> dict[str, Any]:
    """
    Generate forward predictions for upcoming fixtures in `[batch_date, batch_date + 6 days]`,
    enforcing all pre-prediction safety checks and writing:
      - `data/live/forward_predictions/batch_YYYYMMDD.csv`
      - `reports/forward/batch_YYYYMMDD.md`
    """
    try:
        start_dt = pd.Timestamp(datetime.strptime(batch_date.strip(), "%Y-%m-%d"))
    except ValueError as exc:
        raise ValueError(f"--batch-date must be formatted as YYYY-MM-DD, got {batch_date!r}") from exc

    end_dt = start_dt + pd.Timedelta(days=6)
    batch_ymd = start_dt.strftime("%Y%m%d")
    batch_id = f"batch_{batch_ymd}"

    out_csv_dir = Path(predictions_out_dir)
    out_rep_dir = Path(reports_out_dir)
    out_csv_path = out_csv_dir / f"{batch_id}.csv"
    out_md_path = out_rep_dir / f"{batch_id}.md"

    # Append-only guard: never overwrite an existing batch file
    if out_csv_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing forward-prediction batch file: {out_csv_path}"
        )

    safety_info = verify_live_prediction_safety(
        repo_root=repo_root,
        manifest_path=manifest_path,
        results_parquet_path=results_parquet_path,
        fixtures_parquet_path=fixtures_parquet_path,
        fetch_metadata_path=fetch_metadata_path,
        require_clean_git=require_clean_git,
    )

    matches_core = pd.read_parquet(core_path)
    hist_features = pd.read_parquet(features_path)
    results_2627 = pd.read_parquet(results_parquet_path)
    fixtures_upcoming = pd.read_parquet(fixtures_parquet_path)

    if not fixtures_upcoming.empty:
        fixtures_upcoming["Date"] = pd.to_datetime(fixtures_upcoming["Date"])
        win_mask = (fixtures_upcoming["Date"] >= start_dt) & (fixtures_upcoming["Date"] <= end_dt)
        batch_fixtures = (
            fixtures_upcoming.loc[win_mask]
            .sort_values(["Date", "HomeTeam"])
            .reset_index(drop=True)
        )
    else:
        batch_fixtures = pd.DataFrame(columns=fixtures_upcoming.columns)

    if batch_fixtures.empty:
        avail_dates = (
            sorted(fixtures_upcoming["Date"].dt.strftime("%Y-%m-%d").unique().tolist())
            if not fixtures_upcoming.empty
            else []
        )
        raise ValueError(
            f"No upcoming fixtures found in window [{start_dt.strftime('%Y-%m-%d')}, "
            f"{end_dt.strftime('%Y-%m-%d')}]. Available upcoming fixture dates: {avail_dates}"
        )

    pred_res = predict_batch_with_frozen_models(
        batch_fixtures=batch_fixtures,
        prior_seasons_matches=matches_core,
        in_season_played_matches=results_2627,
        target_season=LIVE_SEASON_LABEL,
        historical_features_df=hist_features,
        batch_cutoff_date=start_dt,
    )

    generated_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    p_head = pred_res["p_headline"]
    p_learners = pred_res["probs_by_learner"]
    max_prob = pred_res["max_prob"]
    disagreement = pred_res["disagreement"]

    csv_rows: list[dict[str, Any]] = []
    for i, (_, f_row) in enumerate(batch_fixtures.iterrows()):
        d_str = pd.to_datetime(f_row["Date"]).strftime("%Y-%m-%d")
        t_str = str(f_row.get("Time", "") or "").strip()
        b365h = f_row.get("B365H", np.nan)
        b365d = f_row.get("B365D", np.nan)
        b365a = f_row.get("B365A", np.nan)

        csv_rows.append({
            "batch_id": batch_id,
            "generated_at_utc": generated_at_utc,
            "commit_hash": safety_info["commit_hash"],
            "results_sha256": safety_info["results_sha256"],
            "fixtures_sha256": safety_info["fixtures_sha256"],
            "match_id": str(f_row["match_id"]),
            "season": str(f_row["season"]),
            "date": d_str,
            "time": t_str,
            "home_team": str(f_row["HomeTeam"]),
            "away_team": str(f_row["AwayTeam"]),
            "pH": float(p_head[i, 0]),
            "pD": float(p_head[i, 1]),
            "pA": float(p_head[i, 2]),
            "dixon_coles_pH": float(p_learners["dixon_coles"][i, 0]),
            "dixon_coles_pD": float(p_learners["dixon_coles"][i, 1]),
            "dixon_coles_pA": float(p_learners["dixon_coles"][i, 2]),
            "elo_pH": float(p_learners["elo"][i, 0]),
            "elo_pD": float(p_learners["elo"][i, 1]),
            "elo_pA": float(p_learners["elo"][i, 2]),
            "logistic_regression_pH": float(p_learners["logistic_regression"][i, 0]),
            "logistic_regression_pD": float(p_learners["logistic_regression"][i, 1]),
            "logistic_regression_pA": float(p_learners["logistic_regression"][i, 2]),
            "random_forest_pH": float(p_learners["random_forest"][i, 0]),
            "random_forest_pD": float(p_learners["random_forest"][i, 1]),
            "random_forest_pA": float(p_learners["random_forest"][i, 2]),
            "lightgbm_pH": float(p_learners["lightgbm"][i, 0]),
            "lightgbm_pD": float(p_learners["lightgbm"][i, 1]),
            "lightgbm_pA": float(p_learners["lightgbm"][i, 2]),
            "max_prob": float(max_prob[i]),
            "disagreement": float(disagreement[i]),
            "B365H": "" if pd.isna(b365h) else float(b365h),
            "B365D": "" if pd.isna(b365d) else float(b365d),
            "B365A": "" if pd.isna(b365a) else float(b365a),
        })

    batch_out_df = pd.DataFrame(csv_rows)[BATCH_CSV_COLUMNS]
    out_csv_dir.mkdir(parents=True, exist_ok=True)
    batch_out_df.to_csv(out_csv_path, index=False)

    _write_batch_markdown_report(
        out_md_path=out_md_path,
        batch_id=batch_id,
        start_dt=start_dt,
        end_dt=end_dt,
        generated_at_utc=generated_at_utc,
        safety_info=safety_info,
        n_prior_seasons_matches=len(matches_core),
        n_in_season_matches=pred_res["n_in_season_history_matches"],
        batch_out_df=batch_out_df,
    )

    print(
        f"[LIVE PREDICT] Batch {batch_id} ({start_dt.strftime('%Y-%m-%d')} to {end_dt.strftime('%Y-%m-%d')}): "
        f"{len(batch_out_df)} fixture(s) included:"
    )
    for _, r in batch_out_df.iterrows():
        t_disp = f" {r['time']}" if r["time"] else ""
        print(
            f"  - {r['date']}{t_disp}: {r['home_team']} vs {r['away_team']} "
            f"-> [pH={r['pH']:.3f}, pD={r['pD']:.3f}, pA={r['pA']:.3f}]"
        )
    print(f"[LIVE PREDICT] Wrote CSV:    {out_csv_path}")
    print(f"[LIVE PREDICT] Wrote Report: {out_md_path}")

    return {
        "batch_id": batch_id,
        "csv_path": out_csv_path,
        "report_path": out_md_path,
        "batch_df": batch_out_df,
        "safety_info": safety_info,
    }


def _write_batch_markdown_report(
    out_md_path: Path,
    batch_id: str,
    start_dt: pd.Timestamp,
    end_dt: pd.Timestamp,
    generated_at_utc: str,
    safety_info: dict[str, str],
    n_prior_seasons_matches: int,
    n_in_season_matches: int,
    batch_out_df: pd.DataFrame,
) -> None:
    lines: list[str] = []
    lines.append(f"# Exploratory Live Forward-Test Batch Report: `{batch_id}`")
    lines.append("")
    lines.append("## Batch Provenance & Integrity Metadata")
    lines.append(
        f"- **Batch Window:** `{start_dt.strftime('%Y-%m-%d')}` to `{end_dt.strftime('%Y-%m-%d')}` "
        f"(**{len(batch_out_df)} upcoming fixture(s)** in season `{LIVE_SEASON_LABEL}`)"
    )
    lines.append(f"- **Generated At (UTC):** `{generated_at_utc}`")
    lines.append(f"- **Git Commit Hash (`HEAD`):** `{safety_info['commit_hash']}`")
    lines.append(f"- **Locked Manifest SHA-256 (`configs/final_test_manifest.yaml`):** `{safety_info['manifest_sha256']}`")
    lines.append(f"- **Live Results SHA-256 (`data/live/results_2026_27.parquet`):** `{safety_info['results_sha256']}`")
    lines.append(f"- **Live Fixtures SHA-256 (`data/live/fixtures_upcoming.parquet`):** `{safety_info['fixtures_sha256']}`")
    lines.append(
        f"- **Training & In-Season History Used:** `{n_prior_seasons_matches:,}` historical matches "
        f"(`2000/01`–`2025/26`) for season-start model fits + `{n_in_season_matches:,}` played "
        f"`{LIVE_SEASON_LABEL}` matches strictly before `{start_dt.strftime('%Y-%m-%d')}` for Elo rating updates "
        f"and pre-kickoff rolling/EWM features."
    )
    lines.append("- **Pre-Registered Protocol:** `configs/live/forward_protocol.yaml` (Exploratory forward test)")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Headline Ensemble Forecasts vs Captured Bet365 Implied Probabilities")
    lines.append("")
    lines.append(
        "| Date | Time (UTC) | Fixture (`Home vs Away`) | Headline $P(H)$ | Headline $P(D)$ | Headline $P(A)$ | "
        "Most Likely | Confidence (`max_prob`) | Learner Disagreement | Bet365 Implied $[q_H, q_D, q_A]$ | Captured Odds $(o_H / o_D / o_A)$ |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")

    for _, r in batch_out_df.iterrows():
        p_vec = np.array([float(r["pH"]), float(r["pD"]), float(r["pA"])], dtype=np.float64)
        most_likely = _most_likely_label(p_vec)
        conf_str = _confidence_tier(float(r["max_prob"]))
        t_disp = str(r["time"]) if str(r["time"]) else "—"

        b365_vals = [r["B365H"], r["B365D"], r["B365A"]]
        if all(v != "" and not pd.isna(v) for v in b365_vals):
            odds_arr = np.array([[float(b365_vals[0]), float(b365_vals[1]), float(b365_vals[2])]], dtype=np.float64)
            q_probs, _ = compute_implied_probabilities(odds_arr)
            q_h, q_d, q_a = q_probs[0]
            b365_imp_str = f"`[{q_h:.3f}, {q_d:.3f}, {q_a:.3f}]`"
            b365_odds_str = f"`{float(b365_vals[0]):.2f} / {float(b365_vals[1]):.2f} / {float(b365_vals[2]):.2f}`"
        else:
            b365_imp_str = "— *(not posted)*"
            b365_odds_str = "—"

        lines.append(
            f"| `{r['date']}` | `{t_disp}` | **{r['home_team']} vs {r['away_team']}** | "
            f"**`{r['pH']:.3f}`** | **`{r['pD']:.3f}`** | **`{r['pA']:.3f}`** | "
            f"**`{most_likely}`** | {conf_str} | `{float(r['disagreement']):.4f}` | "
            f"{b365_imp_str} | {b365_odds_str} |"
        )

    lines.append("")
    lines.append("## 2. Individual Base-Learner Probabilities ($[P(H), P(D), P(A)]$")
    lines.append("")
    lines.append(
        "| Date | Fixture | Dixon-Coles (`exp_h1`) | Elo (`none`) | Logistic Reg (`full_uniform`) | "
        "Random Forest (`full_uniform`) | LightGBM (`full_uniform`) |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for _, r in batch_out_df.iterrows():
        lines.append(
            f"| `{r['date']}` | **{r['home_team']} vs {r['away_team']}** | "
            f"`[{r['dixon_coles_pH']:.3f}, {r['dixon_coles_pD']:.3f}, {r['dixon_coles_pA']:.3f}]` | "
            f"`[{r['elo_pH']:.3f}, {r['elo_pD']:.3f}, {r['elo_pA']:.3f}]` | "
            f"`[{r['logistic_regression_pH']:.3f}, {r['logistic_regression_pD']:.3f}, {r['logistic_regression_pA']:.3f}]` | "
            f"`[{r['random_forest_pH']:.3f}, {r['random_forest_pD']:.3f}, {r['random_forest_pA']:.3f}]` | "
            f"`[{r['lightgbm_pH']:.3f}, {r['lightgbm_pD']:.3f}, {r['lightgbm_pA']:.3f}]` |"
        )

    lines.append("")
    lines.append("## 3. How to Read This Table")
    lines.append(
        "- **Headline Probabilities ($P(H), P(D), P(A)$):** The uncalibrated equal-weight average (`simple_average`) "
        "of the five locked base learners (`Dixon-Coles`, `Elo + Ordered Logit`, `Multinomial Logistic Regression`, "
        "`Random Forest`, and `LightGBM`). The three numbers sum to `1.000` and represent the forecasted probability "
        "of a Home Win (`H`), Draw (`D`), and Away Win (`A`)."
    )
    lines.append(
        "- **Most Likely & Confidence (`max_prob`):** `Most Likely` is the outcome class with the highest predicted "
        "probability. `Confidence` reports `max_prob = max(P(H), P(D), P(A))`, which was shown in Phase 6b/7 to be "
        "strongly negatively correlated with match-level Ranked Probability Score (RPS). `Learner Disagreement` "
        "measures the spread across the five base learners around the ensemble mean (and was shown in Phase 6b/7 "
        "to add negligible linear signal once `max_prob` is controlled for)."
    )
    lines.append(
        "- **Bet365 Implied $[q_H, q_D, q_A]$:** Computed from the pre-match decimal odds captured at batch generation "
        "time by removing the bookmaker margin via proportional normalisation ($q_i = (1/o_i) / \\sum_j (1/o_j)$). "
        "Bookmaker odds are never used as model inputs."
    )
    lines.append(
        "- **Pre-Kickoff Verification Rule:** Per `configs/live/forward_protocol.yaml`, this batch counts as verified "
        "in `python -m src.live.score` only if the first git commit containing "
        f"`data/live/forward_predictions/{batch_id}.csv` has a commit timestamp strictly earlier than the earliest "
        "kickoff in this table."
    )

    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    out_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Predict a 7-day batch of upcoming 2026/27 EPL fixtures with the frozen pipeline."
    )
    parser.add_argument(
        "--batch-date",
        type=str,
        required=True,
        help="Start date of the 7-day batch window (YYYY-MM-DD).",
    )
    args = parser.parse_args(argv)
    return generate_batch_predictions(batch_date=args.batch_date)


if __name__ == "__main__":
    main()
