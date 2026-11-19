# Project State & Living Memory

## Goal
Probabilistic EPL win/draw/loss prediction. Claim: (a) how fast a frozen model decays as the gap from its training data grows, and (b) which window/kernel setups generalise best.

## Locked decisions
- Protocol: walk-forward (rolling and expanding).
- Recency: features plus sample-weight kernels (rectangular 3/5/10 seasons, full history, exponential with a few half-lives). Elo is tuned through its K-factor, with no kernel.
- Base models: Dixon-Coles, Elo with ordered logit, multinomial logistic regression, Random Forest, LightGBM.
- Combiner ladder: simple average, weighted vote, stacking. All reported.
- Calibration: temperature scaling on the final output, fitted on a fold separate from the one used for ensemble weights.
- Confidence: base-model disagreement plus entropy.
- Inputs: results plus team-level shot statistics. No player-level features.
- Odds: external benchmark only.
- Season forecasting: stretch goal.
- Metrics: RPS (primary), log loss, Brier, accuracy, macro-F1.
- Hardware: one M1 Pro 16 GB, no cloud GPU.

## Splits
Development: 2013/14 to 2017/18. Final test: 2018/19 to 2025/26, touched once at the end.

## Verified data facts (phase 1)
- 26 seasons 2000/01 to 2025/26, 380 matches each, 9,880 rows, 46 canonical clubs.
- Core fields and shots (HS, AS, HST, AST) have no nulls.
- Bet365 odds: absent 2000/01 to 2001/02, 100% populated 2002/03 to 2025/26.
- Pinnacle: 100% for 2012/13 to 2024/25, only 210 of 380 matches in 2025/26.
- Market average and closing odds (Avg*, AvgC*, MaxC*): 2019/20 onward. Betbrain average/max columns: 2005/06 to 2018/19.
- Raw quirks handled: latin-1 encoding in 0405.csv, trailing commas in 0304.csv and 0405.csv, one empty row in 1415.csv, mixed date formats.
- Team names are normalised through configs/team_names.yaml.

## Benchmark rule
Bet365 pre-match odds are the primary benchmark (complete for every test season). Pinnacle is secondary for 2018/19 to 2024/25. Market average and closing odds are an extra ceiling for 2019/20 onward. Remove the bookmaker margin by proportional normalisation.

## Files and schemas

### Data Files (`data/`)

- **`data/interim/matches.parquet`**: Master standardized tabular match dataset.
  - **Purpose:** Consolidated, cleaned, and sorted history of all completed Premier League matches from 2000/01 to 2025/26.
  - **Row Count:** 9,880 rows (exactly 380 matches × 26 seasons).
  - **Column Count:** 195 columns.
  - **Core Schema (12 columns, 0 nulls):** `match_id` (string), `season` (string), `Date` (datetime64[us]), `HomeTeam` (string), `AwayTeam` (string), `FTHG` (int64), `FTAG` (int64), `FTR` (string), `HS` (float64), `AS` (float64), `HST` (float64), `AST` (float64).
  - **Bookmaker Odds Families (183 columns, float64, sum: 183):**
    - `Market Max & Average` (30 columns): e.g. `AvgH`, `AvgD`, `AvgA` (closing: `AvgCH`, handicaps: `AHh`, `AHCh`)
    - `Betfair` (26 columns): e.g. `BFA`, `BFCA`, `BFCD`
    - `Betbrain` (18 columns): e.g. `Bb1X2`, `BbAH`, `BbAHh`
    - `Bet365` (15 columns): e.g. `B365<2.5`, `B365>2.5`, `B365A`
    - `Pinnacle` (14 columns): e.g. `P<2.5`, `P>2.5`, `PAHA`
    - `VC Bet / BetVictor` (12 columns): e.g. `BVA`, `BVCA`, `BVCD`
    - `Ladbrokes` (9 columns): e.g. `LBA`, `LBAH`, `LBAHA`
    - `Gamebookers` (8 columns): e.g. `GB<2.5`, `GB>2.5`, `GBA`
    - `1xBet` (6 columns): e.g. `1XBA`, `1XBCA`, `1XBCD`
    - `BetMGM` (6 columns): e.g. `BMGMA`, `BMGMCA`, `BMGMCD`
    - `Bwin` (6 columns): e.g. `BWA`, `BWCA`, `BWCD`
    - `Colossus` (6 columns): e.g. `CLA`, `CLCA`, `CLCD`
    - `Interwetten` (6 columns): e.g. `IWA`, `IWCA`, `IWCD`
    - `Sportingbet / Sporting Odds` (6 columns): e.g. `SBA`, `SBD`, `SBH`
    - `William Hill` (6 columns): e.g. `WHA`, `WHCA`, `WHCD`
    - `Blue Square` (3 columns): e.g. `BSA`, `BSD`, `BSH`
    - `Stan James` (3 columns): e.g. `SJA`, `SJD`, `SJH`
    - `Stanleybet` (3 columns): e.g. `SYA`, `SYD`, `SYH`
    *(See `reports/schema.md` for the full 183-column catalog).*

- **`data/interim/matches_core.parquet`**: Cleaned core match results and shot metrics partitioned away from odds columns.
  - **Purpose:** Source fixture records for feature engineering with zero bookmaker odds leakage.
  - **Row Count:** 9,880 rows (380 matches × 26 seasons).
  - **Column Count:** 12 columns.
  - **Column List:** `match_id`, `season`, `Date`, `HomeTeam`, `AwayTeam`, `FTHG`, `FTAG`, `FTR`, `HS`, `AS`, `HST`, `AST`.

- **`data/interim/odds.parquet`**: Partitioned bookmaker odds dataset.
  - **Purpose:** External benchmark odds isolated entirely from model feature inputs.
  - **Row Count:** 9,880 rows.
  - **Column Count:** 184 columns (`match_id` + 183 odds columns across 18 families).
  - **Column List:** `match_id`, plus all 183 odds features listed in `reports/schema.md`.

- **`data/processed/features.parquet`**: Master engineered pre-match feature matrix with stale history reset handling.
  - **Purpose:** Pre-kickoff features strictly computed with $Date < D$ (temporal anti-leakage guarantee) for all 9,880 matches, discarding pre-gap history after >200-day hiatuses.
  - **Row Count:** 9,880 rows.
  - **Column Count:** 106 columns (6 metadata/label columns + 100 pre-match features).
  - **Metadata/Label Schema:** `match_id` (string), `season` (string), `Date` (datetime64[us]), `HomeTeam` (string), `AwayTeam` (string), `FTR` (string).
  - **Feature Schema (100 features, float64):**
    - Rolling 5 (all venues, 21 cols): `home_roll_{metric}_5`, `away_roll_{metric}_5`, `diff_roll_{metric}_5` for `pts`, `gf`, `ga`, `shots`, `shots_against`, `sot`, `sot_against` (post-gap only).
    - Rolling 10 (all venues, 21 cols): `home_roll_{metric}_10`, `away_roll_{metric}_10`, `diff_roll_{metric}_10` for the same 7 metrics (post-gap only).
    - Venue Rolling 5 (21 cols): `home_venue_roll_{metric}_5` (home venue for home team), `away_venue_roll_{metric}_5` (away venue for away team), `diff_venue_roll_{metric}_5` for the same 7 metrics (post-gap only).
    - Exponentially Weighted Form (18 cols): `home_ewm_{metric}_{5|10}`, `away_ewm_{metric}_{5|10}`, `diff_ewm_{metric}_{5|10}` for `pts`, `gf`, `ga` with half-lives of 5 and 10 matches (post-gap only).
    - Rest Schedule (6 cols): `home_rest_days`, `away_rest_days`, `diff_rest_days` (capped at 14 days); `home_rest_days_gt_14`, `away_rest_days_gt_14`, `diff_rest_days_gt_14` (flags for gap > 14 days).
    - Cold-Start & Reset Counters (6 cols): `home_n_prior_matches`, `away_n_prior_matches`, `diff_n_prior_matches` (cumulative prior dataset matches), `home_matches_since_reset`, `away_matches_since_reset`, `diff_matches_since_reset` (matches played strictly after last >200-day hiatus).
    - Promoted Indicator (3 cols): `home_is_promoted`, `away_is_promoted`, `diff_is_promoted` (1.0 if team was absent in prior dataset season, 0.0 if present, NaN in 2000/01).
    - Matchweek Progression (4 cols): `home_matchweek`, `away_matchweek`, `diff_matchweek`, `matchweek`.
    *(See `configs/feature_columns.yaml` for complete ordered column catalog).*

- **`data/predictions/dev_phase4a.parquet`**: Validated out-of-sample development predictions for Phase 4a statistical base models (`dixon_coles` and `elo` with `full_uniform` expanding window).
  - **Purpose:** Stores probabilistic `[pH, pD, pA]` forecasts across `DEV_SEASONS` (`2013/14` to `2017/18`).
  - **Row Count:** 3,800 rows (1,900 development matches × 2 models).
  - **Column Count:** 7 columns.
  - **Schema:** `season` (string), `match_id` (string), `model` (string), `kernel` (string), `pH` (float64), `pD` (float64), `pA` (float64).

- **`data/predictions/dev_phase4b.parquet`**: Validated out-of-sample development predictions for Phase 4b machine-learning base models (`logistic_regression`, `random_forest`, and `lightgbm` with `full_uniform` expanding window).
  - **Purpose:** Stores probabilistic `[pH, pD, pA]` forecasts across `DEV_SEASONS` (`2013/14` to `2017/18`).
  - **Row Count:** 5,700 rows (1,900 development matches × 3 ML models).
  - **Column Count:** 7 columns.
  - **Schema:** `season` (string), `match_id` (string), `model` (string), `kernel` (string), `pH` (float64), `pD` (float64), `pA` (float64).

- **`data/raw/*.csv`**: 26 original, unedited season files downloaded from football-data.co.uk (`0001.csv` through `2526.csv`).
  - **Purpose:** Source match records for each season.
  - **Row Count:** 380 rows per file (9,880 rows total).
  - **Column List:** Ranges from 45 columns (`0001.csv`) to 132 columns (`2526.csv`), including `Div`, `Date`, `HomeTeam`, `AwayTeam`, `FTHG`, `FTAG`, `FTR`, `HTHG`, `HTAG`, `HTR`, `Attendance`, `Referee`, match shots (`HS`, `AS`, `HST`, `AST`), corners, fouls, cards, booking points, and available odds lines.

---

### Source Code Modules (`src/`)

- **`src/__init__.py`**: Root source package marker.
- **`src/config/__init__.py`**: Configuration package marker.
- **`src/config/splits.py`**: Dataset split definitions (`DEV_SEASONS`, `FINAL_TEST_SEASONS`) and anti-leakage selection guard.
  - `assert_selection_allowed(seasons)`: Validates that input seasons do not intersect `FINAL_TEST_SEASONS` unless `ALLOW_FINAL_TEST=1` is set.
- **`src/data/__init__.py`**: Data processing package marker.
- **`src/data/download.py`**: Raw data acquisition pipeline.
  - `download_season(season_code, raw_dir, force)`: Fetches a single season's raw CSV from football-data.co.uk if not already present.
  - `download_all_seasons(raw_dir, force)`: Downloads all 26 seasons (2000/01 through 2025/26) into `data/raw/`.
- **`src/data/ingest.py`**: Core data normalization and standardization pipeline.
  - `slugify(text)`: Creates an alphanumeric slug for identifier generation.
  - `season_code_to_label(season_code)`: Converts 4-digit code (e.g. `1314`) to standard label (`2013/14`).
  - `load_team_mapping(config_path)`: Loads canonical team name mapping from YAML.
  - `parse_date(date_str, file_name, line_num)`: Parses 2-digit and 4-digit date representations into Python `datetime`.
  - `read_raw_csv_lines(file_path)`: Reads CSVs handling UTF-8/latin-1 fallback, strips BOM, trims trailing empty cells, and logs empty lines.
  - `ingest_season(file_path, team_mapping)`: Ingests, normalizes, and cleans a single season table.
  - `ingest_all_matches(raw_dir, config_path, output_path)`: Runs full pipeline across all 26 seasons, assigns stable `match_id`, sorts chronologically, and writes `matches.parquet`.
  - `get_team_appearances(raw_dir, config_path)`: Analyzes raw CSVs to report clubs appearing in all vs only some seasons.
- **`src/data/validate.py`**: Quality audit and verification CLI.
  - `generate_validation_report(parquet_path, config_path)`: Computes and returns human-readable audit of row counts, fixtures, scores, team games, and name consistency.
- **`src/data/generate_schema_report.py`**: Schema report generation utility.
  - `get_family(col)`: Classifies any odds column into its corresponding bookmaker family using prefix rules.
- **`src/features/__init__.py`**: Feature engineering package marker.
- **`src/features/build.py`**: Leak-free pre-match feature engineering pipeline with hiatus reset handling.
  - `get_feature_column_names() -> list[str]`: Return the ordered list of all 100 engineered feature column names (excluding metadata/label).
  - `compute_match_features(match_row: pd.Series | dict[str, Any], prior_matches: pd.DataFrame, known_seasons: Sequence[str] | None = None) -> dict[str, Any]`: Compute features for a single match given a DataFrame of prior matches with strict temporal cutoff ($Date < D$) and 200-day gap history reset.
  - `build_features(matches_df: pd.DataFrame) -> pd.DataFrame`: Build the full feature matrix for matches_df using only strictly earlier matches ($Date < D$) and discarding pre-gap history after >200-day breaks.
  - `save_features(features_df: pd.DataFrame, output_path: str | Path = "data/processed/features.parquet", config_path: str | Path = "configs/feature_columns.yaml") -> None`: Save the features DataFrame to Parquet and dump the column list to YAML.
- **`src/features/generate_report.py`**: Script to generate `reports/feature_report.md` computing feature statistics, missingness, reset distributions, and correlation audits.
- **`src/evaluation/__init__.py`**: Evaluation package marker exporting project metrics, baselines, benchmarks, and walk-forward tools.
- **`src/evaluation/metrics.py`**: Probabilistic outcome metrics suite with per-match and aggregate options.
  - `log_loss(P, y, eps=1e-15, per_match=False)`: Multi-class logarithmic loss.
  - `brier_score(P, y, per_match=False)`: Multi-class Brier score $\sum_k (p_k - o_k)^2$.
  - `ranked_probability_score(P, y, per_match=False)`: Three-outcome Ranked Probability Score (RPS) with natural ordering H, D, A.
  - `accuracy(P, y)`: Classification accuracy of $\operatorname{argmax}(P) == y$.
  - `macro_f1(P, y)`: Macro-averaged F1 score across classes H, D, A, returning 0.0 for never-predicted classes.
  - `evaluate_predictions(P, y)`: Convenience dictionary evaluator computing all five core metrics.
  - `validate_predictions_and_labels(P, y)`: Input array and probability validation (shape $(n, 3)$, probabilities in $[0, 1]$, rows sum to 1 within $10^{-6}$, no NaN).
- **`src/evaluation/benchmarks.py`**: Bookmaker odds implied probability extractor and margin overround auditing.
  - `compute_implied_probabilities(odds_arr)`: Derives proportionally normalised probabilities $q_i = (1 / o_i) / \sum_j (1 / o_j)$ and overround $\sum_j (1 / o_j)$. Fails loudly on non-positive, NaN, or anomalous odds.
  - `get_bookmaker_benchmark(bookmaker, seasons, df)`: Extracts validated predictions table for `Bet365`, `Pinnacle`, or `Betbrain_Avg`.
  - `load_benchmark_data(odds_path, core_path)`: Joins core fixture metadata with bookmaker odds on `match_id`.
  - `compute_overround_report(df, seasons)`: Summarises mean, min, and max overrounds per season across bookmakers.
- **`src/evaluation/baselines.py`**: Naive and historical reference baseline predictors.
  - `predict_uniform(matches_df)`: Produces $(1/3, 1/3, 1/3)$ predictions.
  - `predict_always_home(matches_df)`: Produces deliberate miscalibrated anchor $(0.98, 0.01, 0.01)$.
  - `predict_expanding_class_frequency(target_matches_df, history_matches_df)`: Computes empirical class frequencies strictly from historical fixtures prior to the first kickoff date of each target season.
- **`src/evaluation/walkforward.py`**: Walk-forward temporal validation harness and statistical testing.
  - `train_indices(df, target_season, window_seasons=None)`: Extracts training indices from earlier seasons with strict pre-kickoff date assertion ($Date < \min(Date_{\text{target}})$).
  - `validate_predictions(predictions_df, matches_core=None)`: Validates table structure (`[season, match_id, model, kernel, pH, pD, pA]`), simplex constraints, known `match_id`s, absence of duplicates, and complete season coverage.
  - `score(predictions, labels=None, seasons=None, per_season=False)`: Scores predictions across models/kernels with split guard enforcement (`assert_selection_allowed`).
  - `paired_bootstrap_ci(loss_a, loss_b, n_boot=2000, seed=None)`: Computes paired difference mean with a 95% match-level bootstrap interval using canonical config seed.
  - `load_seed(seed_path="configs/seed.yaml")`: Helper loading the canonical project random seed.
- **`src/evaluation/generate_report.py`**: Script generating `reports/baseline_report.md` across development seasons.
- **`src/models/__init__.py`**: Models package marker exporting `MatchModel`, `validate_predicted_probabilities`, `DixonColesModel`, `EloModel`, `load_elo_config`, `tune_elo_hyperparameters`, `LogisticRegressionModel`, `load_logreg_config`, `tune_logreg_hyperparameters`, `RandomForestModel`, `load_rf_config`, `tune_rf_hyperparameters`, `LightGBMModel`, `LIGHTGBM_AVAILABLE`, `LIGHTGBM_IMPORT_ERROR`, `load_lgbm_config`, and `tune_lgbm_hyperparameters`.
- **`src/models/base.py`**: Base model interface and probability simplex validator.
  - `validate_predicted_probabilities(probs, n_expected=None)`: Validates `(n, 3)` probability array, no NaN/Inf, values in `[0, 1]`, and rows summing to `1.0` within `1e-6`.
  - `MatchModel`: Abstract base class defining `name: str`, `fit(train_matches, sample_weight=None) -> MatchModel`, and `predict_proba(matches) -> np.ndarray`.
- **`src/models/dixon_coles.py`**: Vectorized Dixon-Coles (1997) bivariate Poisson goal model with analytic gradient and L2 regularization.
  - `DixonColesModel(l2_penalty=0.1, max_goals=10, max_iter=500)`: Fits attack strengths (`mean(a) == 0`), defence strengths, home advantage $\gamma$, and low-score correlation $\rho$ by weighted maximum likelihood using `L-BFGS-B`. Uses the average attack and defence of the 3 lowest-points clubs from the last training season for unseen promoted teams.
- **`src/models/elo.py`**: Sequential date-grouped Elo rating system with an ordered logit probability mapping.
  - `load_elo_config(config_path="configs/models.yaml")`: Loads tuned Elo hyperparameters (`k_factor`, `home_advantage`, `season_regression`).
  - `EloModel(k_factor=None, home_advantage=None, season_regression=None, initial_rating=1500.0, freeze_in_season=False, config_path="configs/models.yaml")`: Processes matches in chronological `Date` groups (predicting all matches on `Date` $D$ before updating ratings from any match on `Date` $D$, or keeping ratings frozen across the target season when `freeze_in_season=True`), applies between-season regression toward the league mean, assigns unseen clubs the mean rating of the 3 lowest-rated clubs from the prior season, and maps pre-match rating differences $d$ via maximum-likelihood ordered logit ($\theta_1 < \theta_2$). Ignores `sample_weight`.
  - `tune_elo_hyperparameters(matches_core, tune_seasons=("2008/09", ..., "2012/13"), k_grid=(4.0, 6.0, 8.0, 10.0, 14.0, 20.0), home_adv_grid=(0.0, 20.0, 40.0, 60.0), regression_grid=(0.1, 0.2, 0.3), config_path="configs/models.yaml")`: Performs expanding walk-forward hyperparameter tuning strictly on pre-development seasons (`2008/09` to `2012/13`), selecting by mean RPS and saving to `configs/models.yaml`.
- **`src/models/ml_utils.py`**: Shared feature-whitelist enforcement, explicit label encoding (`H -> 0, D -> 1, A -> 2`), zero-weight filtering, and NaN pattern indicator builders for ML models.
  - `load_project_seed(seed_path="configs/seed.yaml")`: Loads canonical project random seed.
  - `load_feature_whitelist(config_path="configs/feature_columns.yaml")`: Loads the 100 whitelisted feature names.
  - `get_logreg_feature_columns(whitelist=None, config_path="configs/feature_columns.yaml")`: Returns the 32 `diff_*` columns (excluding `diff_matchweek`).
  - `load_and_validate_features_table(features_path, config_path, features_df=None)`: Loads `data/processed/features.parquet` and asserts feature columns equal `configs/feature_columns.yaml`.
  - `resolve_match_features(matches, selected_cols, features_table, whitelist)`: Joins on `match_id` without reading match outcome columns.
  - `encode_labels(ftr_series)`: Maps `{'H': 0, 'D': 1, 'A': 2}`.
  - `filter_positive_weights(train_matches, sample_weight)`: Drops rows with `sample_weight == 0` and normalizes all-ones weights.
  - `get_nan_group_columns(feature_cols, group_name)`: Maps each of `('roll_5', 'roll_10', 'venue_roll_5', 'ewm_5', 'ewm_10')` to its member columns.
  - `compute_nan_group_indicators(X_df, feature_cols)`: Computes the 5 binary missingness indicator flags.
  - `map_classifier_probabilities(clf, X, single_class=None)`: Maps classifier output probabilities explicitly via `H -> 0, D -> 1, A -> 2` into `[pH, pD, pA]`.
- **`src/models/logistic_regression.py`**: Multinomial L2-regularized Logistic Regression model.
  - `load_logreg_config(config_path="configs/models.yaml")`: Loads tuned regularization parameter `C`.
  - `LogisticRegressionModel(C=None, max_iter=1000, features_path=..., feature_config_path=..., models_config_path=..., seed_path=..., features_df=None)`: Fits training-only median imputation on the 32 `diff_*` features, appends the 5 NaN group indicators, fits training-only `StandardScaler`, and fits multinomial L2 `LogisticRegression`. Includes `get_top_standardized_coefficients(top_n=10)`.
  - `tune_logreg_hyperparameters(matches_core, tune_seasons, c_grid=(0.0003, 0.001, 0.003, 0.01, 0.03), config_path="configs/models.yaml")`: Tunes `C` on pre-development seasons `2008/09`–`2012/13` by mean RPS.
- **`src/models/random_forest.py`**: 500-tree Random Forest classifier on all 100 features plus 5 NaN pattern indicators.
  - `load_rf_config(config_path="configs/models.yaml")`: Loads tuned `max_depth`, `min_samples_leaf`, and `max_features`.
  - `RandomForestModel(n_estimators=500, max_depth=None, min_samples_leaf=None, max_features=None, n_jobs=-1, ...)`: Fits training-only median imputation on all 100 features, appends the 5 NaN group indicators, and fits `RandomForestClassifier` with seed 42.
  - `tune_rf_hyperparameters(matches_core, tune_seasons, max_depth_grid=(8, 10, 12), min_samples_leaf_grid=(40, 80, 160), max_features_grid=("sqrt",), config_path="configs/models.yaml")`: Tunes Random Forest hyperparameters on `2008/09`–`2012/13` by mean RPS.
- **`src/models/lightgbm_model.py`**: Multiclass LightGBM model with native NaN handling and last-training-season early stopping.
  - `ensure_lightgbm_available()`: Raises `RuntimeError` if LightGBM cannot be imported.
  - `load_lgbm_config(config_path="configs/models.yaml")`: Loads LightGBM hyperparameters.
  - `LightGBMModel(num_leaves=None, min_data_in_leaf=None, feature_fraction=None, lambda_l2=None, learning_rate=0.03, bagging_fraction=0.8, bagging_freq=1, ...)`: Selects boosting rounds via early stopping on the last training season, then refits on all active training rows. Includes `get_top_gain_importances(top_n=15)`.
  - `tune_lgbm_hyperparameters(matches_core, tune_seasons, num_leaves_grid=(4, 8, 16), min_data_in_leaf_grid=(20, 50, 100), feature_fraction_grid=(0.5, 0.8), lambda_l2_grid=(1.0, 10.0), config_path="configs/models.yaml")`: Walk-forward tuner on `2008/09`–`2012/13`.
- **`src/experiments/__init__.py`**: Experiment runner package marker.
- **`src/experiments/run_phase4a.py`**: Phase 4a walk-forward evaluation runner (`python -m src.experiments.run_phase4a`).
  - `run_phase4a(core_path, predictions_path, report_path, models_config_path)`: Fits `DixonColesModel` and `EloModel` with `full_uniform` expanding window across `DEV_SEASONS`, validates and writes `data/predictions/dev_phase4a.parquet`, scores against baselines and bookmakers, and writes `reports/phase4a_report.md`.
- **`src/experiments/run_phase4b.py`**: Phase 4b/4c walk-forward evaluation runner (`python -m src.experiments.run_phase4b`).
  - `run_phase4b(core_path, phase4a_preds_path, phase4b_preds_path, report_path, models_config_path)`: Evaluates all three Phase 4b ML models alongside Dixon-Coles and Elo, runs old-vs-retuned Elo and Frozen-Elo diagnostics, computes 5-model per-match RPS correlation, pairwise $P(\text{Home})$ mean absolute differences, and the untuned equal-weight 5-model average diagnostic, writes `data/predictions/dev_phase4b.parquet`, and generates `reports/phase4b_report.md`.

---

### Reports (`reports/`)

- **`reports/schema.md`**: Master catalog and taxonomy of all 195 dataset columns and 183 bookmaker odds lines.
- **`reports/feature_report.md`**: Complete feature engineering audit, missingness tables, reset distributions, and correlation with goal difference.
- **`reports/baseline_report.md`**: Baseline and bookmaker benchmark evaluation report across the 1,900 development fixtures (2013/14–2017/18), including pooled metrics, per-season tables, bookmaker overrounds, and paired bootstrap significance tests.
- **`reports/phase4a_report.md`**: Phase 4a development evaluation report comparing `DixonColesModel` and `EloModel` (`full_uniform`) against `expanding_class_frequency`, `Bet365`, and `Pinnacle` across `2013/14`–`2017/18` with paired bootstrap 95% CIs, seasonal parameters ($\gamma, \rho, \beta, \theta_1, \theta_2$), and fit times.
- **`reports/phase4b_report.md`**: Phase 4b development evaluation report comparing all five base models (`dixon_coles`, `elo`, `logistic_regression`, `random_forest`, `lightgbm`), `expanding_class_frequency`, `Bet365`, and `Pinnacle` across `2013/14`–`2017/18`, including old-vs-retuned Elo, the Frozen-Elo diagnostic, 10 paired bootstrap 95% CI comparisons, top 15 LightGBM gain importances, directional logistic regression sign check, and the 5-model diversity / untuned equal-weight average diagnostics.

---

### Configurations (`configs/`)

- **`configs/team_names.yaml`**: Canonical club name normalization registry.
  - **Purpose:** Maps each raw string variant across all 26 raw CSVs to its single canonical club identifier (46 canonical clubs). Prevents entity fragmentation and ensures 1-to-1 consistency.
- **`configs/feature_columns.yaml`**: Master registry of engineered feature columns.
  - **Purpose:** Explicit schema documentation defining all 100 feature names and their exact sequence.
- **`configs/seed.yaml`**: Global random seed configuration.
  - **Purpose:** Stores the canonical project random seed (`seed: 42`) satisfying AGENTS.md rule that all randomness derives from configs.
- **`configs/models.yaml`**: Model hyperparameters configuration.
  - **Purpose:** Stores pre-development (`2008/09`–`2012/13`) tuned hyperparameters for `elo` (`k_factor: 10.0`, `home_advantage: 0.0`, `season_regression: 0.2`, pre-dev mean RPS `0.194559`), `dixon_coles` (`l2_penalty: 0.1`, `max_goals: 10`), `logistic_regression` (`C: 0.001`, pre-dev mean RPS `0.196687`), `random_forest` (`n_estimators: 500`, `max_depth: 8`, `min_samples_leaf: 40`, `max_features: sqrt`, pre-dev mean RPS `0.196247`), and `lightgbm` (`num_leaves: 4`, `min_data_in_leaf: 20`, `feature_fraction: 0.5`, `lambda_l2: 10.0`, pre-dev mean RPS `0.197560`).

---

## Open questions
- Decisions closed: (1) data starts at 2000/01, confirmed by the team; (2) the combiner is a ladder of simple average, weighted vote and stacking, all reported; (3) JEV is not part of the project, because its meaning is unknown, and confidence is measured by base-model disagreement plus entropy.

## Known pitfalls
- 2020/21 (no crowds) and 2019/20 (COVID interruption) are drift stress seasons.
- Promoted teams have no recent history (cold start).
- Draw is the hardest class; macro-F1 will be low for it.
- Odds columns are 183 of 195 columns, so there is a leakage risk if they are not separated.
- Stale multi-year history: teams returning to the EPL after relegation (e.g. Leeds, Ipswich, Hull, Crystal Palace) have stale multi-year gaps; rolling and EWM form must discard pre-gap data.
- At final evaluation, benchmarks with partial coverage (Pinnacle 2025/26 covers 210 of 380 matches) must be compared on the intersection of matches that every method covers.
- Phase 4b machine-learning models must handle the NaN tails of promoted and returning clubs (including >200-day hiatus resets) with imputation fitted on the training window only, plus missingness indicators.
- Known technical debt: `src/features/build.py` duplicates per-team feature computation logic between `compute_match_features` and `build_features` (guarded against drift by `test_truncation_invariance`, deferred from refactoring during Phase 4a).

## Phase log
- Phase 1: Ingestion and validation, 8/8 tests pass.
- Project memory & split guards: added `AGENTS.md`, `src/config/splits.py` (`DEV_SEASONS` 2013/14–2017/18, `FINAL_TEST_SEASONS` 2018/19–2025/26), `docs/PROJECT_STATE.md`, and 5 anti-leakage selection tests in `tests/test_splits.py` (all passed).
- Memory & schema audit: verified and documented all 183 odds columns partitioned across 18 families (sum: 183, 0 unassigned); generated full schema reference in `reports/schema.md`; added `tests/test_schema.py` expanding test suite to 16/16 passed.
- Phase 2 (Feature Engineering & Leakage Verification):
  - Partitioned `data/interim/matches.parquet` into `data/interim/matches_core.parquet` (12 columns: 6 fixture + scores + shots) and `data/interim/odds.parquet` (184 columns: `match_id` + 183 odds lines), ensuring bookmaker odds are quarantined from feature generation.
  - Built leak-free pre-kickoff feature pipeline in `src/features/build.py` enforcing strict pre-match temporal availability ($Date < D$) without relying on row ordering.
  - Stale History Reset Rule (200-day gap): Discards historical matches prior to any >200-day hiatus for all form calculations (rolling, venue rolling, and EWM), keeping `n_prior_matches` cumulative and introducing `matches_since_reset` (home, away, diff).
  - Engineered 100 features saved to `data/processed/features.parquet` (9,880 rows × 106 columns: 6 metadata/labels + 100 features), with full schema recorded in `configs/feature_columns.yaml`.
  - Added comprehensive leakage and reset test suite in `tests/test_leakage.py` (6 tests, expanding test suite from 16 to 22 tests, all passing):
    1. Truncation invariance: verified on 554 fixtures (opening matchweek of all 26 seasons + 300 seeded random fixtures) that recomputing features using only rows with $Date < D$ exactly matches stored values ($tol = 10^{-7}$).
    2. Perturbation invariance: randomly modified goals, result, and shots of 50 seeded matches and all subsequent fixtures; verified pre-match feature vectors remain strictly unchanged.
    3. Column whitelist: verified 0 post-kickoff (`FT*`, `HS`, etc.) or odds columns leak into features, and columns exactly match config.
    4. Dataset integrity: verified 0 duplicate `match_id`s and 1:1 row count alignment with `matches_core.parquet`.
    5. Hiatus reset verification: verified that for all 49 matches where a team returns after >200 days, `matches_since_reset = 0` and all rolling form features are NaN.
    6. Hull and Crystal Palace 2013/14 verification: verified both returning clubs have NaN rolling form features in their first 2013/14 matches.
  - Generated `reports/feature_report.md` detailing feature definitions, hiatus resets by season, missingness across all 26 seasons, sample vectors for 2013/14 kickoff matches, and predictive correlation analysis showing `diff_roll_pts_10` correlates with match goal difference ($+0.3528$ overall, positive in all 26 seasons).
  - Surprises & Findings: Discovered 49 instances of clubs returning after >200-day hiatuses across 23 seasons (maximum hiatus: Ipswich Town at 8,134 days / 22 years); verified 7,106 team-matches operate with active post-gap history rather than ancient stale records.
- Phase 3 (Evaluation Harness, Metrics, Benchmarks, & Baselines):
  - Built pure, zero-external-dependency metrics suite in `src/evaluation/metrics.py`: `log_loss`, `brier_score`, `ranked_probability_score` (RPS, primary metric), `accuracy`, and `macro_f1`. Added validation preventing invalid shapes, probabilities outside $[0, 1]$, non-simplex rows, and NaNs.
  - Added unit test suite in `tests/test_metrics.py` (5 tests) verifying metrics against analytical hand-computed benchmarks (uniform predictions: $\ln 3 \approx 1.0986$, Brier $2/3$, RPS $5/18$ for H/A and $1/9$ for D; perfect predictions: 0 loss, 1.0 accuracy; strictly proper RPS vs Brier ordering test; input validation errors).
  - Built bookmaker odds benchmark infrastructure in `src/evaluation/benchmarks.py`: proportionally normalized implied probabilities ($q_i = \frac{1/o_i}{\sum 1/o_j}$) with overround auditing for Bet365, Pinnacle, and Betbrain Average, failing loudly on missing, zero, or negative odds.
  - Built reference baselines in `src/evaluation/baselines.py`: `uniform` ($1/3, 1/3, 1/3$), `always_home` ($0.98, 0.01, 0.01$), and strictly pre-season leak-free `expanding_class_frequency`.
  - Built walk-forward evaluation tools in `src/evaluation/walkforward.py`: `train_indices` with strict anti-leakage kickoff date assertion, `validate_predictions` table checker (`[season, match_id, model, kernel, pH, pD, pA]`), `score` with split guard enforcement (`assert_selection_allowed` preventing accidental final test scoring), and `paired_bootstrap_ci` (2,000 resamples using seed 42 from `configs/seed.yaml`).
  - Added walk-forward test suite in `tests/test_evaluation.py` (5 tests) verifying temporal cutoff assertions, validator rejection, final test protection, bootstrap confidence interval exactness on identical losses, and 100% complete dev season coverage across all 6 methods.
  - Generated `reports/baseline_report.md` evaluating all 6 methods on the exact same 1,900 development matches (`2013/14` to `2017/18`).
  - Empirical Findings:
    - Best naive baseline: Expanding Class Frequency (RPS 0.2296, Log Loss 1.0647, Brier 0.6432, Acc 45.68%).
    - Bookmaker performance: Bet365 achieved RPS 0.1931 (Acc 55.47%); Pinnacle achieved RPS 0.1929 (Acc 55.32%); Betbrain Average achieved RPS 0.1931 (Acc 55.53%).
    - Statistical significance: Bet365 outperforms Expanding Class Frequency by $+0.0364$ RPS (the $95\%$ bootstrap interval $[+0.0297, +0.0432]$ excludes zero).
    - Retail vs Sharp: Pinnacle's $+0.00021$ RPS nominal edge over Bet365 is not statistically significant ($95\%$ bootstrap CI $[-0.00005, +0.00048]$ spans 0), despite Pinnacle having lower average margins ($1.0203$ vs $1.0282$).
    - Reference: Models should improve upon Expanding Class Frequency (RPS 0.2296); bookmakers (RPS ~0.1930) serve as an external reference benchmark, not a limit.
  - Test suite expanded from 22 to 32 tests (10 new tests), all passing in 14.1s.
- Phase 4a (Model Interface & Statistical Base Models: Dixon-Coles and Elo with Ordered Logit):
  - Cleaned up unsupported target/ceiling/p-value claims in `src/evaluation/generate_report.py`, computed all report prose metrics dynamically from data, aligned `expanding_class_frequency` kernel metadata (`expanding`), and regenerated `reports/baseline_report.md`.
  - Configured editable package installation in `pyproject.toml`, pinned `scipy==1.17.1` in `requirements.txt`, and installed the package so `python -m src.<module>` runs without `PYTHONPATH`.
  - Built abstract model interface `MatchModel` and output validator `validate_predicted_probabilities` in `src/models/base.py`.
  - Built vectorized `DixonColesModel` (`src/models/dixon_coles.py`) with exact analytic gradient, centered attack constraint ($\operatorname{mean}(a) = 0$), L2 regularization (`l2_penalty = 0.1`), 0–10 scoreline grid renormalization, and bottom-3 last-training-season points fallback for unseen promoted teams.
  - Built `EloModel` (`src/models/elo.py`) processing matches in chronological `Date` groups (predicting all matches on `Date` $D$ before updating ratings from any match on `Date` $D$), with between-season regression toward the league mean, bottom-3 prior-season rating fallback for unseen clubs, and maximum-likelihood ordered-logit probability mapping ($\theta_1 < \theta_2$).
  - Tuned Elo hyperparameters strictly on pre-development seasons (`2008/09` to `2012/13`) via walk-forward RPS grid search, selecting `k_factor = 10.0`, `home_advantage = 40.0`, `season_regression = 0.2` (pre-dev mean RPS `0.194608`), saved in `configs/models.yaml`.
  - Added 5 statistical model tests in `tests/test_models_stat.py` (shape/simplex validation, 4,000-match 10-team Dixon-Coles parameter recovery with $>0.90$ attack/defence correlation, 3-season perturbation leakage tests including same-date and future-date Elo perturbation invariance, sample-weight equivalence and zeroed-season equivalence, and unseen team handling), expanding the test suite from 32 to 37 tests.
  - Executed expanding walk-forward development evaluation (`full_uniform`, `2013/14`–`2017/18`, 1,900 matches) via `python -m src.experiments.run_phase4a`, writing validated predictions to `data/predictions/dev_phase4a.parquet` and full analysis to `reports/phase4a_report.md` (total runtime 1.78s; Dixon-Coles total fit time 0.28s, Elo total fit time 1.05s):
    - **Elo + Ordered Logit (`full_uniform`)**: Pooled RPS **0.1980**, Log Loss **0.9733**, Brier **0.5771**, Accuracy **54.63%**, Macro-F1 **0.3997**. Beats `expanding_class_frequency` by $-0.03160$ RPS (95% CI $[-0.03772, -0.02516]$ excludes zero); trails Bet365 by $+0.00483$ RPS (95% CI $[+0.00256, +0.00706]$ excludes zero).
    - **Dixon-Coles (`full_uniform`)**: Pooled RPS **0.2044**, Log Loss **0.9934**, Brier **0.5913**, Accuracy **52.47%**, Macro-F1 **0.3813** (fitted $\gamma \in [0.3023, 0.3136]$, $\rho \in [-0.0576, -0.0396]$). Beats `expanding_class_frequency` overall by $-0.02516$ RPS (95% CI $[-0.03109, -0.01929]$ excludes zero); trails Bet365 by $+0.01127$ RPS (95% CI $[+0.00781, +0.01470]$ excludes zero).
    - **Plain anomaly note (`2015/16`)**: In `2015/16` (Leicester's title season), un-decayed `Dixon-Coles (full_uniform)` essentially tied `expanding_class_frequency` on RPS (`0.229075` vs `0.229084`, both `0.2291`) and had slightly worse Log Loss (`1.0953` vs `1.0900`), because weighting all matches back to `2000/01` equally with static in-season strengths penalized rapid team-strength shifts; Elo's in-season sequential updates achieved `0.2128` RPS in `2015/16`.
- Phase 4b (Machine-Learning Base Models, Elo Re-Tuning, Frozen-Elo & 5-Model Diversity Diagnostics):
  - **Step 0 (Elo Re-Tuning & Frozen-Elo Diagnostic)**:
    - Re-tuned `EloModel` on pre-development seasons (`2008/09` to `2012/13`) with wider grid `K in {4, 6, 8, 10, 14, 20}`, `home_advantage in {0, 20, 40, 60}`, `season_regression in {0.1, 0.2, 0.3}`. Selected `k_factor = 10.0` (interior), `season_regression = 0.2` (interior), and `home_advantage = 0.0` (at lower edge of `{0, 20, 40, 60}`), improving pre-dev mean RPS from `0.194608` to `0.194559`.
    - Re-ran Phase 4a experiment (`python -m src.experiments.run_phase4a`): pooled development RPS for Elo was `0.197969` (`0.1980`) under the old grid and `0.197999` (`0.1980`, $\Delta = +0.000030$) under the re-tuned grid; Dixon-Coles was unchanged at `0.204407` (`0.2044`).
    - Added Frozen-Elo diagnostic (`EloModel(freeze_in_season=True)`, ratings frozen at the start of each target season with no within-season updates): pooled dev RPS degraded from **0.1980** (normal Elo) to **0.2020** (Frozen-Elo; paired difference `+0.00401`, 95% bootstrap CI `[+0.00201, +0.00592]` excludes zero).
  - **Steps 1–3 (ML Architecture, Three Models, & Extended Pre-Dev Grid Tuning)**:
    - Pinned `scikit-learn==1.9.1` and `lightgbm==4.7.0` in `requirements.txt`.
    - Built shared ML infrastructure in `src/models/ml_utils.py` enforcing feature whitelist equality against `configs/feature_columns.yaml` at load time, explicit label encoding (`H -> 0, D -> 1, A -> 2`), zero-weight row filtering, and 5 missingness indicator flags (`isna_roll_5`, `isna_roll_10`, `isna_venue_roll_5`, `isna_ewm_5`, `isna_ewm_10`).
    - Built `LogisticRegressionModel` (`src/models/logistic_regression.py`) using the 32 `diff_*` columns (all `diff_*` except `diff_matchweek`) + 5 NaN group indicators, training-only median imputation, and training-only `StandardScaler`. Extended tuning grid `C in {0.0003, 0.001, 0.003, 0.01, 0.03}` on `2008/09`–`2012/13` (`1.02s`) selected `C = 0.001` (interior of extended grid, pre-dev mean RPS `0.196687`).
    - Built `RandomForestModel` (`src/models/random_forest.py`, 500 trees, all 100 features + 5 NaN group indicators, training-only median imputation, seed 42). Extended tuning grid `max_depth in {8, 10, 12}`, `min_samples_leaf in {40, 80, 160}`, `max_features = 'sqrt'` on `2008/09`–`2012/13` (`31.26s`) selected `max_depth = 8` (at lower edge of `{8, 10, 12}`, and upper edge of initial `{4, 6, 8}`), `min_samples_leaf = 40` (at lower edge of `{40, 80, 160}`, and upper edge of initial `{10, 20, 40}`), `max_features = 'sqrt'` (pre-dev mean RPS `0.196247`).
    - Built `LightGBMModel` (`src/models/lightgbm_model.py`, all 100 features with native NaN handling and last-training-season early stopping). Tuned `num_leaves in {4, 8, 16}`, `min_data_in_leaf in {20, 50, 100}`, `feature_fraction in {0.5, 0.8}`, `lambda_l2 in {1, 10}` on `2008/09`–`2012/13` (`143.44s`), selecting `num_leaves = 4` (lower edge), `min_data_in_leaf = 20` (lower edge), `feature_fraction = 0.5` (lower edge), `lambda_l2 = 10.0` (upper edge), with pre-dev mean RPS `0.197560`.
  - **Step 4 (ML Model Tests)**:
    - Added 7 tests in `tests/test_models_ml.py` covering all three ML models (`LogisticRegressionModel`, `RandomForestModel`, `LightGBMModel`) with 0 skipped tests: output shape/simplex, H/D/A class-order verification on both pure single-class and dominant multi-class datasets, outcome-shuffling invariance in `predict_proba`, training-only imputer/scaler invariance under target-season feature perturbation, sample-weight equivalence (`ones == None`) and zeroed-old-season equivalence for all three models, feature whitelist enforcement, and LightGBM early stopping + top-15 gain importances verification, expanding the test suite from 37 to **44 tests** (all passing, 0 skipped).
  - **Step 5 (Full 5-Model Development Run, Diagnostics, & Report)**:
    - Executed `python -m src.experiments.run_phase4b`, writing validated ML predictions to `data/predictions/dev_phase4b.parquet` (`5,700` rows across 3 ML models × 1,900 matches) and full report to `reports/phase4b_report.md` (runtime `11.27s`; 5-season fit times: Logistic Regression `0.132s`, Random Forest `4.283s`, LightGBM `3.742s` with early-stopped rounds `179, 181, 105, 62, 116`):
      - **Elo + Ordered Logit (`full_uniform`)**: Pooled RPS **0.1980**, Log Loss **0.9734**, Brier **0.5771**, Accuracy **54.58%**, Macro-F1 **0.3991**.
      - **Logistic Regression (`full_uniform`)**: Pooled RPS **0.1986**, Log Loss **0.9767**, Brier **0.5791**, Accuracy **54.11%**, Macro-F1 **0.3935** ($\Delta$ vs Elo `+0.00064`, 95% CI `[-0.00183, +0.00327]` includes zero; $\Delta$ vs Dixon-Coles `-0.00576`, 95% CI `[-0.00941, -0.00203]` excludes zero; $\Delta$ vs Bet365 `+0.00550`, 95% CI `[+0.00279, +0.00824]` excludes zero).
      - **Random Forest (`full_uniform`)**: Pooled RPS **0.1989**, Log Loss **0.9764**, Brier **0.5793**, Accuracy **54.16%**, Macro-F1 **0.3929** ($\Delta$ vs Elo `+0.00089`, 95% CI `[-0.00152, +0.00336]` includes zero; $\Delta$ vs Dixon-Coles `-0.00552`, 95% CI `[-0.00943, -0.00171]` excludes zero; $\Delta$ vs Bet365 `+0.00575`, 95% CI `[+0.00319, +0.00832]` excludes zero).
      - **LightGBM (`full_uniform`)**: Pooled RPS **0.1995**, Log Loss **0.9798**, Brier **0.5812**, Accuracy **54.47%**, Macro-F1 **0.3970** ($\Delta$ vs Elo `+0.00148`, 95% CI `[-0.00096, +0.00413]` includes zero; $\Delta$ vs Dixon-Coles `-0.00493`, 95% CI `[-0.00879, -0.00118]` excludes zero; $\Delta$ vs Bet365 `+0.00633`, 95% CI `[+0.00364, +0.00904]` excludes zero; $\Delta$ vs Logistic Regression `+0.00083`, 95% CI `[-0.00081, +0.00249]` includes zero).
      - **Dixon-Coles (`full_uniform`)**: Pooled RPS **0.2044**, Log Loss **0.9934**, Brier **0.5913**, Accuracy **52.47%**, Macro-F1 **0.3813**.
      - **5-Model Diversity & Untuned Equal-Weight Average Diagnostic**: Per-match RPS correlations are highest among the 3 ML models (`0.9668` to `0.9842`) and lowest between Dixon-Coles and the ML models (`0.7914` to `0.8168`), with mean absolute $P(\text{Home})$ differences of `0.0867`–`0.0893` between Dixon-Coles and the ML models and `0.0587`–`0.0611` between Elo and the ML models. An untuned equal-weight average (`1/5` each) achieves pooled RPS **0.1973** (`0.197282`), Log Loss **0.9714**, Brier **0.5759** ($\Delta$ vs best single model Elo = `-0.00072`, 95% CI `[-0.00236, +0.00095]`, includes zero).
      - **Sanity Bounds Check**: All five base models scored inside `[0.190, 0.2296]` RPS (`0.1980` to `0.2044`).
