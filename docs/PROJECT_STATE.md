# Project State & Living Memory

## Goal
Probabilistic EPL win/draw/loss prediction (`[pH, pD, pA]`). Claim: (a) how fast a frozen model decays as the gap from its training data grows, and (b) which window/kernel setups generalise best.

## Locked decisions & invariants
- Protocol: walk-forward (rolling and expanding); every feature/weight for a match on date $D$ uses only matches with `Date < D`.
- Recency: features plus 8 sample-weight kernels (`full_uniform`, `rect_3`, `rect_5`, `rect_10`, `exp_h0.5`, `exp_h1`, `exp_h2`, `exp_h4`). Elo is tuned through its K-factor, with no kernel (`kernel='none'`).
- Base models: Dixon-Coles, Elo with ordered logit, multinomial logistic regression, Random Forest, LightGBM.
- Combiner ladder: simple average, weighted vote, stacking. All reported.
- Calibration: temperature scaling on the final output, fitted on a fold separate from the one used for ensemble weights.
- Confidence: base-model disagreement plus entropy.
- Inputs: results plus team-level shot statistics (`matches_core.parquet`). No player-level features. Join on `match_id`.
- Odds: external benchmark only (`odds.parquet`), never model features.
- Season forecasting: stretch goal.
- Metrics: RPS (primary), log loss, Brier, accuracy, macro-F1.
- Randomness: all seeds read from `configs/seed.yaml` (`seed: 42`).
- Hardware: one M1 Pro 16 GB, no cloud GPU.

## Splits
- Pre-development tuning: `2008/09` to `2012/13` (5 seasons, 1,900 matches; trains on earlier seasons back to `2000/01`).
- Development (`DEV_SEASONS`): `2013/14` to `2017/18` (5 seasons, 1,900 matches).
- Final test (`FINAL_TEST_SEASONS`): `2018/19` to `2025/26` (8 seasons, 3,040 matches), guarded by `assert_selection_allowed` and touched once at the end.

## Verified data facts (phase 1)
- 26 seasons `2000/01` to `2025/26`, 380 matches each, 9,880 rows, 46 canonical clubs (`configs/team_names.yaml`).
- Core fields and shots (`HS, AS, HST, AST`) have 0 nulls.
- Bet365 odds: absent `2000/01`–`2001/02`, 100% populated `2002/03`–`2025/26`.
- Pinnacle: 100% for `2012/13`–`2024/25`, only 210 of 380 matches in `2025/26`.
- Market average and closing odds (`Avg*, AvgC*, MaxC*`): `2019/20` onward. Betbrain average/max (`Bb*`): `2005/06`–`2018/19`.
- Raw quirks handled: `latin-1` encoding in `0405.csv`, trailing commas in `0304.csv` and `0405.csv`, 1 empty row in `1415.csv`, mixed date formats.

## Benchmark rule
Bet365 pre-match odds are the primary benchmark (complete for every dev and test season). Pinnacle is secondary for `2018/19`–`2024/25`. Market average and closing odds are an extra reference for `2019/20` onward. Remove bookmaker margin by proportional normalisation ($q_i = (1/o_i)/\sum_j(1/o_j)$).

## Files and schemas

### Data Files (`data/`)
- **`data/raw/*.csv`**: 26 unedited season CSVs (`0001.csv`–`2526.csv`, 380 rows each, 45–132 cols).
- **`data/interim/matches.parquet`**: Master cleaned match table (9,880 rows × 195 cols: 12 core + 183 odds across 18 families: Market Max/Avg 30, Betfair 26, Betbrain 18, Bet365 15, Pinnacle 14, VC Bet 12, Ladbrokes 9, Gamebookers 8, 1xBet 6, BetMGM 6, Bwin 6, Colossus 6, Interwetten 6, Sportingbet 6, William Hill 6, Blue Square 3, Stan James 3, Stanleybet 3; see `reports/schema.md`).
- **`data/interim/matches_core.parquet`**: Core fixture and shot results isolated from odds (9,880 rows × 12 cols: `match_id`, `season`, `Date`, `HomeTeam`, `AwayTeam`, `FTHG`, `FTAG`, `FTR`, `HS`, `AS`, `HST`, `AST`).
- **`data/interim/odds.parquet`**: Isolated bookmaker odds benchmark table (9,880 rows × 184 cols: `match_id` + 183 float64 odds cols).
- **`data/processed/features.parquet`**: Pre-kickoff feature matrix with >200-day hiatus reset rule (9,880 rows × 106 cols: 6 metadata/label `match_id, season, Date, HomeTeam, AwayTeam, FTR` + 100 float64 features: Rolling 5 all-venue 21, Rolling 10 all-venue 21, Venue Rolling 5 21, EWM half-life 5 & 10 18, Rest days capped at 14 + `>14d` flags 6, Cold-start `n_prior_matches` & `matches_since_reset` 6, `is_promoted` 3, Matchweek 4; see `configs/feature_columns.yaml`).
- **`data/predictions/dev_phase4a.parquet`**: Phase 4a statistical model dev predictions (`dixon_coles`, `elo` with `full_uniform`; 3,800 rows × 7 cols: `[season, match_id, model, kernel, pH, pD, pA]`).
- **`data/predictions/dev_phase4b.parquet`**: Phase 4b ML model dev predictions (`logistic_regression`, `random_forest`, `lightgbm` with `full_uniform`; 5,700 rows × 7 cols: `[season, match_id, model, kernel, pH, pD, pA]`).
- **`data/predictions/dev_phase5a.parquet`**: Phase 5a recency experiment dev predictions (4 models × 8 kernels + `elo` with `kernel='none'`; 62,700 rows × 7 cols: `[season, match_id, model, kernel, pH, pD, pA]`).
- **`data/predictions/dev_phase5b_decay.parquet`**: Phase 5b multi-season frozen-model decay predictions across cutoffs `2012/13`–`2016/17` and horizons $h=1..5$ (6 model-kernel series × 15 cutoff-target pairs × 380 matches = 34,200 rows × 9 cols: `[season, match_id, model, kernel, cutoff_season, horizon, pH, pD, pA]`).

### Source Code Modules (`src/`)
- **`src/config/splits.py`**: `DEV_SEASONS`, `FINAL_TEST_SEASONS`, `assert_selection_allowed(seasons)`.
- **`src/data/download.py`**: `download_season(season_code, raw_dir, force)`, `download_all_seasons(raw_dir, force)`.
- **`src/data/ingest.py`**: `slugify(text)`, `season_code_to_label(season_code)`, `load_team_mapping(config_path)`, `parse_date(date_str, file_name, line_num)`, `read_raw_csv_lines(file_path)`, `ingest_season(file_path, team_mapping)`, `ingest_all_matches(raw_dir, config_path, output_path)`, `get_team_appearances(raw_dir, config_path)`.
- **`src/data/validate.py`**: `generate_validation_report(parquet_path, config_path)`.
- **`src/data/generate_schema_report.py`**: `get_family(col)`.
- **`src/features/build.py`**: `get_feature_column_names()`, `compute_match_features(match_row, prior_matches, known_seasons=None)`, `build_features(matches_df)`, `save_features(features_df, output_path, config_path)`.
- **`src/features/generate_report.py`**: `generate_report()`.
- **`src/evaluation/metrics.py`**: `validate_predictions_and_labels(P, y)`, `log_loss(P, y, per_match=False)`, `brier_score(P, y, per_match=False)`, `ranked_probability_score(P, y, per_match=False)` (`rps`), `accuracy(P, y, per_match=False)`, `macro_f1(P, y)`, `evaluate_predictions(P, y)`.
- **`src/evaluation/benchmarks.py`**: `load_benchmark_data(odds_path, core_path)`, `compute_implied_probabilities(odds_arr)`, `get_bookmaker_benchmark(bookmaker, seasons, df)`, `compute_overround_report(df, seasons)`.
- **`src/evaluation/baselines.py`**: `predict_uniform(matches_df)`, `predict_always_home(matches_df)`, `predict_expanding_class_frequency(target_matches_df, history_matches_df)`.
- **`src/evaluation/walkforward.py`**: `load_seed(seed_path)`, `train_indices(df, target_season, window_seasons=None)`, `validate_predictions(predictions_df, matches_core=None)`, `score(predictions, labels=None, seasons=None, per_season=False)`, `paired_bootstrap_ci(loss_a, loss_b, n_boot=2000, seed=None)`.
- **`src/evaluation/generate_report.py`**: `generate_baseline_report()`.
- **`src/kernels.py`**: `KERNEL_NAMES`, `RECT_WINDOWS`, `EXP_HALF_LIVES`, `compute_age_years(match_dates, first_target_date)`, `exponential_weights_from_age(age_years, half_life)`, `compute_kernel_weights(train_df, target_season, kernel, full_df=None, first_target_date=None)`, `effective_sample_size(weights)`, `apply_selection_rule(rps_by_model_kernel, rule_path)`.
- **`src/models/base.py`**: `validate_predicted_probabilities(probs, n_expected=None)`, `MatchModel` (`fit`, `predict_proba`).
- **`src/models/dixon_coles.py`**: `DixonColesModel(l2_penalty=0.1, max_goals=10, max_iter=500)` (`fit`, `predict_proba`).
- **`src/models/elo.py`**: `load_elo_config(config_path)`, `EloModel(k_factor=None, home_advantage=None, season_regression=None, initial_rating=1500.0, freeze_in_season=False, config_path=...)` (`fit`, `predict_proba`), `tune_elo_hyperparameters(matches_core, tune_seasons, k_grid, home_adv_grid, regression_grid, config_path)`.
- **`src/models/ml_utils.py`**: `load_project_seed(seed_path)`, `load_feature_whitelist(config_path)`, `get_logreg_feature_columns(whitelist, config_path)`, `load_and_validate_features_table(features_path, config_path, features_df=None)`, `resolve_match_features(matches, selected_cols, features_table, whitelist)`, `encode_labels(ftr_series)`, `filter_positive_weights(train_matches, sample_weight)`, `get_nan_group_columns(feature_cols, group_name)`, `compute_nan_group_indicators(X_df, feature_cols)`, `map_classifier_probabilities(clf, X, single_class=None)`.
- **`src/models/logistic_regression.py`**: `load_logreg_config(config_path)`, `LogisticRegressionModel(C=None, max_iter=1000, ...)` (`fit`, `predict_proba`, `get_top_standardized_coefficients`), `tune_logreg_hyperparameters(matches_core, tune_seasons, c_grid, config_path)`.
- **`src/models/random_forest.py`**: `load_rf_config(config_path)`, `RandomForestModel(n_estimators=500, max_depth=None, min_samples_leaf=None, max_features=None, ...)` (`fit`, `predict_proba`), `tune_rf_hyperparameters(matches_core, tune_seasons, max_depth_grid, min_samples_leaf_grid, max_features_grid, config_path)`.
- **`src/models/lightgbm_model.py`**: `LIGHTGBM_AVAILABLE`, `LIGHTGBM_IMPORT_ERROR`, `ensure_lightgbm_available()`, `load_lgbm_config(config_path)`, `LightGBMModel(num_leaves=None, min_data_in_leaf=None, feature_fraction=None, lambda_l2=None, ...)` (`fit`, `predict_proba`, `get_top_gain_importances`), `tune_lgbm_hyperparameters(matches_core, tune_seasons, num_leaves_grid, min_data_in_leaf_grid, feature_fraction_grid, lambda_l2_grid, config_path)`.
- **`src/experiments/run_phase4a.py`**: `run_phase4a(core_path, predictions_path, report_path, models_config_path)`.
- **`src/experiments/run_phase4b.py`**: `run_phase4b(core_path, phase4a_preds_path, phase4b_preds_path, report_path, models_config_path)`.
- **`src/experiments/run_phase5a.py`**: `tune_all_model_kernels(matches_core, features_df, tune_seasons, config_path, n_jobs)`, `run_phase5a(core_path, features_path, models_config_path, selection_rule_path, chosen_kernels_path, predictions_path, report_path, force_retune)`, `retune_dixon_coles_and_update_phase5a(core_path, models_config_path, selection_rule_path, chosen_kernels_path, predictions_path, report_path, n_jobs)`.
- **`src/experiments/run_phase5b.py`**: `get_valid_cutoff_target_pairs(cutoff_seasons, dev_seasons)`, `validate_decay_predictions(predictions_df, matches_core, core_path)`, `get_cutoff_training_data(matches_core, cutoff_season, kernel)`, `fit_frozen_model_at_cutoff(model_name, kernel, train_df, sample_weight, models_cfg, features_df, models_config_path)`, `run_phase5b(core_path, features_path, models_config_path, selection_rule_path, chosen_kernels_path, phase5a_preds_path, phase4a_preds_path, decay_preds_path, report_path)`.

### Configurations (`configs/`), Reports (`reports/`), Tests (`tests/`) & Root Docs
- **`configs/team_names.yaml`**: Maps raw club name variants across 26 seasons to 46 canonical club names.
- **`configs/feature_columns.yaml`**: Ordered whitelist of the 100 pre-kickoff features (`n_features: 100`).
- **`configs/seed.yaml`**: Global random seed (`seed: 42`).
- **`configs/models.yaml`**: Pre-development (`2008/09`–`2012/13`) tuned hyperparameters for `elo` (`K=10.0, H=0.0, reg=0.2`, mean RPS `0.194559`), plus default and per-kernel (`by_kernel` across all 8 kernels) tuned hyperparameters for `dixon_coles` (extended grid `{0.3, 1.0, 3.0, 10.0}`), `logistic_regression`, `random_forest`, and `lightgbm`, and `kernel_tuning_notes` (recording `rect_10` partial windows on `2008/09` [8/10 seasons] and `2009/10` [9/10 seasons]).
- **`configs/selection_rule.yaml`**: Pre-registered kernel selection rule committed prior to Phase 5a (`ci_upper < 0.0` vs `full_uniform` on 1,900 dev matches, tie-broken by lowest pooled dev RPS, fallback `full_uniform`).
- **`configs/chosen_kernels.yaml`**: Programmatic output of `apply_selection_rule`: `dixon_coles -> exp_h1` (`0.200005`), `logistic_regression -> full_uniform` (`0.198642`), `random_forest -> full_uniform` (`0.198888`), `lightgbm -> full_uniform` (`0.199474`), plus `elo -> none` (`0.197999`).
- **`reports/`**: `data_quality.md`, `schema.md`, `feature_report.md`, `baseline_report.md`, `phase4a_report.md`, `phase4b_report.md`, `phase5a_report.md`, `phase5b_report.md`.
- **`tests/`**: `test_data_quality.py`, `test_splits.py`, `test_schema.py`, `test_leakage.py`, `test_metrics.py`, `test_evaluation.py`, `test_models_stat.py`, `test_models_ml.py`, `test_kernels.py`, `test_decay.py` (52 tests total).
- **`README.md`**: Setup, 3-line data/split rules, full phase reproduction commands, and test execution command.

## Open questions
- Decisions closed: (1) data starts at `2000/01`, confirmed by the team; (2) the combiner is a ladder of simple average, weighted vote and stacking, all reported; (3) JEV is not part of the project, because its meaning is unknown, and confidence is measured by base-model disagreement plus entropy.

## Known pitfalls & technical debt
- `2020/21` (no crowds) and `2019/20` (COVID interruption) are drift stress seasons.
- Promoted and returning clubs (>200-day hiatus reset) have cold-start NaN tails; Phase 4b/5a ML models handle these via training-window-only median imputation plus 5 NaN pattern group indicator flags (`isna_roll_5, isna_roll_10, isna_venue_roll_5, isna_ewm_5, isna_ewm_10`) or LightGBM native NaN handling.
- Draw is the hardest class; macro-F1 is naturally lower on models that rarely predict draw.
- Odds columns are 183 of 195 columns in `matches.parquet` and must remain quarantined in `odds.parquet`.
- At final evaluation, benchmarks with partial coverage (Pinnacle `2025/26` covers 210 of 380 matches) must be compared on the intersection of matches that every method covers.
- Known technical debt: `src/features/build.py` duplicates per-team feature logic between `compute_match_features` and `build_features` (guarded against drift by `test_truncation_invariance`).

## Phase log
- **Phase 1 (Ingestion, Split Guards, & Schema Audit)**: Ingested 26 seasons (`2000/01`–`2025/26`, 9,880 matches, 46 clubs, 0 core nulls) into `data/interim/matches.parquet` and audited all 183 odds columns across 18 bookmaker families. Added split guard `assert_selection_allowed` in `src/config/splits.py` and 16 unit tests across `test_data_quality.py`, `test_splits.py`, and `test_schema.py` (16/16 passing). Details: `reports/data_quality.md` and `reports/schema.md`.
- **Phase 2 (Feature Engineering & Leakage Verification)**: Partitioned `matches_core.parquet` (12 cols) from `odds.parquet` (184 cols) and built 100 strict pre-kickoff features ($Date < D$) in `src/features/build.py` (`data/processed/features.parquet`), including the 200-day hiatus reset rule (49 return instances across 23 seasons; max gap 8,134 days for Ipswich Town). `diff_roll_pts_10` correlates $+0.3468$ with goal difference ($+0.3528$ pre-reset). Added 6 leakage/reset tests in `tests/test_leakage.py` (22/22 passing). Details: `reports/feature_report.md`.
- **Phase 3 (Evaluation Harness, Baselines, & Bookmaker Benchmarks)**: Built metrics (`log_loss, brier_score, rps, accuracy, macro_f1`), bookmaker implied probabilities, naive baselines (`uniform, expanding_class_frequency, always_home`), and walk-forward helpers (`train_indices, validate_predictions, score, paired_bootstrap_ci`). On the 1,900 dev matches (`2013/14`–`2017/18`), `expanding_class_frequency` achieved RPS `0.2296` (`uniform` `0.2373`, `always_home` `0.4082`), while `Bet365` (`0.1931`, mean overround `1.0282`), `Pinnacle` (`0.1929`, overround `1.0203`), and `Betbrain_Avg` (`0.1931`, overround `1.0480`) outperformed `expanding_class_frequency` by $+0.03643$ RPS (95% CI $[+0.02971, +0.04323]$ excludes zero; `Bet365 - Pinnacle` $+0.00021$, 95% CI $[-0.00005, +0.00048]$ includes zero). Added 10 tests in `test_metrics.py` and `test_evaluation.py` (32/32 passing). Details: `reports/baseline_report.md`.
- **Phase 4a (Model Interface & Statistical Base Models)**: Made project editable-installable (`pyproject.toml`, `scipy==1.17.1`) and implemented `MatchModel`, vectorized `DixonColesModel` (analytic gradient, $\operatorname{mean}(a)=0$, L2 penalty, bottom-3 points fallback), and date-grouped `EloModel` (ordered logit, between-season regression, bottom-3 rating fallback). On `DEV_SEASONS` (`full_uniform`), `Elo` achieved pooled RPS `0.1980` (Log Loss `0.9733`, Brier `0.5771`, Acc `54.63%`) and `Dixon-Coles` achieved `0.2044` (Log Loss `0.9934`, Brier `0.5913`, Acc `52.47%`, tying `expanding_class_frequency` at `0.2291` in `2015/16`). Added 5 tests in `tests/test_models_stat.py` (37/37 passing). Details: `reports/phase4a_report.md`.
- **Phase 4b/4c (Machine-Learning Base Models & Diagnostics)**: Re-tuned `Elo` on wider pre-dev grid (`K=10.0, H=0.0, reg=0.2`, dev RPS `0.1980` vs Frozen-Elo diagnostic `0.2020`, $\Delta = +0.00401$, 95% CI $[+0.00201, +0.00592]$) and implemented `LogisticRegressionModel` (32 `diff_*` cols + 5 NaN flags, `C=0.001`, dev RPS `0.1986`, Log Loss `0.9767`), `RandomForestModel` (500 trees, 100 features + 5 NaN flags, `depth=8, leaf=40, mf=sqrt`, dev RPS `0.1989`, Log Loss `0.9764`), and `LightGBMModel` (100 features, native NaN, last-season early stopping, `leaves=4, min_leaf=20, ff=0.5, l2=10.0`, dev RPS `0.1995`, Log Loss `0.9798`). Untuned 5-model equal-weight average diagnostic achieved RPS `0.1973` ($\Delta$ vs Elo `-0.00072`, 95% CI $[-0.00236, +0.00095]$). Added 7 tests in `tests/test_models_ml.py` (44/44 passing, 0 skipped). Details: `reports/phase4b_report.md`.
- **Phase 5a (Recency & Sample-Weight Kernels Experiment)**: Pre-registered kernel selection rule in `configs/selection_rule.yaml` (committed as `6eaecb1` prior to experiments), implemented 8 kernels (`full_uniform, rect_3, rect_5, rect_10, exp_h0.5, exp_h1, exp_h2, exp_h4`) and Kish's ESS in `src/kernels.py`, tuned per-kernel hyperparameters on `2008/09`–`2012/13` (`configs/models.yaml`), and evaluated all 32 `(model, kernel)` pairs + `Elo` on `DEV_SEASONS` (`data/predictions/dev_phase5a.parquet`, 62,700 rows). For `Dixon-Coles`, non-default kernels had 95% bootstrap CIs strictly below zero vs `full_uniform`, selecting **`exp_h1`** (pooled dev RPS **`0.2000`**, $\Delta = -0.00415$ after Step 0 L2 extension, 95% CI $[-0.00683, -0.00140]$); for `Logistic Regression` (`0.1986`), `Random Forest` (`0.1989`), and `LightGBM` (`0.1995`, best pooled `rect_10` at `0.1989` with 95% CI $[-0.00154, +0.00055]$ spanning zero), no non-default kernel had a 95% CI strictly below zero so all three retained **`full_uniform`** (`configs/chosen_kernels.yaml`). Minimum detectable RPS difference on 1,900 dev matches is ~`0.0013`–`0.0015` RPS (median CI half-width `0.00130`, mean `0.00146`, range `0.00041`–`0.00346`). Added 4 tests in `tests/test_kernels.py` (48/48 passing, 0 skipped). Details: `reports/phase5a_report.md`.
- **Phase 5b (Model Staleness & Multi-Season Decay Experiment)**: Extended Dixon-Coles `l2_penalty` grid once to `{0.3, 1.0, 3.0, 10.0}` (`exp_h1=1.0` and `exp_h2=3.0` interior; `full_uniform, rect_3, rect_5, rect_10, exp_h4=10.0` upper edge; `exp_h0.5=0.3` lower edge; `exp_h1` remained chosen at `0.200005` dev RPS vs `full_uniform` `0.204151`), and evaluated frozen models trained once at cutoffs $c \in \{\text{2012/13}..\text{2016/17}\}$ across horizons $h = 1..5$ (`5, 4, 3, 2, 1` pairs; `data/predictions/dev_phase5b_decay.parquet`, 34,200 rows). Static team-strength models exhibit interval-supported staleness cost (`Frozen minus Retrained` RPS > 0 with 95% CI excluding zero for `Dixon-Coles full_uniform` at $h=2..5$ [`+0.00171` to `+0.00452`] and `Dixon-Coles exp_h1` at $h=2$ [`+0.00288`, CI $[+0.00055, +0.00520]$], and for `Frozen Elo` vs in-season-updating `Elo` at $h=1..3$ [`+0.00401` to `+0.00460`]), whereas feature-based ML models (`Logistic Regression`, `Random Forest`, `LightGBM`) receiving fresh pre-kickoff features show no positive parameter decay across $h=2..5$ (0/4 CIs exclude zero for LR and RF; differences are noise). Added `README.md` and 4 tests in `tests/test_decay.py` (52/52 passing, 0 skipped). Details: `reports/phase5b_report.md`.
