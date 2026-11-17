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

### Data Directory (`data/`)
- `data/raw/`: 26 original, unedited CSV files from football-data.co.uk (`0001.csv` through `2526.csv`). Each corresponds to an EPL season with raw match statistics and available odds lines.
- `data/interim/matches.parquet`: 9,880 rows × 195 columns. Cleaned and standardized match history from 2000/01 through 2025/26.
  - **Core Schema (12 columns, 0 nulls):**
    - `match_id` (`string`): Deterministic identifier (`EPL_{season_code}_{YYYYMMDD}_{Home}_{Away}`).
    - `season` (`string`): Formatted season label (`2013/14`).
    - `Date` (`datetime64[ns]`): Kickoff date.
    - `HomeTeam` (`string`): Canonical home team name from `configs/team_names.yaml`.
    - `AwayTeam` (`string`): Canonical away team name from `configs/team_names.yaml`.
    - `FTHG` (`int64`): Full-time home goals.
    - `FTAG` (`int64`): Full-time away goals.
    - `FTR` (`string`): Full-time result (`H`, `D`, `A`).
    - `HS` (`float64`): Home shots.
    - `AS` (`float64`): Away shots.
    - `HST` (`float64`): Home shots on target.
    - `AST` (`float64`): Away shots on target.
  - **Bookmaker Odds (183 columns, `float64`):**
    - Opening and closing 1X2 odds, over/under, and Asian handicaps from Bet365 (`B365*`), Pinnacle (`PS*`), Betbrain (`Bb*`), Market Max/Avg (`Max*`, `Avg*`), William Hill (`WH*`), Ladbrokes (`LB*`), etc. Missing values represented as `NaN`.
- `data/processed/`: Target directory for feature engineering matrices and training tables (to be populated in subsequent phases).

### Source Code (`src/`)
- `src/__init__.py`: Package root marker.
- `src/config/__init__.py`: Configuration package marker.
- `src/config/splits.py`: Split configuration and data leakage prevention.
  - Exports `DEV_SEASONS` (`2013/14` to `2017/18`, 5 seasons) and `FINAL_TEST_SEASONS` (`2018/19` to `2025/26`, 8 seasons).
  - Implements `assert_selection_allowed(seasons)` to guard against data leakage during hyperparameter selection and model tuning unless `ALLOW_FINAL_TEST=1` is set.
- `src/data/__init__.py`: Data processing package marker.
- `src/data/download.py`: Downloader module fetching raw EPL season CSV files from football-data.co.uk into `data/raw/`.
- `src/data/ingest.py`: Core ingestion pipeline. Handles encoding detection/fallback, trimming trailing commas, dropping empty rows, date normalization, team canonical mapping, match ID assignment, sorting, and Parquet serialization.
- `src/data/validate.py`: Validation module printing a structured data quality audit report to stdout.

### Configurations & Documentation
- `AGENTS.md`: Repository instructions and constraints for autonomous agents.
- `configs/team_names.yaml`: Mapping of all 46 raw team names from CSV files to canonical names.
- `docs/PROJECT_STATE.md`: Living repository memory, locked decisions, and data facts.
- `reports/data_quality.md`: Detailed Phase 1 data audit report.
- `pyproject.toml`: Pytest configuration setting root `pythonpath`.
- `requirements.txt`: Pinned environment dependencies.
- `tests/test_data_quality.py`: Pytest suite (8 tests) for data integrity.
- `tests/test_splits.py`: Pytest suite (5 tests) for split disjointness and selection guard.

## Open questions
- Confirm the data start year (2000/01) with the team.
- Meaning and role of "JEV" (unknown).
- Final combiner: soft voting or learned meta-model (the ladder tests both).

## Known pitfalls
- 2020/21 (no crowds) and 2019/20 (COVID interruption) are drift stress seasons.
- Promoted teams have no recent history (cold start).
- Draw is the hardest class; macro-F1 will be low for it.
- Odds columns are 183 of 195 columns, so there is a leakage risk if they are not separated.

## Phase log
- Phase 1: ingestion and validation, 8/8 tests pass.
- Project memory setup: added AGENTS.md, src/config/splits.py, docs/PROJECT_STATE.md, and test_splits.py (13/13 tests pass).
