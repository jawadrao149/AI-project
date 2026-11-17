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
  - **Core Schema (12 columns, 0 nulls):** `match_id` (string), `season` (string), `Date` (datetime64[ns]), `HomeTeam` (string), `AwayTeam` (string), `FTHG` (int64), `FTAG` (int64), `FTR` (string), `HS` (float64), `AS` (float64), `HST` (float64), `AST` (float64).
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

---

### Configurations (`configs/`)

- **`configs/team_names.yaml`**: Canonical club name normalization registry.
  - **Purpose:** Maps each raw string variant across all 26 raw CSVs to its single canonical club identifier (46 canonical clubs). Prevents entity fragmentation and ensures 1-to-1 consistency.

---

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
- Project memory & split guards: added `AGENTS.md`, `src/config/splits.py` (`DEV_SEASONS` 2013/14–2017/18, `FINAL_TEST_SEASONS` 2018/19–2025/26), `docs/PROJECT_STATE.md`, and 5 anti-leakage selection tests in `tests/test_splits.py` (all passed).
- Memory & schema audit update: verified and documented all 183 odds columns partitioned across 18 families (sum: 183, 0 unassigned); generated full schema reference in `reports/schema.md`; added `tests/test_schema.py` expanding test suite to 16/16 passed; feature file location: none created yet (target will be `data/processed/features.parquet`); number of features: 0 (feature engineering deferred per instructions); leakage tests: split-level selection guard tests in `tests/test_splits.py` passed 5/5; surprises: none.
