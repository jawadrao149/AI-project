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

#### Processed / Interim Parquet
- **`data/interim/matches.parquet`**: Master standardized tabular match dataset.
  - **Purpose:** Consolidated, cleaned, and sorted history of all completed Premier League matches from 2000/01 to 2025/26.
  - **Row Count:** 9,880 rows (exactly 380 matches × 26 seasons).
  - **Column Count:** 195 columns.
  - **Core Schema (12 columns, 0 nulls):**
    - `match_id` (`string`): Deterministic identifier (`EPL_{season_code}_{YYYYMMDD}_{Home}_{Away}`).
    - `season` (`string`): Human-readable season label (`2000/01` to `2025/26`).
    - `Date` (`datetime64[ns]`): Match date.
    - `HomeTeam` (`string`): Canonical home club name (from `configs/team_names.yaml`).
    - `AwayTeam` (`string`): Canonical away club name (from `configs/team_names.yaml`).
    - `FTHG` (`int64`): Full-time home goals.
    - `FTAG` (`int64`): Full-time away goals.
    - `FTR` (`string`): Full-time match outcome (`H`, `D`, `A`).
    - `HS` (`float64`): Home shots.
    - `AS` (`float64`): Away shots.
    - `HST` (`float64`): Home shots on target.
    - `AST` (`float64`): Away shots on target.
  - **Bookmaker Odds Columns (183 columns, `float64`, grouped by family):**
    - *Market Max & Average (30 columns):* `AvgH`, `AvgD`, `AvgA`, `MaxH`, `MaxD`, `MaxA`, `Avg>2.5`, `Avg<2.5`, `Max>2.5`, `Max<2.5`, `AvgAHH`, `AvgAHA`, `MaxAHH`, `MaxAHA`, `AHh`, and closing lines: `AvgCH`, `AvgCD`, `AvgCA`, `MaxCH`, `MaxCD`, `MaxCA`, `AvgC>2.5`, `AvgC<2.5`, `MaxC>2.5`, `MaxC<2.5`, `AvgCAHH`, `AvgCAHA`, `MaxCAHH`, `MaxCAHA`, `AHCh`.
    - *Bet365 (15 columns):* 1X2 opening (`B365H`, `B365D`, `B365A`), totals (`B365>2.5`, `B365<2.5`), Asian handicap (`B365AH`, `B365AHH`, `B365AHA`), and closing lines (`B365CH`, `B365CD`, `B365CA`, `B365C>2.5`, `B365C<2.5`, `B365CAHH`, `B365CAHA`).
    - *Pinnacle (14 columns):* 1X2 opening (`PSH`, `PSD`, `PSA`), closing 1X2 (`PSCH`, `PSCD`, `PSCA`), totals (`P>2.5`, `P<2.5`, `PC>2.5`, `PC<2.5`), and Asian handicap (`PAHH`, `PAHA`, `PCAHH`, `PCAHA`).
    - *Betbrain (18 columns):* Consensus average/max 1X2 (`BbAvH`, `BbMxH`, `BbAvD`, `BbMxD`, `BbAvA`, `BbMxA`), totals (`BbAv>2.5`, `BbMx>2.5`, `BbAv<2.5`, `BbMx<2.5`), handicaps (`BbAvAHH`, `BbMxAHH`, `BbAvAHA`, `BbMxAHA`, `BbAH`, `BbAHh`), and bookmaker counts (`Bb1X2`, `BbOU`).
    - *Betfair (26 columns):* Exchange and sportsbook fixed odds opening/closing lines (`BFH`, `BFD`, `BFA`, `BFCH`, `BFCD`, `BFCA`, `BFDH`, `BFDD`, `BFDA`, `BFDCH`, `BFDCD`, `BFDCA`, `BFEH`, `BFED`, `BFEA`, `BFECH`, `BFECD`, `BFECA`, `BFE>2.5`, `BFE<2.5`, `BFEC>2.5`, `BFEC<2.5`, `BFEAHH`, `BFEAHA`, `BFECAHH`, `BFECAHA`).
    - *VC Bet / BetVictor (12 columns):* 1X2 opening and closing (`VCH`, `VCD`, `VCA`, `VCCH`, `VCCD`, `VCCA`, `BVH`, `BVD`, `BVA`, `BVCH`, `BVCD`, `BVCA`).
    - *Ladbrokes (9 columns):* 1X2 opening and closing (`LBH`, `LBD`, `LBA`, `LBCH`, `LBCD`, `LBCA`) and Asian handicap (`LBAH`, `LBAHH`, `LBAHA`).
    - *Gamebookers (8 columns):* 1X2 opening (`GBH`, `GBD`, `GBA`), totals (`GB>2.5`, `GB<2.5`), and Asian handicap (`GBAH`, `GBAHH`, `GBAHA`).
    - *William Hill (6 columns):* 1X2 opening and closing (`WHH`, `WHD`, `WHA`, `WHCH`, `WHCD`, `WHCA`).
    - *Bwin (6 columns):* 1X2 opening and closing (`BWH`, `BWD`, `BWA`, `BWCH`, `BWCD`, `BWCA`).
    - *Interwetten (6 columns):* 1X2 opening and closing (`IWH`, `IWD`, `IWA`, `IWCH`, `IWCD`, `IWCA`).
    - *1xBet (6 columns):* 1X2 opening and closing (`1XBH`, `1XBD`, `1XBA`, `1XBCH`, `1XBCD`, `1XBCA`).
    - *BetMGM (6 columns):* 1X2 opening and closing (`BMGMH`, `BMGMD`, `BMGMA`, `BMGMCH`, `BMGMCD`, `BMGMCA`).
    - *Colossus (6 columns):* 1X2 opening and closing (`CLH`, `CLD`, `CLA`, `CLCH`, `CLCD`, `CLCA`).
    - *Sportingbet & Sporting Odds (6 columns):* 1X2 opening (`SBH`, `SBD`, `SBA`, `SOH`, `SOD`, `SOA`).
    - *Stan James (3 columns):* 1X2 opening (`SJH`, `SJD`, `SJA`).
    - *Stanleybet (3 columns):* 1X2 opening (`SYH`, `SYD`, `SYA`).
    - *Blue Square (3 columns):* 1X2 opening (`BSH`, `BSD`, `BSA`).

#### Raw CSV Files (`data/raw/`)
Each file contains 380 match rows saved directly from football-data.co.uk:
- `data/raw/0001.csv` (2000/01): 380 rows, 45 columns (Div, Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR, HTHG, HTAG, HTR, Attendance, Referee, shots, corners, cards, booking points, and odds: GB, IW, LB, SB, WH).
- `data/raw/0102.csv` (2001/02): 380 rows, 48 columns (adds Stanleybet odds).
- `data/raw/0203.csv` (2002/03): 380 rows, 53 columns (introduces Bet365, VC Bet).
- `data/raw/0304.csv` (2003/04): 380 rows, 57 columns in header (introduces Over/Under and Asian Handicap odds).
- `data/raw/0405.csv` (2004/05): 380 rows, 57 columns in header (encoded in latin-1).
- `data/raw/0506.csv` (2005/06): 380 rows, 68 columns (introduces Betbrain average and maximum columns).
- `data/raw/0607.csv` to `data/raw/1112.csv` (2006/07–2011/12): 380 rows each, 68–71 columns.
- `data/raw/1213.csv` to `data/raw/1415.csv` (2012/13–2014/15): 380 rows each, 68–74 columns (introduces Pinnacle sports lines).
- `data/raw/1516.csv` to `data/raw/1819.csv` (2015/16–2018/19): 380 rows each, 62–65 columns.
- `data/raw/1920.csv` to `data/raw/2324.csv` (2019/20–2023/24): 380 rows each, 106 columns (introduces modern Market Max/Avg and Closing odds).
- `data/raw/2425.csv` (2024/25): 380 rows, 120 columns (expanded bookmaker market depth).
- `data/raw/2526.csv` (2025/26): 380 rows, 132 columns (expanded exchange and handicap coverage).

---

### Source Code Modules (`src/`)

- **`src/__init__.py`**: Root package marker for source distribution.
- **`src/config/__init__.py`**: Subpackage marker for configuration modules.
- **`src/config/splits.py`**: Dataset split definitions and anti-leakage selection guards.
  - `assert_selection_allowed(seasons)`: Validates that input seasons do not intersect `FINAL_TEST_SEASONS` during development/tuning, unless overridden by `ALLOW_FINAL_TEST=1`.
- **`src/data/__init__.py`**: Subpackage marker for data pipelines.
- **`src/data/download.py`**: Raw data acquisition pipeline.
  - `download_season(season_code, raw_dir, force)`: Fetches a single season's raw CSV from football-data.co.uk if not already present on disk.
  - `download_all_seasons(raw_dir, force)`: Downloads all 26 seasons (2000/01 through 2025/26) sequentially into `data/raw/`.
- **`src/data/ingest.py`**: Primary data normalization and standardization pipeline.
  - `slugify(text)`: Generates clean alphanumeric strings for team slugs used in identifiers.
  - `season_code_to_label(season_code)`: Converts 4-digit code (e.g. `1314`) to standard label (`2013/14`).
  - `load_team_mapping(config_path)`: Loads canonical team dictionary from YAML.
  - `parse_date(date_str, file_name, line_num)`: Parses 2-digit and 4-digit date representations into Python `datetime`.
  - `read_raw_csv_lines(file_path)`: Reads CSVs handling UTF-8/latin-1 fallback, strips BOM, trims trailing empty cells, and tracks empty lines.
  - `ingest_season(file_path, team_mapping)`: Ingests, normalizes, and cleans a single season table.
  - `ingest_all_matches(raw_dir, config_path, output_path)`: Runs full pipeline across all 26 seasons, assigns stable `match_id`, sorts chronologically, and writes `matches.parquet`.
  - `get_team_appearances(raw_dir, config_path)`: Analyzes raw CSVs to report clubs appearing in all vs only some seasons.
- **`src/data/validate.py`**: Quality audit and verification CLI.
  - `generate_validation_report(parquet_path, config_path)`: Computes and returns human-readable audit of row counts, fixtures, scores, team games, and name consistency.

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
- Project memory setup: added AGENTS.md, src/config/splits.py, docs/PROJECT_STATE.md, and test_splits.py (13/13 tests pass).
- Phase 2 (features): target feature file location is `data/processed/features.parquet`; 0 features generated so far (feature engineering strictly deferred per instructions: "Do not touch data or models" and "Do not start on feature engineering"); leakage tests confirm clean separation of development (2013/14–2017/18) and final test (2018/19–2025/26) via `assert_selection_allowed`; surprises: none, data integrity verified across all 9,880 matches.
