# EPL Match Outcome Prediction

Probabilistic English Premier League (EPL) match outcome forecasting (`[pH, pD, pA]` for Home Win, Draw, and Away Win) across 26 seasons (`2000/01` to `2025/26`, 9,880 matches), evaluated chronologically under strict walk-forward rules. This project investigates:
1. How sample-weight recency kernels (`full_uniform`, `rect_3`, `rect_5`, `rect_10`, `exp_h0.5`, `exp_h1`, `exp_h2`, `exp_h4`) affect statistical (`Dixon-Coles`, `Elo + Ordered Logit`) and machine-learning (`Multinomial Logistic Regression`, `Random Forest`, `LightGBM`) base models.
2. How fast frozen models decay across multi-season forecast horizons ($h = 1 \dots 5$ seasons ahead without retraining) relative to retrained walk-forward models and bookmaker benchmarks.

## Data and Split Rules (Three Lines)
1. **Strict Temporal Causality (`Date < D`) & Immutable Raw Data:** Every feature, rating, imputer, scaler, and sample weight for a match on `Date` $D$ uses only matches with a `Date` strictly earlier than $D$, joining tables on `match_id` while keeping `data/raw/*.csv` unedited.
2. **Bookmaker Odds Quarantine:** Bookmaker odds (`data/interim/odds.parquet`) are strictly an external reference benchmark and are never used as model features or training inputs.
3. **Chronological Splits & Final-Test Lock:** Hyperparameters are tuned only on pre-development seasons (`2008/09`–`2012/13`), model/kernel selection and decay diagnostics use only development seasons (`DEV_SEASONS`: `2013/14`–`2017/18`), and `FINAL_TEST_SEASONS` (`2018/19`–`2025/26`) is guarded by `assert_selection_allowed` and never used for selection.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Reproducing the Data and Each Phase

Run the commands below in order from the repository root:

```bash
# Phase 1: Download raw CSVs (skips existing), ingest & partition parquet tables, validate, and build schema report
python -m src.data.download
python -m src.data.ingest
python -m src.data.validate
python -m src.data.generate_schema_report

# Phase 2: Build 100 pre-kickoff features (with >200-day hiatus reset rule) and generate feature report
python -m src.features.build
python -m src.features.generate_report

# Phase 3: Evaluate naive baselines and bookmaker implied-probability benchmarks on development seasons
python -m src.evaluation.generate_report

# Phase 4a: Run statistical base models (Dixon-Coles and Elo + Ordered Logit) on development seasons
python -m src.experiments.run_phase4a

# Phase 4b/4c: Run machine-learning base models (Logistic Regression, Random Forest, LightGBM) and diagnostics
python -m src.experiments.run_phase4b

# Phase 5a: Run recency sample-weight kernel experiment and execute pre-registered selection rule
python -m src.experiments.run_phase5a

# Phase 5b: Run multi-season frozen-model decay experiment across horizons h = 1..5
python -m src.experiments.run_phase5b

# Phase 6a: Generate 2008/09–2017/18 walk-forward base predictions and evaluate the combiner ladder (simple_average, weighted_vote, stack)
python -m src.experiments.run_phase6a

# Phase 6b: Evaluate post-hoc temperature scaling calibration and confidence/disagreement measures on development seasons
python -m src.experiments.run_phase6b

# Phase 7a: Run final-test pipeline in dry-run mode on development seasons (2013/14–2017/18) and generate dry-run report
python -m src.experiments.run_final --dry-run
python -m src.experiments.report_final --dry-run

# Phase 7b (One-Shot Final Test): Run only when HEAD is at tag `final-test-freeze` with clean worktree and intact SHA-256 manifest
ALLOW_FINAL_TEST=1 python -m src.experiments.run_final
ALLOW_FINAL_TEST=1 python -m src.experiments.report_final

# Phase 8 (Exploratory Live 2026/27 Forward Test):
# 1. Fetch 2026/27 played results and upcoming fixtures, then predict the upcoming 7-day batch:
python -m src.live.fetch
python -m src.live.predict --batch-date YYYY-MM-DD

# 2. Commit and push the batch CSV before the earliest kickoff in the batch:
git add data/live/forward_predictions/batch_YYYYMMDD.csv reports/forward/batch_YYYYMMDD.md
git commit -m "live(forward): commit pre-kickoff predictions for batch_YYYYMMDD"
git push

# 3. After matches are played, re-run fetch to update played results and score verified batches:
python -m src.live.fetch
python -m src.live.score

## Running Tests

```bash
pytest -v -rs
```
