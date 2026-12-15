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

## Deployment

The dashboard (`app/streamlit_app.py`) is a read-only presentation layer over pre-exported static snapshots in `app/data/` and `app/evidence_numbers.json`. It never trains or fits models, never reads raw odds as model inputs, and does not require git history at runtime.

### 1. Export Static App Snapshots and Run Locally

From the repository root with your virtual environment active:

```bash
# Export app/data/upcoming.csv, app/data/forward_scores.json, and app/data/meta.json
python -m src.live.export_app_data

# Launch the Streamlit dashboard locally
streamlit run app/streamlit_app.py
```

### 1b. Immersive 3D Website (Vercel)

The primary website is a zero-build static site in `web/` (Three.js stadium scene, scroll-driven "shot" cinematics, animated charts and the live 2026/27 snapshot). It reads one generated JSON bundle:

```bash
# Regenerate web/data/site_data.json from app/data, app/evidence_numbers.json and reports/final_report.md
python -m src.live.export_web_data

# Preview locally (any static server works)
python -m http.server 8899 --directory web
```

Deploy on Vercel (no build step, no environment variables):

1. Push the repository to GitHub.
2. In Vercel choose **Add New → Project** and import the repository.
3. Leave **Framework Preset** as *Other*, **Build Command** empty, and **Output Directory** as `web` (already set in the root `vercel.json`).
4. Click **Deploy**. Every push to `main` redeploys; the scheduled GitHub Action regenerates `web/data/site_data.json` alongside `app/data/`.

Notes:
- Three.js is loaded from a CDN with automatic fallbacks (unpkg → jsDelivr → esm.sh); if WebGL or the CDNs are unavailable the page switches to a CSS-animated pitch fallback.
- The site is read-only and shows the required banner: *Exploratory research project. Not betting advice.*

### 2. Deploy on Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io/) and **sign in with GitHub**.
2. Click **Create app** (or **New app**) and choose **Deploy a public app from GitHub**.
3. Configure the deployment settings:
   - **Repository:** select this GitHub repository
   - **Branch:** `main`
   - **Main file path:** `app/streamlit_app.py`
4. Open **Advanced settings** and set **Python version** to **`3.11`**.
5. **Requirements location (automatic):** Streamlit Community Cloud checks the entrypoint directory (`app/`) first before checking the repository root. Because `app/requirements.txt` sits right next to `app/streamlit_app.py`, Community Cloud automatically installs only the pinned dashboard dependencies (`streamlit==1.68.0` and `pandas==3.1.1`) rather than the heavier ML dependencies in the root `requirements.txt`.
6. No secrets or environment variables are required. Click **Deploy!**.

### 3. Automated Weekly Forward Test (GitHub Actions)

- `.github/workflows/forward.yml` runs on `workflow_dispatch`, Fridays at `09:00` and `15:00` UTC (idempotent upcoming-batch fetch, prediction, commit, and `app/data` export), and Tuesdays at `08:00` UTC (post-match results fetch, scoring, and `app/data` export).
- `.github/workflows/tests.yml` runs `pytest -rs` on pull requests and manual `workflow_dispatch` only (never on schedule).
- **Important operational warnings:**
  - **Scheduled runs can be late:** GitHub Actions `cron` triggers can be delayed under load (and paused after 60 days of repository inactivity).
  - **Watch the first run:** Monitor the first scheduled run in the GitHub Actions tab to verify it commits and pushes before kickoff.
  - **Manual commands remain the fallback:** If a scheduled run is delayed or fixtures are posted late, run the Phase 8 CLI commands (`python -m src.live.fetch`, `python -m src.live.predict --batch-date YYYY-MM-DD`, `python -m src.live.score`) followed by `python -m src.live.export_app_data`, then commit and push manually.
  - **Append-only guarantee:** Neither the workflow nor `src/live/predict.py` will ever overwrite an existing `data/live/forward_predictions/batch_YYYYMMDD.csv` file.
- **Daily Schedule & 60-Minute Kickoff Gate (`src/live/should_predict.py`):** `.github/workflows/forward.yml` runs `predict-upcoming` **every day at `09:00` and `15:00` UTC** (`0 9 * * *`, `0 15 * * *`) and gates prediction through `python -m src.live.should_predict`, which converts UK kickoff times (`Europe/London`, GMT/BST) to UTC (treating missing `Time` as `00:00 UTC`) and exits `0` with a clear log line without predicting when no fixtures exist, when the batch file already exists, or when the earliest kickoff is `< 60` minutes away or already in the past.
