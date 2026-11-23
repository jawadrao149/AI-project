"""
Phase 8 Exploratory Live Forward-Test Package (`src/live/`).

Modules:
- `src.live.fetch`: Download or read 2026/27 results and upcoming fixtures, archive
  timestamped raw CSVs under `data/live/raw/`, normalize team names, and write
  `data/live/results_2026_27.parquet` and `data/live/fixtures_upcoming.parquet`.
- `src.live.predict`: Predict a 7-day upcoming fixture batch (`batch_date` to
  `batch_date + 6 days`) using the frozen Phase 7 modelling pipeline, writing
  `data/live/forward_predictions/batch_YYYYMMDD.csv` and `reports/forward/batch_YYYYMMDD.md`.
- `src.live.score`: Verify pre-kickoff git commit timestamps for forward prediction
  batches and score played matches in verified batches against `Bet365` (captured odds),
  `always_home`, and `expanding_class_frequency`, writing `reports/forward_report.md`.
"""
