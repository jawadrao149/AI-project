# Phase 8 Exploratory Live Forward-Test Evaluation Report (`2026/27`)

## Scope, Small-Sample Warning & Verification Summary
- **Exploratory Status (`configs/live/forward_protocol.yaml`):** This forward test evaluates the frozen Phase 7 pipeline on live `2026/27` fixtures predicted and committed prior to kickoff. It is strictly **exploratory** and outside the pre-registered final test (`2018/19`–`2025/26`).
- **Plain Statement on Sample Size:** Only **`0` played match(es)** across **`0` verified pre-kickoff batch(es)** have been scored so far (out of `110` total played `2026/27` matches currently in `data/live/results_2026_27.parquet`). This sample is very small; single-match outcomes carry large sampling variance and no confirmatory claim is made.
- **Paired Bootstrap 95% Interval (`Headline minus Bet365` RPS, $N = 0 < 30$):** **`sample too small for an interval`** (requires at least `30` scored verified matches with captured Bet365 odds).

---

## 1. Verified Pre-Kickoff Batches

*No verified pre-kickoff batches have been committed and scored yet.*

---

## 2. Cumulative Performance Across Verified Batches ($N = 0$ Scored Matches)

| Method | Scored Matches ($N$) | RPS (Primary) | Log Loss | Brier Score | Accuracy ($k/N$) | Accuracy 95% Wilson CI |
|---|---|---|---|---|---|---|
| Headline Ensemble (`simple_average`, Uncalibrated) | `0` | — | — | — | — | — |
| Base Learner 1: Dixon-Coles (`exp_h1`) | `0` | — | — | — | — | — |
| Base Learner 2: Elo + Ordered Logit (`none`) | `0` | — | — | — | — | — |
| Base Learner 3: Logistic Regression (`full_uniform`) | `0` | — | — | — | — | — |
| Base Learner 4: Random Forest (`full_uniform`) | `0` | — | — | — | — | — |
| Base Learner 5: LightGBM (`full_uniform`) | `0` | — | — | — | — | — |
| Benchmark: Bet365 Implied (Captured Pre-Match Odds) | `0` | — | — | — | — | — |
| Baseline: Always Home (`[1, 0, 0]`) | `0` | — | — | — | — | — |
| Baseline: Expanding Class Frequency (`Date < D`) | `0` | — | — | — | — | — |

---

## 3. Per-Batch Performance Breakdown (Verified Batches Only)

*No verified batches to display.*

---

## 4. Unverified Batches Excluded from Main Tables (1 Batch(es))
Per `configs/live/forward_protocol.yaml`, any batch file that is uncommitted or whose earliest git commit timestamp (`git log --diff-filter=A --format=%cI -- <file>`) is not strictly earlier than the earliest kickoff in that batch is excluded from main tables:

| Batch ID | Batch File | Fixtures | Played | First Git Commit (UTC) | Earliest Kickoff (UTC) | Exclusion Reason |
|---|---|---|---|---|---|---|
| **`batch_20261123`** | `data/live/forward_predictions/batch_20261123.csv` | `1` | `1` | `2026-11-24T04:48:18Z` | `2026-11-23T20:00:00Z` | Unverified: first git commit (2026-11-24T04:48:18Z) is NOT strictly before earliest kickoff (2026-11-23T20:00:00Z). |
