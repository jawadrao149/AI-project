# Phase 8 Exploratory Live Forward-Test Evaluation Report (`2026/27`)

## Scope, Small-Sample Warning & Verification Summary
- **Exploratory Status (`configs/live/forward_protocol.yaml`):** This forward test evaluates the frozen Phase 7 pipeline on live `2026/27` fixtures predicted and committed prior to kickoff. It is strictly **exploratory** and outside the pre-registered final test (`2018/19`–`2025/26`).
- **Plain Statement on Sample Size:** Only **`20` played match(es)** across **`3` verified pre-kickoff batch(es)** have been scored so far (out of `160` total played `2026/27` matches currently in `data/live/results_2026_27.parquet`). This sample is very small; single-match outcomes carry large sampling variance and no confirmatory claim is made.
- **Paired Bootstrap 95% Interval (`Headline minus Bet365` RPS, $N = 20 < 30$):** **`sample too small for an interval`** (requires at least `30` scored verified matches with captured Bet365 odds).

---

## 1. Verified Pre-Kickoff Batches

| Batch ID | Batch File | Fixtures in Batch | Played & Scored | First Git Commit (UTC) | Earliest Kickoff (UTC) | Verification Status |
|---|---|---|---|---|---|---|
| **`batch_20261212`** | `data/live/forward_predictions/batch_20261212.csv` | `10` | `10` | `2026-12-12T14:51:05Z` | `2026-12-12T15:00:00Z` | **Verified** (Verified: first git commit (2026-12-12T14:51:05Z) is strictly before earliest kickoff (2026-12-12T15:00:00Z).) |
| **`batch_20261219`** | `data/live/forward_predictions/batch_20261219.csv` | `10` | `10` | `2026-12-18T15:31:15Z` | `2026-12-19T12:30:00Z` | **Verified** (Verified: first git commit (2026-12-18T15:31:15Z) is strictly before earliest kickoff (2026-12-19T12:30:00Z).) |
| **`batch_20261226`** | `data/live/forward_predictions/batch_20261226.csv` | `10` | `0` | `2026-12-24T16:01:17Z` | `2026-12-26T12:30:00Z` | **Verified** (Verified: first git commit (2026-12-24T16:01:17Z) is strictly before earliest kickoff (2026-12-26T12:30:00Z).) |

---

## 2. Cumulative Performance Across Verified Batches ($N = 20$ Scored Matches)

| Method | Scored Matches ($N$) | RPS (Primary) | Log Loss | Brier Score | Accuracy ($k/N$) | Accuracy 95% Wilson CI |
|---|---|---|---|---|---|---|
| Headline Ensemble (`simple_average`, Uncalibrated) | `20` | **`0.1834`** | `0.9321` | `0.5545` | `55.00%` (`11/20`) | `[34.21%, 74.18%]` |
| Base Learner 1: Dixon-Coles (`exp_h1`) | `20` | **`0.1787`** | `0.9127` | `0.5415` | `55.00%` (`11/20`) | `[34.21%, 74.18%]` |
| Base Learner 2: Elo + Ordered Logit (`none`) | `20` | **`0.1768`** | `0.9135` | `0.5444` | `55.00%` (`11/20`) | `[34.21%, 74.18%]` |
| Base Learner 3: Logistic Regression (`full_uniform`) | `20` | **`0.1953`** | `0.9644` | `0.5809` | `50.00%` (`10/20`) | `[29.93%, 70.07%]` |
| Base Learner 4: Random Forest (`full_uniform`) | `20` | **`0.1873`** | `0.9438` | `0.5619` | `50.00%` (`10/20`) | `[29.93%, 70.07%]` |
| Base Learner 5: LightGBM (`full_uniform`) | `20` | **`0.1894`** | `0.9520` | `0.5663` | `55.00%` (`11/20`) | `[34.21%, 74.18%]` |
| Benchmark: Bet365 Implied (Captured Pre-Match Odds) | `20` | **`0.1888`** | `0.9440` | `0.5620` | `55.00%` (`11/20`) | `[34.21%, 74.18%]` |
| Baseline: Always Home (`[1, 0, 0]`) | `20` | **`0.3627`** | `2.3127` | `0.9706` | `50.00%` (`10/20`) | `[29.93%, 70.07%]` |
| Baseline: Expanding Class Frequency (`Date < D`) | `20` | **`0.2207`** | `1.0454` | `0.6290` | `50.00%` (`10/20`) | `[29.93%, 70.07%]` |

---

## 3. Per-Batch Performance Breakdown (Verified Batches Only)

### Batch `batch_20261212` (`10 / 10` Fixtures Played; Committed `2026-12-12T14:51:05Z` < Kickoff `2026-12-12T15:00:00Z`)
| Method | Scored Matches ($N$) | RPS (Primary) | Log Loss | Brier Score | Accuracy ($k/N$) | Accuracy 95% Wilson CI |
|---|---|---|---|---|---|---|
| Headline Ensemble (`simple_average`, Uncalibrated) | `10` | **`0.1999`** | `1.0186` | `0.6164` | `50.00%` (`5/10`) | `[23.66%, 76.34%]` |
| Base Learner 1: Dixon-Coles (`exp_h1`) | `10` | **`0.1954`** | `1.0075` | `0.6128` | `50.00%` (`5/10`) | `[23.66%, 76.34%]` |
| Base Learner 2: Elo + Ordered Logit (`none`) | `10` | **`0.1923`** | `0.9998` | `0.6103` | `50.00%` (`5/10`) | `[23.66%, 76.34%]` |
| Base Learner 3: Logistic Regression (`full_uniform`) | `10` | **`0.2151`** | `1.0587` | `0.6423` | `40.00%` (`4/10`) | `[16.82%, 68.73%]` |
| Base Learner 4: Random Forest (`full_uniform`) | `10` | **`0.2030`** | `1.0215` | `0.6151` | `40.00%` (`4/10`) | `[16.82%, 68.73%]` |
| Base Learner 5: LightGBM (`full_uniform`) | `10` | **`0.2059`** | `1.0394` | `0.6282` | `50.00%` (`5/10`) | `[23.66%, 76.34%]` |
| Benchmark: Bet365 Implied (Captured Pre-Match Odds) | `10` | **`0.2038`** | `1.0291` | `0.6192` | `50.00%` (`5/10`) | `[23.66%, 76.34%]` |
| Baseline: Always Home (`[1, 0, 0]`) | `10` | **`0.4353`** | `2.7712` | `1.1646` | `40.00%` (`4/10`) | `[16.82%, 68.73%]` |
| Baseline: Expanding Class Frequency (`Date < D`) | `10` | **`0.2266`** | `1.0975` | `0.6658` | `40.00%` (`4/10`) | `[16.82%, 68.73%]` |

### Batch `batch_20261219` (`10 / 10` Fixtures Played; Committed `2026-12-18T15:31:15Z` < Kickoff `2026-12-19T12:30:00Z`)
| Method | Scored Matches ($N$) | RPS (Primary) | Log Loss | Brier Score | Accuracy ($k/N$) | Accuracy 95% Wilson CI |
|---|---|---|---|---|---|---|
| Headline Ensemble (`simple_average`, Uncalibrated) | `10` | **`0.1670`** | `0.8455` | `0.4926` | `60.00%` (`6/10`) | `[31.27%, 83.18%]` |
| Base Learner 1: Dixon-Coles (`exp_h1`) | `10` | **`0.1621`** | `0.8178` | `0.4701` | `60.00%` (`6/10`) | `[31.27%, 83.18%]` |
| Base Learner 2: Elo + Ordered Logit (`none`) | `10` | **`0.1612`** | `0.8273` | `0.4786` | `60.00%` (`6/10`) | `[31.27%, 83.18%]` |
| Base Learner 3: Logistic Regression (`full_uniform`) | `10` | **`0.1755`** | `0.8700` | `0.5195` | `60.00%` (`6/10`) | `[31.27%, 83.18%]` |
| Base Learner 4: Random Forest (`full_uniform`) | `10` | **`0.1715`** | `0.8662` | `0.5086` | `60.00%` (`6/10`) | `[31.27%, 83.18%]` |
| Base Learner 5: LightGBM (`full_uniform`) | `10` | **`0.1728`** | `0.8646` | `0.5045` | `60.00%` (`6/10`) | `[31.27%, 83.18%]` |
| Benchmark: Bet365 Implied (Captured Pre-Match Odds) | `10` | **`0.1739`** | `0.8588` | `0.5048` | `60.00%` (`6/10`) | `[31.27%, 83.18%]` |
| Baseline: Always Home (`[1, 0, 0]`) | `10` | **`0.2903`** | `1.8542` | `0.7766` | `60.00%` (`6/10`) | `[31.27%, 83.18%]` |
| Baseline: Expanding Class Frequency (`Date < D`) | `10` | **`0.2149`** | `0.9933` | `0.5921` | `60.00%` (`6/10`) | `[31.27%, 83.18%]` |

### Batch `batch_20261226` (`0 / 10` Fixtures Played; Committed `2026-12-24T16:01:17Z` < Kickoff `2026-12-26T12:30:00Z`)
*No fixtures in this verified batch have been played yet.*

---

## 4. Unverified Batches Excluded from Main Tables (1 Batch(es))
Per `configs/live/forward_protocol.yaml`, any batch file that is uncommitted or whose earliest git commit timestamp (`git log --diff-filter=A --format=%cI -- <file>`) is not strictly earlier than the earliest kickoff in that batch is excluded from main tables:

| Batch ID | Batch File | Fixtures | Played | First Git Commit (UTC) | Earliest Kickoff (UTC) | Exclusion Reason |
|---|---|---|---|---|---|---|
| **`batch_20261123`** | `data/live/forward_predictions/batch_20261123.csv` | `1` | `1` | `2026-11-24T04:48:18Z` | `2026-11-23T20:00:00Z` | Unverified: first git commit (2026-11-24T04:48:18Z) is NOT strictly before earliest kickoff (2026-11-23T20:00:00Z). |
