# Phase 8 Exploratory Live Forward-Test Evaluation Report (`2026/27`)

## Scope, Small-Sample Warning & Verification Summary
- **Exploratory Status (`configs/live/forward_protocol.yaml`):** This forward test evaluates the frozen Phase 7 pipeline on live `2026/27` fixtures predicted and committed prior to kickoff. It is strictly **exploratory** and outside the pre-registered final test (`2018/19`–`2025/26`).
- **Plain Statement on Sample Size:** Only **`40` played match(es)** across **`5` verified pre-kickoff batch(es)** have been scored so far (out of `180` total played `2026/27` matches currently in `data/live/results_2026_27.parquet`). This sample is very small; single-match outcomes carry large sampling variance and no confirmatory claim is made.
- **Paired Bootstrap 95% Interval (`Headline minus Bet365` RPS, $N = 40 \ge 30$):** `+0.00573 (95% CI [-0.01197, +0.02242], n=40)`.

---

## 1. Verified Pre-Kickoff Batches

| Batch ID | Batch File | Fixtures in Batch | Played & Scored | First Git Commit (UTC) | Earliest Kickoff (UTC) | Verification Status |
|---|---|---|---|---|---|---|
| **`batch_20261212`** | `data/live/forward_predictions/batch_20261212.csv` | `10` | `10` | `2026-12-12T14:51:05Z` | `2026-12-12T15:00:00Z` | **Verified** (Verified: first git commit (2026-12-12T14:51:05Z) is strictly before earliest kickoff (2026-12-12T15:00:00Z).) |
| **`batch_20261219`** | `data/live/forward_predictions/batch_20261219.csv` | `10` | `10` | `2026-12-18T15:31:15Z` | `2026-12-19T12:30:00Z` | **Verified** (Verified: first git commit (2026-12-18T15:31:15Z) is strictly before earliest kickoff (2026-12-19T12:30:00Z).) |
| **`batch_20261226`** | `data/live/forward_predictions/batch_20261226.csv` | `10` | `10` | `2026-12-24T16:01:17Z` | `2026-12-26T12:30:00Z` | **Verified** (Verified: first git commit (2026-12-24T16:01:17Z) is strictly before earliest kickoff (2026-12-26T12:30:00Z).) |
| **`batch_20261229`** | `data/live/forward_predictions/batch_20261229.csv` | `10` | `10` | `2026-12-29T16:53:57Z` | `2026-12-29T19:30:00Z` | **Verified** (Verified: first git commit (2026-12-29T16:53:57Z) is strictly before earliest kickoff (2026-12-29T19:30:00Z).) |
| **`batch_20270101`** | `data/live/forward_predictions/batch_20270101.csv` | `10` | `0` | `2026-12-31T21:13:11Z` | `2027-01-01T20:00:00Z` | **Verified** (Verified: first git commit (2026-12-31T21:13:11Z) is strictly before earliest kickoff (2027-01-01T20:00:00Z).) |

---

## 2. Cumulative Performance Across Verified Batches ($N = 40$ Scored Matches)

| Method | Scored Matches ($N$) | RPS (Primary) | Log Loss | Brier Score | Accuracy ($k/N$) | Accuracy 95% Wilson CI |
|---|---|---|---|---|---|---|
| Headline Ensemble (`simple_average`, Uncalibrated) | `40` | **`0.1871`** | `0.9635` | `0.5753` | `55.00%` (`22/40`) | `[39.83%, 69.29%]` |
| Base Learner 1: Dixon-Coles (`exp_h1`) | `40` | **`0.1883`** | `0.9638` | `0.5777` | `52.50%` (`21/40`) | `[37.50%, 67.06%]` |
| Base Learner 2: Elo + Ordered Logit (`none`) | `40` | **`0.1923`** | `0.9779` | `0.5892` | `52.50%` (`21/40`) | `[37.50%, 67.06%]` |
| Base Learner 3: Logistic Regression (`full_uniform`) | `40` | **`0.1854`** | `0.9572` | `0.5724` | `55.00%` (`22/40`) | `[39.83%, 69.29%]` |
| Base Learner 4: Random Forest (`full_uniform`) | `40` | **`0.1880`** | `0.9656` | `0.5758` | `55.00%` (`22/40`) | `[39.83%, 69.29%]` |
| Base Learner 5: LightGBM (`full_uniform`) | `40` | **`0.1916`** | `0.9793` | `0.5831` | `55.00%` (`22/40`) | `[39.83%, 69.29%]` |
| Benchmark: Bet365 Implied (Captured Pre-Match Odds) | `40` | **`0.1814`** | `0.9468` | `0.5640` | `60.00%` (`24/40`) | `[44.60%, 73.65%]` |
| Baseline: Always Home (`[1, 0, 0]`) | `40` | **`0.4960`** | `3.0004` | `1.2616` | `35.00%` (`14/40`) | `[22.13%, 50.49%]` |
| Baseline: Expanding Class Frequency (`Date < D`) | `40` | **`0.2398`** | `1.1150` | `0.6796` | `35.00%` (`14/40`) | `[22.13%, 50.49%]` |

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

### Batch `batch_20261226` (`10 / 10` Fixtures Played; Committed `2026-12-24T16:01:17Z` < Kickoff `2026-12-26T12:30:00Z`)
| Method | Scored Matches ($N$) | RPS (Primary) | Log Loss | Brier Score | Accuracy ($k/N$) | Accuracy 95% Wilson CI |
|---|---|---|---|---|---|---|
| Headline Ensemble (`simple_average`, Uncalibrated) | `10` | **`0.1974`** | `1.0161` | `0.6123` | `60.00%` (`6/10`) | `[31.27%, 83.18%]` |
| Base Learner 1: Dixon-Coles (`exp_h1`) | `10` | **`0.2063`** | `1.0368` | `0.6334` | `50.00%` (`5/10`) | `[23.66%, 76.34%]` |
| Base Learner 2: Elo + Ordered Logit (`none`) | `10` | **`0.2113`** | `1.0547` | `0.6436` | `50.00%` (`5/10`) | `[23.66%, 76.34%]` |
| Base Learner 3: Logistic Regression (`full_uniform`) | `10` | **`0.1895`** | `0.9883` | `0.5929` | `60.00%` (`6/10`) | `[31.27%, 83.18%]` |
| Base Learner 4: Random Forest (`full_uniform`) | `10` | **`0.1974`** | `1.0185` | `0.6130` | `60.00%` (`6/10`) | `[31.27%, 83.18%]` |
| Base Learner 5: LightGBM (`full_uniform`) | `10` | **`0.1937`** | `1.0134` | `0.6023` | `60.00%` (`6/10`) | `[31.27%, 83.18%]` |
| Benchmark: Bet365 Implied (Captured Pre-Match Odds) | `10` | **`0.2049`** | `1.0461` | `0.6397` | `60.00%` (`6/10`) | `[31.27%, 83.18%]` |
| Baseline: Always Home (`[1, 0, 0]`) | `10` | **`0.5323`** | `3.2297` | `1.3586` | `30.00%` (`3/10`) | `[10.78%, 60.32%]` |
| Baseline: Expanding Class Frequency (`Date < D`) | `10` | **`0.2427`** | `1.1411` | `0.6981` | `30.00%` (`3/10`) | `[10.78%, 60.32%]` |

### Batch `batch_20261229` (`10 / 10` Fixtures Played; Committed `2026-12-29T16:53:57Z` < Kickoff `2026-12-29T19:30:00Z`)
| Method | Scored Matches ($N$) | RPS (Primary) | Log Loss | Brier Score | Accuracy ($k/N$) | Accuracy 95% Wilson CI |
|---|---|---|---|---|---|---|
| Headline Ensemble (`simple_average`, Uncalibrated) | `10` | **`0.1843`** | `0.9738` | `0.5800` | `50.00%` (`5/10`) | `[23.66%, 76.34%]` |
| Base Learner 1: Dixon-Coles (`exp_h1`) | `10` | **`0.1892`** | `0.9930` | `0.5945` | `50.00%` (`5/10`) | `[23.66%, 76.34%]` |
| Base Learner 2: Elo + Ordered Logit (`none`) | `10` | **`0.2044`** | `1.0297` | `0.6241` | `50.00%` (`5/10`) | `[23.66%, 76.34%]` |
| Base Learner 3: Logistic Regression (`full_uniform`) | `10` | **`0.1616`** | `0.9116` | `0.5348` | `60.00%` (`6/10`) | `[31.27%, 83.18%]` |
| Base Learner 4: Random Forest (`full_uniform`) | `10` | **`0.1800`** | `0.9560` | `0.5667` | `60.00%` (`6/10`) | `[31.27%, 83.18%]` |
| Base Learner 5: LightGBM (`full_uniform`) | `10` | **`0.1940`** | `0.9998` | `0.5973` | `50.00%` (`5/10`) | `[23.66%, 76.34%]` |
| Benchmark: Bet365 Implied (Captured Pre-Match Odds) | `10` | **`0.1430`** | `0.8532` | `0.4922` | `70.00%` (`7/10`) | `[39.68%, 89.22%]` |
| Baseline: Always Home (`[1, 0, 0]`) | `10` | **`0.7263`** | `4.1467` | `1.7466` | `10.00%` (`1/10`) | `[1.79%, 40.42%]` |
| Baseline: Expanding Class Frequency (`Date < D`) | `10` | **`0.2749`** | `1.2282` | `0.7624` | `10.00%` (`1/10`) | `[1.79%, 40.42%]` |

### Batch `batch_20270101` (`0 / 10` Fixtures Played; Committed `2026-12-31T21:13:11Z` < Kickoff `2027-01-01T20:00:00Z`)
*No fixtures in this verified batch have been played yet.*

---

## 4. Unverified Batches Excluded from Main Tables (1 Batch(es))
Per `configs/live/forward_protocol.yaml`, any batch file that is uncommitted or whose earliest git commit timestamp (`git log --diff-filter=A --format=%cI -- <file>`) is not strictly earlier than the earliest kickoff in that batch is excluded from main tables:

| Batch ID | Batch File | Fixtures | Played | First Git Commit (UTC) | Earliest Kickoff (UTC) | Exclusion Reason |
|---|---|---|---|---|---|---|
| **`batch_20261123`** | `data/live/forward_predictions/batch_20261123.csv` | `1` | `1` | `2026-11-24T04:48:18Z` | `2026-11-23T20:00:00Z` | Unverified: first git commit (2026-11-24T04:48:18Z) is NOT strictly before earliest kickoff (2026-11-23T20:00:00Z). |
