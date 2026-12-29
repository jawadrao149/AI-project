# Phase 8 Exploratory Live Forward-Test Evaluation Report (`2026/27`)

## Scope, Small-Sample Warning & Verification Summary
- **Exploratory Status (`configs/live/forward_protocol.yaml`):** This forward test evaluates the frozen Phase 7 pipeline on live `2026/27` fixtures predicted and committed prior to kickoff. It is strictly **exploratory** and outside the pre-registered final test (`2018/19`–`2025/26`).
- **Plain Statement on Sample Size:** Only **`30` played match(es)** across **`4` verified pre-kickoff batch(es)** have been scored so far (out of `170` total played `2026/27` matches currently in `data/live/results_2026_27.parquet`). This sample is very small; single-match outcomes carry large sampling variance and no confirmatory claim is made.
- **Paired Bootstrap 95% Interval (`Headline minus Bet365` RPS, $N = 30 \ge 30$):** `-0.00611 (95% CI [-0.02520, +0.01137], n=30)`.

---

## 1. Verified Pre-Kickoff Batches

| Batch ID | Batch File | Fixtures in Batch | Played & Scored | First Git Commit (UTC) | Earliest Kickoff (UTC) | Verification Status |
|---|---|---|---|---|---|---|
| **`batch_20261212`** | `data/live/forward_predictions/batch_20261212.csv` | `10` | `10` | `2026-12-12T14:51:05Z` | `2026-12-12T15:00:00Z` | **Verified** (Verified: first git commit (2026-12-12T14:51:05Z) is strictly before earliest kickoff (2026-12-12T15:00:00Z).) |
| **`batch_20261219`** | `data/live/forward_predictions/batch_20261219.csv` | `10` | `10` | `2026-12-18T15:31:15Z` | `2026-12-19T12:30:00Z` | **Verified** (Verified: first git commit (2026-12-18T15:31:15Z) is strictly before earliest kickoff (2026-12-19T12:30:00Z).) |
| **`batch_20261226`** | `data/live/forward_predictions/batch_20261226.csv` | `10` | `10` | `2026-12-24T16:01:17Z` | `2026-12-26T12:30:00Z` | **Verified** (Verified: first git commit (2026-12-24T16:01:17Z) is strictly before earliest kickoff (2026-12-26T12:30:00Z).) |
| **`batch_20261229`** | `data/live/forward_predictions/batch_20261229.csv` | `10` | `0` | `2026-12-29T16:53:57Z` | `2026-12-29T19:30:00Z` | **Verified** (Verified: first git commit (2026-12-29T16:53:57Z) is strictly before earliest kickoff (2026-12-29T19:30:00Z).) |

---

## 2. Cumulative Performance Across Verified Batches ($N = 30$ Scored Matches)

| Method | Scored Matches ($N$) | RPS (Primary) | Log Loss | Brier Score | Accuracy ($k/N$) | Accuracy 95% Wilson CI |
|---|---|---|---|---|---|---|
| Headline Ensemble (`simple_average`, Uncalibrated) | `30` | **`0.1881`** | `0.9601` | `0.5738` | `56.67%` (`17/30`) | `[39.20%, 72.62%]` |
| Base Learner 1: Dixon-Coles (`exp_h1`) | `30` | **`0.1879`** | `0.9540` | `0.5721` | `53.33%` (`16/30`) | `[36.14%, 69.77%]` |
| Base Learner 2: Elo + Ordered Logit (`none`) | `30` | **`0.1883`** | `0.9606` | `0.5775` | `53.33%` (`16/30`) | `[36.14%, 69.77%]` |
| Base Learner 3: Logistic Regression (`full_uniform`) | `30` | **`0.1934`** | `0.9723` | `0.5849` | `53.33%` (`16/30`) | `[36.14%, 69.77%]` |
| Base Learner 4: Random Forest (`full_uniform`) | `30` | **`0.1907`** | `0.9687` | `0.5789` | `53.33%` (`16/30`) | `[36.14%, 69.77%]` |
| Base Learner 5: LightGBM (`full_uniform`) | `30` | **`0.1908`** | `0.9725` | `0.5783` | `56.67%` (`17/30`) | `[39.20%, 72.62%]` |
| Benchmark: Bet365 Implied (Captured Pre-Match Odds) | `30` | **`0.1942`** | `0.9780` | `0.5879` | `56.67%` (`17/30`) | `[39.20%, 72.62%]` |
| Baseline: Always Home (`[1, 0, 0]`) | `30` | **`0.4192`** | `2.6184` | `1.0999` | `43.33%` (`13/30`) | `[27.38%, 60.80%]` |
| Baseline: Expanding Class Frequency (`Date < D`) | `30` | **`0.2281`** | `1.0773` | `0.6520` | `43.33%` (`13/30`) | `[27.38%, 60.80%]` |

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

### Batch `batch_20261229` (`0 / 10` Fixtures Played; Committed `2026-12-29T16:53:57Z` < Kickoff `2026-12-29T19:30:00Z`)
*No fixtures in this verified batch have been played yet.*

---

## 4. Unverified Batches Excluded from Main Tables (1 Batch(es))
Per `configs/live/forward_protocol.yaml`, any batch file that is uncommitted or whose earliest git commit timestamp (`git log --diff-filter=A --format=%cI -- <file>`) is not strictly earlier than the earliest kickoff in that batch is excluded from main tables:

| Batch ID | Batch File | Fixtures | Played | First Git Commit (UTC) | Earliest Kickoff (UTC) | Exclusion Reason |
|---|---|---|---|---|---|---|
| **`batch_20261123`** | `data/live/forward_predictions/batch_20261123.csv` | `1` | `1` | `2026-11-24T04:48:18Z` | `2026-11-23T20:00:00Z` | Unverified: first git commit (2026-11-24T04:48:18Z) is NOT strictly before earliest kickoff (2026-11-23T20:00:00Z). |
