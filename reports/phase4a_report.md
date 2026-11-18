# Phase 4a Evaluation Report: Statistical Base Models (Dixon-Coles & Elo)

## Executive Summary
- **Evaluation Scope:** Development seasons (`2013/14` to `2017/18`), totaling **1900 matches** (380 matches × 5 seasons).
- **Protocol & Kernel:** Expanding walk-forward window (`full_uniform`), training on all seasons strictly prior to each target development season using only `data/interim/matches_core.parquet`.
- **Predictions Artifact:** Validated and saved to `data/predictions/dev_phase4a.parquet` (3800 rows across 2 models × 1900 matches).
- **Runtime:** Total pipeline execution took **1.60s** (Dixon-Coles total fit time: **0.254s** across 5 seasons; Elo total fit time: **0.953s** across 5 seasons).

---

## 1. Pooled Development Set Performance (2013/14 – 2017/18)
Evaluated on the identical 1900 development matches:

| Method | Kernel | Matches | Log Loss | Brier Score | RPS (Primary) | Accuracy | Macro-F1 |
|---|---|---|---|---|---|---|---|
| **Dixon-Coles (full_uniform)** | `full_uniform` | 1900 | 0.9934 | 0.5913 | **0.2044** | 52.47% | 0.3813 |
| **Elo + Ordered Logit (full_uniform)** | `full_uniform` | 1900 | 0.9734 | 0.5771 | **0.1980** | 54.58% | 0.3991 |
| **Expanding Class Frequency** | `expanding` | 1900 | 1.0647 | 0.6432 | **0.2296** | 45.68% | 0.2091 |
| **Bet365 (implied)** | `market` | 1900 | 0.9578 | 0.5664 | **0.1931** | 55.47% | 0.4081 |
| **Pinnacle (implied)** | `market` | 1900 | 0.9570 | 0.5659 | **0.1929** | 55.32% | 0.4069 |

---

## 2. Per-Season RPS Breakdown

| Season | Dixon-Coles (`full_uniform`) | Elo (`full_uniform`) | Expanding Class Freq | Bet365 (implied) | Pinnacle (implied) |
|---|---|---|---|---|---|
| 2013/14 | 0.2016 | 0.1960 | 0.2354 | 0.1918 | 0.1914 |
| 2014/15 | 0.2031 | 0.2028 | 0.2299 | 0.1969 | 0.1970 |
| 2015/16 | 0.2291 | 0.2127 | 0.2291 | 0.2098 | 0.2095 |
| 2016/17 | 0.1895 | 0.1876 | 0.2277 | 0.1810 | 0.1808 |
| 2017/18 | 0.1988 | 0.1909 | 0.2258 | 0.1862 | 0.1859 |

---

## 3. Paired Bootstrap 95% Confidence Intervals on RPS Differences
Match-level paired bootstrap differences (2,000 resamples, project seed 42 from `configs/seed.yaml`):

| Comparison (A minus B) | Mean $\Delta$ RPS | 95% Bootstrap CI | Excludes Zero? | Interpretation |
|---|---|---|---|---|
| **Dixon-Coles minus Expanding Class Frequency** | `-0.02516` | `[-0.03109, -0.01929]` | Yes | Dixon-Coles outperforms the unconditional baseline (95% interval excludes zero). |
| **Elo minus Expanding Class Frequency** | `-0.03157` | `[-0.03771, -0.02510]` | Yes | Elo outperforms the unconditional baseline (95% interval excludes zero). |
| **Dixon-Coles minus Bet365** | `+0.01127` | `[+0.00781, +0.01470]` | Yes | Bet365 outperforms Dixon-Coles (95% interval excludes zero). |
| **Elo minus Bet365** | `+0.00486` | `[+0.00258, +0.00708]` | Yes | Bet365 outperforms Elo (95% interval excludes zero). |
| **Dixon-Coles minus Elo** | `+0.00641` | `[+0.00316, +0.00969]` | Yes | 95% interval excludes zero. |

---

## 4. Fitted Hyperparameters & Seasonal Parameters

### 4.1 Chosen Elo Hyperparameters (Tuned on Pre-Development Seasons 2008/09–2012/13)
Selected by walk-forward mean RPS across pre-development seasons `2008/09` to `2012/13` (stored in `configs/models.yaml`):
- **K-factor (`k_factor`):** `10.0` (grid: `[4.0, 6.0, 8.0, 10.0, 14.0, 20.0]`)
- **Home Advantage (`home_advantage`):** `0.0` rating points (grid: `[0.0, 20.0, 40.0, 60.0]`)
- **Between-Season Regression (`season_regression`):** `0.2` (grid: `[0.1, 0.2, 0.3]`)
- **Pre-Development Mean RPS (2008/09–2012/13):** `0.194559`

#### Elo Ordered-Logit Parameters & Fit Times by Target Season
| Target Season | Training Matches | $\beta$ (per rating pt) | $\theta_1$ (Away threshold) | $\theta_2$ (Draw threshold) | Fit Time (s) |
|---|---|---|---|---|---|
| 2013/14 | 4940 | 0.00946 | -1.1161 | 0.1491 | 0.1585s |
| 2014/15 | 5320 | 0.00955 | -1.1005 | 0.1477 | 0.2014s |
| 2015/16 | 5700 | 0.00947 | -1.0900 | 0.1524 | 0.1986s |
| 2016/17 | 6080 | 0.00932 | -1.0774 | 0.1665 | 0.1900s |
| 2017/18 | 6460 | 0.00949 | -1.0782 | 0.1602 | 0.2043s |

### 4.2 Dixon-Coles Fitted Home Advantage ($\gamma$), Low-Score Correlation ($\rho$), & Fit Times
Configuration: `l2_penalty = 0.1`, `max_goals = 10`, vectorized L-BFGS-B with analytic gradient.

| Target Season | Training Matches | Active Clubs | Home Advantage ($\gamma$) | $\exp(\gamma)$ Goal Multiplier | Low-Score $\rho$ | Fit Time (s) |
|---|---|---|---|---|---|---|
| 2013/14 | 4940 | 39 | 0.3136 | 1.3683 | -0.0576 | 0.0405s |
| 2014/15 | 5320 | 40 | 0.3107 | 1.3643 | -0.0464 | 0.0492s |
| 2015/16 | 5700 | 40 | 0.3098 | 1.3631 | -0.0400 | 0.0515s |
| 2016/17 | 6080 | 41 | 0.3034 | 1.3545 | -0.0396 | 0.0545s |
| 2017/18 | 6460 | 41 | 0.3023 | 1.3530 | -0.0424 | 0.0588s |

---

## 5. Findings & Sanity Check
- **Both statistical models decisively beat the Expanding Class Frequency baseline:** Dixon-Coles achieves pooled RPS **0.2044** ($\Delta = -0.02516$, 95% CI `[-0.03109, -0.01929]`) and Elo achieves pooled RPS **0.1980** ($\Delta = -0.03157$, 95% CI `[-0.03771, -0.02510]`), compared to Expanding Class Frequency at **0.2296**. Both 95% bootstrap intervals exclude zero.
- **Neither model beats the bookmaker benchmarks (as expected for goals/results-only models):** Bet365 (RPS **0.1931**) and Pinnacle (RPS **0.1929**) remain ahead of Dixon-Coles by `+0.01127` RPS (95% CI `[+0.00781, +0.01470]`) and ahead of Elo by `+0.00486` RPS (95% CI `[+0.00258, +0.00708]`). Both 95% intervals exclude zero.
- **Note on Full-History Uniform Weighting (`full_uniform`) and the 2015/16 Anomaly:** Under the `full_uniform` kernel, Dixon-Coles weights a match from `2000/01` equally with a match from the immediately preceding season and keeps team strengths static throughout the target season, whereas Elo updates team ratings sequentially after each matchday ($K = 10.0$). In `2015/16` (Leicester City's title season and Chelsea's collapse), `Dixon-Coles (full_uniform)` essentially ties the `Expanding Class Frequency` baseline on RPS (**0.229075** vs **0.229084**, both **0.2291** at 4 decimal places) and is worse on Log Loss (**1.0953** vs **1.0900**), while Elo reaches **0.2127** RPS. Overall across all 5 seasons, Elo achieves lower pooled RPS than un-decayed full-history Dixon-Coles (**0.1980** vs **0.2044**), directly motivating time-decay sample-weight kernels and shorter rolling windows for Dixon-Coles.