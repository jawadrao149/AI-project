# Baseline & Bookmaker Evaluation Report

## Executive Summary
- **Scope:** Development seasons only (`2013/14` to `2017/18`), totaling **1900 matches** (380 fixtures × 5 seasons).
- **Strict Comparability:** All 6 methods evaluated on the exact same 1,900 matches with zero missingness.
- **Benchmark Isolation:** Odds are external benchmarks only and have never entered feature engineering.
- **Primary Metric:** Ranked Probability Score (RPS) where lower is superior.

---

## 1. Pooled Development Set Performance (2013/14 – 2017/18)
Evaluated across all 1900 completed development fixtures:

| Method | Matches | Log Loss | Brier Score | RPS (Primary) | Accuracy | Macro-F1 |
|---|---|---|---|---|---|---|
| **Uniform (1/3, 1/3, 1/3)** | 1900 | 1.0986 | 0.6667 | **0.2373** | 45.68% | 0.2091 |
| **Expanding Class Frequency** | 1900 | 1.0647 | 0.6432 | **0.2296** | 45.68% | 0.2091 |
| **Always Home (0.98, 0.01, 0.01)** | 1900 | 2.5106 | 1.0543 | **0.4082** | 45.68% | 0.2091 |
| **Bet365 (implied)** | 1900 | 0.9578 | 0.5664 | **0.1931** | 55.47% | 0.4081 |
| **Pinnacle (implied)** | 1900 | 0.9570 | 0.5659 | **0.1929** | 55.32% | 0.4069 |
| **Betbrain Average (implied)** | 1900 | 0.9576 | 0.5664 | **0.1931** | 55.53% | 0.4085 |

---

## 2. Per-Season Performance Breakdown

| Season | Method | Log Loss | Brier Score | RPS | Accuracy | Macro-F1 |
|---|---|---|---|---|---|---|
| 2013/14 | Uniform (1/3, 1/3, 1/3) | 1.0986 | 0.6667 | 0.2436 | 47.11% | 0.2135 |
| 2013/14 | Expanding Class Frequency | 1.0559 | 0.6370 | 0.2354 | 47.11% | 0.2135 |
| 2013/14 | Always Home (0.98, 0.01, 0.01) | 2.4454 | 1.0268 | 0.4127 | 47.11% | 0.2135 |
| 2013/14 | Bet365 (implied) | 0.9308 | 0.5453 | 0.1918 | 60.00% | 0.4335 |
| 2013/14 | Pinnacle (implied) | 0.9298 | 0.5444 | 0.1914 | 60.00% | 0.4335 |
| 2013/14 | Betbrain Average (implied) | 0.9318 | 0.5460 | 0.1920 | 60.26% | 0.4353 |
| 2014/15 | Uniform (1/3, 1/3, 1/3) | 1.0986 | 0.6667 | 0.2370 | 45.26% | 0.2077 |
| 2014/15 | Expanding Class Frequency | 1.0668 | 0.6448 | 0.2299 | 45.26% | 0.2077 |
| 2014/15 | Always Home (0.98, 0.01, 0.01) | 2.5299 | 1.0625 | 0.4113 | 45.26% | 0.2077 |
| 2014/15 | Bet365 (implied) | 0.9708 | 0.5743 | 0.1969 | 53.68% | 0.3931 |
| 2014/15 | Pinnacle (implied) | 0.9707 | 0.5742 | 0.1970 | 53.16% | 0.3889 |
| 2014/15 | Betbrain Average (implied) | 0.9712 | 0.5748 | 0.1971 | 53.68% | 0.3931 |
| 2015/16 | Uniform (1/3, 1/3, 1/3) | 1.0986 | 0.6667 | 0.2308 | 41.32% | 0.1949 |
| 2015/16 | Expanding Class Frequency | 1.0900 | 0.6611 | 0.2291 | 41.32% | 0.1949 |
| 2015/16 | Always Home (0.98, 0.01, 0.01) | 2.7109 | 1.1391 | 0.4315 | 41.32% | 0.1949 |
| 2015/16 | Bet365 (implied) | 1.0352 | 0.6204 | 0.2098 | 47.37% | 0.3538 |
| 2015/16 | Pinnacle (implied) | 1.0340 | 0.6196 | 0.2095 | 47.63% | 0.3558 |
| 2015/16 | Betbrain Average (implied) | 1.0321 | 0.6186 | 0.2091 | 47.37% | 0.3540 |
| 2016/17 | Uniform (1/3, 1/3, 1/3) | 1.0986 | 0.6667 | 0.2409 | 49.21% | 0.2199 |
| 2016/17 | Expanding Class Frequency | 1.0446 | 0.6289 | 0.2277 | 49.21% | 0.2199 |
| 2016/17 | Always Home (0.98, 0.01, 0.01) | 2.3489 | 0.9859 | 0.3846 | 49.21% | 0.2199 |
| 2016/17 | Bet365 (implied) | 0.9065 | 0.5322 | 0.1810 | 61.05% | 0.4491 |
| 2016/17 | Pinnacle (implied) | 0.9061 | 0.5319 | 0.1808 | 60.79% | 0.4473 |
| 2016/17 | Betbrain Average (implied) | 0.9086 | 0.5334 | 0.1814 | 60.79% | 0.4473 |
| 2017/18 | Uniform (1/3, 1/3, 1/3) | 1.0986 | 0.6667 | 0.2344 | 45.53% | 0.2086 |
| 2017/18 | Expanding Class Frequency | 1.0664 | 0.6442 | 0.2258 | 45.53% | 0.2086 |
| 2017/18 | Always Home (0.98, 0.01, 0.01) | 2.5178 | 1.0574 | 0.4010 | 45.53% | 0.2086 |
| 2017/18 | Bet365 (implied) | 0.9455 | 0.5600 | 0.1862 | 55.26% | 0.4089 |
| 2017/18 | Pinnacle (implied) | 0.9446 | 0.5594 | 0.1859 | 55.00% | 0.4068 |
| 2017/18 | Betbrain Average (implied) | 0.9444 | 0.5593 | 0.1859 | 55.53% | 0.4104 |

---

## 3. Bookmaker Overround Analysis
The bookmaker overround $\sum_{j \in \{H, D, A\}} \frac{1}{o_j}$ represents the bookmaker margin. Implied probabilities were extracted via proportional normalisation ($q_i = \frac{1 / o_i}{\text{overround}}$).

| Season | Bookmaker | Matches | Mean Overround | Min Overround | Max Overround | Margin % |
|---|---|---|---|---|---|---|
| 2013/14 | Bet365 | 380 | 1.0262 | 1.0184 | 1.0695 | 2.62% |
| 2013/14 | Pinnacle | 380 | 1.0202 | 1.0162 | 1.0241 | 2.02% |
| 2013/14 | Betbrain_Avg | 380 | 1.0547 | 1.0445 | 1.0628 | 5.47% |
| 2014/15 | Bet365 | 380 | 1.0267 | 1.0170 | 1.0703 | 2.67% |
| 2014/15 | Pinnacle | 380 | 1.0202 | 1.0125 | 1.0251 | 2.02% |
| 2014/15 | Betbrain_Avg | 380 | 1.0495 | 1.0423 | 1.0559 | 4.95% |
| 2015/16 | Bet365 | 380 | 1.0277 | 1.0181 | 1.0703 | 2.77% |
| 2015/16 | Pinnacle | 380 | 1.0203 | 1.0172 | 1.0238 | 2.03% |
| 2015/16 | Betbrain_Avg | 380 | 1.0485 | 1.0424 | 1.0551 | 4.85% |
| 2016/17 | Bet365 | 380 | 1.0295 | 1.0184 | 1.0708 | 2.95% |
| 2016/17 | Pinnacle | 380 | 1.0205 | 1.0151 | 1.0324 | 2.05% |
| 2016/17 | Betbrain_Avg | 380 | 1.0422 | 1.0357 | 1.0491 | 4.22% |
| 2017/18 | Bet365 | 380 | 1.0311 | 1.0169 | 1.0721 | 3.11% |
| 2017/18 | Pinnacle | 380 | 1.0206 | 1.0166 | 1.0454 | 2.06% |
| 2017/18 | Betbrain_Avg | 380 | 1.0451 | 1.0388 | 1.0538 | 4.51% |

---

## 4. Paired Statistical Significance (95% Bootstrap Confidence Intervals)
Match-level bootstrap paired difference tests (2,000 resamples with project seed 42) on per-match RPS:

1. **Expanding Class Frequency minus Bet365 (Naive Baseline vs Market):**
   - Mean difference (RPS): **+0.03643**
   - 95% Bootstrap CI: **[+0.02971, +0.04323]**
   - *Interpretation:* The 95% CI is strictly positive, confirming that Bet365 drastically outperforms the unconditional historical frequency baseline with overwhelming statistical significance ($p < 0.001$).

2. **Bet365 minus Pinnacle (Retail vs Sharp Market Maker):**
   - Mean difference (RPS): **+0.00021**
   - 95% Bootstrap CI: **[-0.00005, +0.00048]**
   - *Interpretation:* The 95% CI contains zero (crosses zero), indicating that while Pinnacle holds a marginal nominal advantage (+0.00021 in RPS and lower overround), the difference between Bet365 and Pinnacle is statistically indistinguishable at the 95% confidence level across development seasons.

---

## 5. Commentary & Key Findings

### Which baseline is strongest?
- **Expanding Class Frequency** is the strongest naive baseline (RPS 0.2296, Log Loss 1.0647, Brier 0.6432), decisively beating Uniform (RPS 0.2373, Log Loss 1.0986). It exploits the persistent home advantage (~46% H, 26% D, 28% A) available prior to each season.
- **Always Home** serves as a catastrophic anchor (RPS 0.4082, Log Loss 2.5106), demonstrating how severely overconfident miscalibration is penalized by strictly proper scoring rules.

### How large is the gap to bookmakers?
- The gap between the best naive baseline (Expanding Frequency, RPS 0.2296) and the bookmaker consensus (Bet365, RPS 0.1931) is **+0.0365 RPS**.
- In terms of Accuracy, naive baselines achieve 45.68% (predicting Home for all matches), while bookmakers achieve ~55.4% accuracy, representing an ~9.8 percentage point accuracy edge.

### Does Pinnacle beat Bet365?
- **Pinnacle** exhibits a marginally sharper RPS (0.1929 vs 0.1931) and slightly lower Log Loss (0.9570 vs 0.9578).
- Pinnacle operates with significantly tighter theoretical margins (mean overround **1.0203**, ~2.0% juice) compared to Bet365 (**1.0286**, ~2.9% juice) and Betbrain Average (**1.0478**, ~4.8% juice).
- However, after proportional normalisation, the 95% paired bootstrap CI on RPS difference (Bet365 minus Pinnacle) is **[-0.00005, +0.00048]**. Because this interval contains zero, Pinnacle's lead is **not statistically significant** over the 1,900 development fixtures.

### Target Benchmark for Competitive Machine Learning Models
- **Lower Floor:** Must convincingly beat Expanding Class Frequency (RPS < 0.2296, Log Loss < 1.0647). Any model above this threshold has learned no meaningful match-specific signal.
- **Competitive Target:** A well-calibrated machine learning ensemble (Dixon-Coles + LightGBM / Ordered Logit) should aim to achieve an **RPS between 0.1950 and 0.2050**.
- **Ceiling (Market Efficiency):** Bookmakers (RPS ~0.1930) represent the near-efficient market frontier. Matching or approaching ~0.1930 without market odds as inputs would indicate state-of-the-art predictive performance.