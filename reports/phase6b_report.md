# Phase 6b Evaluation Report: Calibration and Confidence Analysis on Development Seasons

## Executive Summary
- **Evaluation Scope:** Development seasons (`2013/14` to `2017/18`, **1,900 matches**), evaluating post-hoc temperature scaling and confidence measures for the headline `simple_average` ensemble combiner (calibrated predictions saved across `2011/12` to `2017/18` in `data/predictions/ladder_calibrated.parquet`, **2,660 rows**).
- **Pre-Registered Calibration Rule Outcome (`configs/calibration_rule.yaml` -> `configs/chosen_calibration.yaml`):** Decision = **`uncalibrated`** (headline kernel remains **`simple_average`**). Retained uncalibrated headline 'simple_average' (pooled dev log loss 0.970394 vs temperature-scaled 0.970991): paired bootstrap 95% CI [-0.000007, +0.001185] of (calibrated minus uncalibrated log loss, mean diff +0.000597) does not lie strictly below zero.
- **Fitted Temperature $T$ Across Development Seasons:** Range **`0.9620` to `1.0219`** (mean **`0.9881`**), indicating that the uncalibrated equal-weight ensemble (`simple_average`) is already tightly calibrated near $T = 1.0$.
- **Generated Figures:** `reports/figures/reliability_H.png`, `reports/figures/reliability_D.png`, `reports/figures/reliability_A.png`, and `reports/figures/accuracy_coverage.png`.
- **Total Experiment Runtime:** **6.20s**.

---

## 1. Temperature Scaling Calibration & Pre-Registered Rule Execution

### 1.1 Fitted Temperature $T$ per Target Season (`2011/12` to `2017/18`)
For each target season $t$, temperature $T > 0$ (optimised via $u = \log T$) is fitted strictly on `simple_average` predictions and outcomes from earlier meta-training seasons (`2010/11` to $t-1$):

| Target Season | Split | Meta-Train Range | Meta Matches | Fitted Temperature $T$ | $\log(T)$ | Meta-Train Log Loss (Uncalibrated) | Meta-Train Log Loss (Temp-Scaled) |
|---|---|---|---|---|---|---|---|
| `2011/12` | Pre-Dev | `2010/11–2010/11` | 380 | **`1.1488`** | `+0.1387` | `1.0114` | `1.0097` |
| `2012/13` | Pre-Dev | `2010/11–2011/12` | 760 | **`1.0776`** | `+0.0748` | `1.0010` | `1.0005` |
| `2013/14` | **Development** | `2010/11–2012/13` | 1140 | **`1.0219`** | `+0.0216` | `0.9920` | `0.9920` |
| `2014/15` | **Development** | `2010/11–2013/14` | 1520 | **`0.9636`** | `-0.0371` | `0.9789` | `0.9788` |
| `2015/16` | **Development** | `2010/11–2014/15` | 1900 | **`0.9802`** | `-0.0200` | `0.9803` | `0.9803` |
| `2016/17` | **Development** | `2010/11–2015/16` | 2280 | **`1.0130`** | `+0.0130` | `0.9897` | `0.9896` |
| `2017/18` | **Development** | `2010/11–2016/17` | 2660 | **`0.9620`** | `-0.0387` | `0.9813` | `0.9811` |

### 1.2 Uncalibrated vs Temperature-Scaled Pooled Development Performance (`2013/14`–`2017/18`, 1,900 Matches)

| Method | Kernel | Matches | Log Loss (Selection Metric) | Brier Score | RPS (Primary) | Accuracy | Macro-F1 |
|---|---|---|---|---|---|---|---|
| **Headline Ensemble (Uncalibrated)** | `simple_average` | 1900 | **0.9704** (`0.970394`) | 0.5753 (`0.575338`) | **0.1970** (`0.196983`) | 54.42% | 0.3956 |
| **Headline Ensemble (Temperature-Scaled)** | `simple_average_temp` | 1900 | **0.9710** (`0.970991`) | 0.5757 (`0.575728`) | **0.1971** (`0.197136`) | 54.42% | 0.3956 |
| **Bet365 Implied Benchmark (Reference)** | `market` | 1900 | **0.9578** (`0.957772`) | 0.5664 (`0.566438`) | **0.1931** (`0.193141`) | 55.47% | 0.4081 |

### 1.3 Paired Bootstrap 95% Confidence Intervals (`Calibrated minus Uncalibrated`, 1,900 Development Matches)

| Metric Comparison (`simple_average_temp minus simple_average`) | Mean Difference | 95% Bootstrap CI | Entirely $< 0$? | Adopted by Rule? |
|---|---|---|---|---|
| **Log Loss (Pre-Registered Selection Metric)** | `+0.000597` | `[-0.000007, +0.001185]` | No | **Not Adopted (Keep Uncalibrated)** |
| **Ranked Probability Score (RPS)** | `+0.000154` | `[-0.000009, +0.000310]` | No | — |
| **Brier Score** | `+0.000390` | `[+0.000002, +0.000759]` | No | — |

---

## 2. Reliability & Calibration Analysis Across Classes (H, D, A)

### 2.1 Expected Calibration Error (ECE) & Brier Reliability Component Summary (10 Equal-Count Bins, 190 Matches/Bin)
For each class $c \in \{H, D, A\}$, the 1,900 development matches are partitioned into 10 equal-count decile bins ($n_b = 190$ matches per bin) ordered by predicted probability $p_c$. Expected Calibration Error is $\text{ECE}_c = \sum_{b=1}^{10} \frac{n_b}{N} |\bar{p}_{b,c} - \bar{o}_{b,c}|$ and the Brier reliability component is $\text{REL}_c = \sum_{b=1}^{10} \frac{n_b}{N} (\bar{p}_{b,c} - \bar{o}_{b,c})^2$:

| Method | Home Win ($H$) ECE | Draw ($D$) ECE | Away Win ($A$) ECE | Mean 3-Class ECE | $H$ Brier REL | $D$ Brier REL | $A$ Brier REL | Total 3-Class Brier REL |
|---|---|---|---|---|---|---|---|---|
| **Headline Ensemble Uncalibrated (`simple_average`)** | `0.0282` | `0.0112` | `0.0345` | **`0.0247`** | `0.00096` | `0.00019` | `0.00219` | **`0.00334`** |
| **Headline Ensemble Temp-Scaled (`simple_average_temp`)** | `0.0235` | `0.0226` | `0.0343` | **`0.0268`** | `0.00074` | `0.00069` | `0.00228` | **`0.00371`** |
| **Bet365 Implied Benchmark (`market`)** | `0.0190` | `0.0292` | `0.0266` | **`0.0249`** | `0.00055` | `0.00114` | `0.00100` | **`0.00269`** |

### 2.1b ECE Noise Floor Under Perfect Calibration (2,000 Simulated Outcome Sets per Method)
Because finite-sample 10-bin empirical frequencies exhibit binomial sampling noise even when a forecaster is perfectly calibrated, we simulate `2,000` synthetic outcome sets of $N = 1,900$ matches drawn directly from each method's own predicted probabilities (`seed = 42`) and compute the per-class and 3-class mean ECE for each simulation:

| Method | Class / Metric | Observed ECE | Perfect-Calibration Sim Mean ECE | Perfect-Calibration 95% Range (`[2.5%, 97.5%]`) | 95% Range Width | Observed Inside 95% Range? |
|---|---|---|---|---|---|---|
| **Headline Ensemble Uncalibrated (`simple_average`)** | Home Win ($H$) | **`0.0282`** | `0.0270` | `[0.0154, 0.0401]` | `0.0246` | **Yes (Inside Noise Floor)** |
| **Headline Ensemble Uncalibrated (`simple_average`)** | Draw ($D$) | **`0.0112`** | `0.0248` | `[0.0142, 0.0369]` | `0.0227` | No (Below 95% Range) |
| **Headline Ensemble Uncalibrated (`simple_average`)** | Away Win ($A$) | **`0.0345`** | `0.0244` | `[0.0139, 0.0373]` | `0.0234` | **Yes (Inside Noise Floor)** |
| **Headline Ensemble Uncalibrated (`simple_average`)** | **Mean 3-Class ECE** | **`0.0247`** | `0.0254` | `[0.0184, 0.0335]` | `0.0151` | **Yes (Inside Noise Floor)** |
| **Headline Ensemble Temp-Scaled (`simple_average_temp`)** | Home Win ($H$) | **`0.0235`** | `0.0267` | `[0.0151, 0.0397]` | `0.0246` | **Yes (Inside Noise Floor)** |
| **Headline Ensemble Temp-Scaled (`simple_average_temp`)** | Draw ($D$) | **`0.0226`** | `0.0248` | `[0.0142, 0.0372]` | `0.0230` | **Yes (Inside Noise Floor)** |
| **Headline Ensemble Temp-Scaled (`simple_average_temp`)** | Away Win ($A$) | **`0.0343`** | `0.0242` | `[0.0139, 0.0365]` | `0.0226` | **Yes (Inside Noise Floor)** |
| **Headline Ensemble Temp-Scaled (`simple_average_temp`)** | **Mean 3-Class ECE** | **`0.0268`** | `0.0253` | `[0.0179, 0.0332]` | `0.0153` | **Yes (Inside Noise Floor)** |
| **Bet365 Implied Benchmark (`market`)** | Home Win ($H$) | **`0.0190`** | `0.0263` | `[0.0149, 0.0393]` | `0.0244` | **Yes (Inside Noise Floor)** |
| **Bet365 Implied Benchmark (`market`)** | Draw ($D$) | **`0.0292`** | `0.0248` | `[0.0139, 0.0377]` | `0.0238` | **Yes (Inside Noise Floor)** |
| **Bet365 Implied Benchmark (`market`)** | Away Win ($A$) | **`0.0266`** | `0.0243` | `[0.0138, 0.0367]` | `0.0229` | **Yes (Inside Noise Floor)** |
| **Bet365 Implied Benchmark (`market`)** | **Mean 3-Class ECE** | **`0.0249`** | `0.0251` | `[0.0179, 0.0331]` | `0.0152` | **Yes (Inside Noise Floor)** |

- **Noise-Floor Interpretation:** Under perfect calibration on $N = 1,900$ matches (190 matches/bin), the expected 3-class mean ECE is **`0.0254`** (95% range **`[0.0184, 0.0335]`**, width **`0.0151`**) for the uncalibrated ensemble, **`0.0253`** (`[0.0179, 0.0332]`, width `0.0153`) for the temperature-scaled ensemble, and **`0.0251`** (`[0.0179, 0.0331]`, width `0.0152`) for Bet365. Observed 3-class mean ECEs (`0.0247` uncalibrated, `0.0268` temperature-scaled, and `0.0249` Bet365) all lie inside their respective 95% perfect-calibration ranges! 11 of 12 cells lie inside (or below) the 95% perfect-calibration upper bound; the only cell(s) outside `[2.5%, 97.5%]` are: `uncalibrated` `D` (observed `0.0112` vs 95% range `[0.0142, 0.0369]`). Because the maximum difference in 3-class mean ECE across all three methods is only **`0.0021`**—well smaller than the 95% perfect-calibration sampling range width (`0.0151`)—**differences in ECE between methods smaller than this noise-floor range are not statistically meaningful**.

### 2.2 Predicted Draw Probability Distribution (`P(Draw)` Clustering vs Observed Draw Frequency)
Across the 1,900 development matches, the observed draw frequency is **`0.2426`** (`24.26%`). Because draw probabilities in football cluster tightly between heavy-mismatch fixtures and evenly matched fixtures, the table below reports the full percentile spread of $P(\text{Draw})$:

| Method | Min $P(D)$ | 5th Percentile | 50th Percentile (Median) | 95th Percentile | Max $P(D)$ | Mean Predicted $P(D)$ | Observed Draw Rate |
|---|---|---|---|---|---|---|---|
| **Ensemble Uncalibrated (`simple_average`)** | `0.1061` | `0.1597` | **`0.2622`** | `0.2969` | `0.3293` | `0.2489` | **`0.2426`** |
| **Ensemble Temp-Scaled (`simple_average_temp`)** | `0.0991` | `0.1564` | **`0.2611`** | `0.2971` | `0.3294` | `0.2476` | **`0.2426`** |
| **Bet365 Implied Benchmark (`market`)** | `0.0745` | `0.1394` | **`0.2687`** | `0.3011` | `0.3252` | `0.2487` | **`0.2426`** |

### 2.3 10-Bin Reliability Table — Home Win (H) (Figure: `reports/figures/reliability_H.png`)
| Decile Bin | Count | Uncal Mean Pred | Uncal Obs Freq | Uncal $|\text{Gap}|$ | Temp-Scaled Mean Pred | Temp-Scaled Obs Freq | Temp-Scaled $|\text{Gap}|$ | Bet365 Mean Pred | Bet365 Obs Freq | Bet365 $|\text{Gap}|$ |
|---|---|---|---|---|---|---|---|---|---|---|
| Bin 1 | 190 | `0.1849` | `0.1684` | `0.0165` | `0.1831` | `0.1684` | `0.0147` | `0.1352` | `0.1526` | `0.0175` |
| Bin 2 | 190 | `0.2573` | `0.2053` | `0.0520` | `0.2563` | `0.2053` | `0.0510` | `0.2166` | `0.2316` | `0.0149` |
| Bin 3 | 190 | `0.3368` | `0.3053` | `0.0315` | `0.3368` | `0.3053` | `0.0315` | `0.3068` | `0.3053` | `0.0016` |
| Bin 4 | 190 | `0.3940` | `0.4158` | `0.0218` | `0.3948` | `0.4158` | `0.0210` | `0.3719` | `0.3526` | `0.0193` |
| Bin 5 | 190 | `0.4348` | `0.4158` | `0.0190` | `0.4359` | `0.4263` | `0.0096` | `0.4137` | `0.3895` | `0.0242` |
| Bin 6 | 190 | `0.4777` | `0.4947` | `0.0170` | `0.4792` | `0.4789` | `0.0003` | `0.4585` | `0.5105` | `0.0520` |
| Bin 7 | 190 | `0.5213` | `0.4947` | `0.0266` | `0.5242` | `0.5000` | `0.0242` | `0.5105` | `0.5263` | `0.0158` |
| Bin 8 | 190 | `0.5848` | `0.5579` | `0.0269` | `0.5881` | `0.5632` | `0.0249` | `0.5800` | `0.5895` | `0.0095` |
| Bin 9 | 190 | `0.6800` | `0.7316` | `0.0516` | `0.6824` | `0.7211` | `0.0386` | `0.6905` | `0.7211` | `0.0306` |
| Bin 10 | 190 | `0.7593` | `0.7789` | `0.0196` | `0.7652` | `0.7842` | `0.0190` | `0.7944` | `0.7895` | `0.0049` |

### 2.4 10-Bin Reliability Table — Draw (D) (Figure: `reports/figures/reliability_D.png`)
| Decile Bin | Count | Uncal Mean Pred | Uncal Obs Freq | Uncal $|\text{Gap}|$ | Temp-Scaled Mean Pred | Temp-Scaled Obs Freq | Temp-Scaled $|\text{Gap}|$ | Bet365 Mean Pred | Bet365 Obs Freq | Bet365 $|\text{Gap}|$ |
|---|---|---|---|---|---|---|---|---|---|---|
| Bin 1 | 190 | `0.1563` | `0.1263` | `0.0300` | `0.1529` | `0.1316` | `0.0213` | `0.1382` | `0.1579` | `0.0197` |
| Bin 2 | 190 | `0.1952` | `0.1789` | `0.0163` | `0.1933` | `0.1632` | `0.0301` | `0.1862` | `0.1316` | `0.0546` |
| Bin 3 | 190 | `0.2256` | `0.2211` | `0.0045` | `0.2239` | `0.2526` | `0.0287` | `0.2229` | `0.1895` | `0.0334` |
| Bin 4 | 190 | `0.2463` | `0.2526` | `0.0063` | `0.2448` | `0.2158` | `0.0290` | `0.2456` | `0.1947` | `0.0509` |
| Bin 5 | 190 | `0.2577` | `0.2474` | `0.0104` | `0.2564` | `0.2579` | `0.0015` | `0.2598` | `0.2368` | `0.0229` |
| Bin 6 | 190 | `0.2664` | `0.2632` | `0.0033` | `0.2654` | `0.2737` | `0.0083` | `0.2719` | `0.2684` | `0.0035` |
| Bin 7 | 190 | `0.2739` | `0.2632` | `0.0107` | `0.2731` | `0.2579` | `0.0152` | `0.2794` | `0.2684` | `0.0110` |
| Bin 8 | 190 | `0.2807` | `0.2684` | `0.0123` | `0.2801` | `0.2474` | `0.0327` | `0.2870` | `0.3263` | `0.0393` |
| Bin 9 | 190 | `0.2877` | `0.3053` | `0.0176` | `0.2875` | `0.3368` | `0.0493` | `0.2933` | `0.3053` | `0.0120` |
| Bin 10 | 190 | `0.2989` | `0.3000` | `0.0011` | `0.2988` | `0.2895` | `0.0093` | `0.3029` | `0.3474` | `0.0445` |

### 2.5 10-Bin Reliability Table — Away Win (A) (Figure: `reports/figures/reliability_A.png`)
| Decile Bin | Count | Uncal Mean Pred | Uncal Obs Freq | Uncal $|\text{Gap}|$ | Temp-Scaled Mean Pred | Temp-Scaled Obs Freq | Temp-Scaled $|\text{Gap}|$ | Bet365 Mean Pred | Bet365 Obs Freq | Bet365 $|\text{Gap}|$ |
|---|---|---|---|---|---|---|---|---|---|---|
| Bin 1 | 190 | `0.0832` | `0.0947` | `0.0116` | `0.0808` | `0.0895` | `0.0087` | `0.0661` | `0.0579` | `0.0082` |
| Bin 2 | 190 | `0.1226` | `0.1000` | `0.0226` | `0.1213` | `0.1000` | `0.0213` | `0.1127` | `0.1368` | `0.0242` |
| Bin 3 | 190 | `0.1768` | `0.2158` | `0.0390` | `0.1750` | `0.2211` | `0.0460` | `0.1725` | `0.1684` | `0.0040` |
| Bin 4 | 190 | `0.2164` | `0.2211` | `0.0047` | `0.2150` | `0.2158` | `0.0008` | `0.2186` | `0.2316` | `0.0130` |
| Bin 5 | 190 | `0.2471` | `0.2263` | `0.0208` | `0.2461` | `0.2316` | `0.0146` | `0.2580` | `0.2316` | `0.0264` |
| Bin 6 | 190 | `0.2807` | `0.2316` | `0.0491` | `0.2802` | `0.2316` | `0.0486` | `0.2942` | `0.2632` | `0.0310` |
| Bin 7 | 190 | `0.3185` | `0.3263` | `0.0078` | `0.3183` | `0.3263` | `0.0081` | `0.3349` | `0.2842` | `0.0507` |
| Bin 8 | 190 | `0.3807` | `0.3632` | `0.0176` | `0.3812` | `0.3579` | `0.0233` | `0.4062` | `0.3789` | `0.0272` |
| Bin 9 | 190 | `0.4741` | `0.5895` | `0.1154` | `0.4757` | `0.5947` | `0.1191` | `0.5222` | `0.5842` | `0.0620` |
| Bin 10 | 190 | `0.5803` | `0.6368` | `0.0565` | `0.5843` | `0.6368` | `0.0525` | `0.6495` | `0.6684` | `0.0189` |

---

## 3. Confidence & Epistemic Disagreement Analysis

### 3.1 Pooled & Per-Season Spearman Rank Correlations with 95% Bootstrap Confidence Intervals
> **Uncertainty Caveat:** Match-level bootstrap confidence intervals treat the 1,900 development matches as independent and therefore understate uncertainty due to within-season team correlation. To verify that relationships are not single-season artifacts, the table below reports both the pooled 95% bootstrap CI and the separate Spearman correlation within each of the 5 development seasons:

| Method | Confidence Measure | Target Outcome | Pooled Spearman $\rho$ | 95% Bootstrap CI | Excludes Zero? | `2013/14` $\rho$ | `2014/15` $\rho$ | `2015/16` $\rho$ | `2016/17` $\rho$ | `2017/18` $\rho$ | Seasons Matching Expected Sign |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Ensemble** | `max_prob` | Per-Match RPS | **`-0.4358`** | `[-0.4817, -0.3857]` | **Yes** | `-0.4932` | `-0.4013` | `-0.3270` | `-0.5133` | `-0.4415` | **`5 / 5`** |
| **Ensemble** | `entropy` | Per-Match RPS | **`+0.4361`** | `[+0.3883, +0.4844]` | **Yes** | `+0.4917` | `+0.4008` | `+0.3316` | `+0.5144` | `+0.4415` | **`5 / 5`** |
| **Ensemble** | `disagreement` | Per-Match RPS | **`+0.0516`** | `[+0.0069, +0.0968]` | **Yes** | `+0.0736` | `+0.1266` | `+0.0446` | `-0.0278` | `+0.0171` | **`4 / 5`** |
| **Ensemble** | `max_prob` | Correct Prediction (Accuracy) | **`+0.2582`** | `[+0.2176, +0.3002]` | **Yes** | `+0.2429` | `+0.2669` | `+0.2632` | `+0.2638` | `+0.2601` | **`5 / 5`** |
| **Bet365** | `max_prob` | Per-Match RPS | **`-0.4560`** | `[-0.5014, -0.4077]` | **Yes** | `-0.4912` | `-0.4536` | `-0.3127` | `-0.5168` | `-0.4727` | **`5 / 5`** |
| **Bet365** | `entropy` | Per-Match RPS | **`+0.4562`** | `[+0.4087, +0.5034]` | **Yes** | `+0.4934` | `+0.4523` | `+0.3173` | `+0.5160` | `+0.4735` | **`5 / 5`** |
| **Bet365** | `max_prob` | Correct Prediction (Accuracy) | **`+0.2756`** | `[+0.2330, +0.3185]` | **Yes** | `+0.2499` | `+0.2930` | `+0.2357` | `+0.2678` | `+0.2949` | **`5 / 5`** |

### 3.2 Five Equal-Count Quintile Bins (380 Matches/Bin) by Confidence Measure

#### Ensemble — Quintiles by `max_prob`
| Quintile Bin | Matches | Measure Range (`[Min, Max]`) | Mean Measure | Mean RPS | Accuracy |
|---|---|---|---|---|---|
| Q1 | 380 | `[0.3494, 0.4176]` | `0.3885` | **`0.2264`** | **36.58%** |
| Q2 | 380 | `[0.4176, 0.4774]` | `0.4476` | **`0.2135`** | **47.63%** |
| Q3 | 380 | `[0.4776, 0.5356]` | `0.5053` | **`0.2069`** | **53.68%** |
| Q4 | 380 | `[0.5363, 0.6443]` | `0.5826` | **`0.1992`** | **58.95%** |
| Q5 | 380 | `[0.6443, 0.8426]` | `0.7208` | **`0.1388`** | **75.26%** |

#### Ensemble — Quintiles by `entropy`
| Quintile Bin | Matches | Measure Range (`[Min, Max]`) | Mean Measure | Mean RPS | Accuracy |
|---|---|---|---|---|---|
| Q1 | 380 | `[0.5337, 0.8894]` | `0.7699` | **`0.1371`** | **75.79%** |
| Q2 | 380 | `[0.8902, 1.0099]` | `0.9624` | **`0.2001`** | **58.68%** |
| Q3 | 380 | `[1.0100, 1.0529]` | `1.0338` | **`0.2078`** | **53.42%** |
| Q4 | 380 | `[1.0530, 1.0823]` | `1.0692` | **`0.2146`** | **47.63%** |
| Q5 | 380 | `[1.0823, 1.0972]` | `1.0895` | **`0.2253`** | **36.58%** |

#### Ensemble — Quintiles by `disagreement`
| Quintile Bin | Matches | Measure Range (`[Min, Max]`) | Mean Measure | Mean RPS | Accuracy |
|---|---|---|---|---|---|
| Q1 | 380 | `[0.0072, 0.0260]` | `0.0206` | **`0.1953`** | **52.89%** |
| Q2 | 380 | `[0.0260, 0.0336]` | `0.0298` | **`0.1931`** | **57.11%** |
| Q3 | 380 | `[0.0336, 0.0419]` | `0.0376` | **`0.1908`** | **55.00%** |
| Q4 | 380 | `[0.0419, 0.0556]` | `0.0483` | **`0.2010`** | **53.95%** |
| Q5 | 380 | `[0.0557, 0.1530]` | `0.0740` | **`0.2047`** | **53.16%** |

#### Bet365 — Quintiles by `max_prob`
| Quintile Bin | Matches | Measure Range (`[Min, Max]`) | Mean Measure | Mean RPS | Accuracy |
|---|---|---|---|---|---|
| Q1 | 380 | `[0.3414, 0.4094]` | `0.3825` | **`0.2205`** | **38.16%** |
| Q2 | 380 | `[0.4094, 0.4752]` | `0.4423` | **`0.2147`** | **46.05%** |
| Q3 | 380 | `[0.4755, 0.5583]` | `0.5148` | **`0.2155`** | **52.11%** |
| Q4 | 380 | `[0.5594, 0.6730]` | `0.6063` | **`0.1797`** | **65.79%** |
| Q5 | 380 | `[0.6742, 0.8970]` | `0.7529` | **`0.1354`** | **75.26%** |

#### Bet365 — Quintiles by `entropy`
| Quintile Bin | Matches | Measure Range (`[Min, Max]`) | Mean Measure | Mean RPS | Accuracy |
|---|---|---|---|---|---|
| Q1 | 380 | `[0.3924, 0.8472]` | `0.7100` | **`0.1349`** | **75.53%** |
| Q2 | 380 | `[0.8472, 0.9876]` | `0.9329` | **`0.1801`** | **65.53%** |
| Q3 | 380 | `[0.9876, 1.0537]` | `1.0248` | **`0.2156`** | **52.37%** |
| Q4 | 380 | `[1.0540, 1.0858]` | `1.0717` | **`0.2151`** | **46.32%** |
| Q5 | 380 | `[1.0858, 1.0980]` | `1.0915` | **`0.2199`** | **37.63%** |

### 3.3 Accuracy–Coverage Curve by `max_prob` (Figure: `reports/figures/accuracy_coverage.png`)
Classification accuracy and mean RPS among the top $k\%$ most confident development matches ordered by `max_prob` descending ($k \in \{100, 80, 60, 40, 20\}$):

| Coverage Top $k\%$ | Matches ($N$) | Ensemble Min `max_prob` | Ensemble Accuracy | Ensemble 95% Bootstrap CI | Ensemble Mean RPS | Bet365 Min `max_prob` | Bet365 Accuracy | Bet365 95% Bootstrap CI | Bet365 Mean RPS |
|---|---|---|---|---|---|---|---|---|---|
| **Top 100%** | 1900 | `0.3494` | **54.42%** | `[52.26%, 56.68%]` | `0.1970` | `0.3414` | **55.47%** | `[53.16%, 57.69%]` | `0.1931` |
| **Top 80%** | 1520 | `0.4176` | **58.88%** | `[56.32%, 61.45%]` | `0.1896` | `0.4094` | **60.00%** | `[57.57%, 62.43%]` | `0.1864` |
| **Top 60%** | 1140 | `0.4776` | **62.63%** | `[59.82%, 65.35%]` | `0.1817` | `0.4755` | **64.39%** | `[61.49%, 67.19%]` | `0.1769` |
| **Top 40%** | 760 | `0.5363` | **67.11%** | `[63.68%, 70.39%]` | `0.1690` | `0.5594` | **70.53%** | `[67.37%, 73.68%]` | `0.1575` |
| **Top 20%** | 380 | `0.6443` | **75.26%** | `[71.05%, 79.47%]` | `0.1388` | `0.6742` | **75.26%** | `[71.05%, 79.74%]` | `0.1354` |

### 3.4 Does Base-Learner `disagreement` Add Information Beyond `max_prob`? (OLS Regression)
Ordinary Least Squares (OLS) regression of per-match RPS on standardised `max_prob` ($z_1$) and standardised `disagreement` ($z_2$) across the 1,900 development matches:
$$\text{RPS}_i = \beta_0 + \beta_{\text{max\_prob}} z(\text{max\_prob}_i) + \beta_{\text{disagreement}} z(\text{disagreement}_i) + \varepsilon_i$$

| Predictor (Standardised to Mean 0, SD 1) | OLS Coefficient $\hat{\beta}$ | 95% Bootstrap CI | Interval Excludes Zero? |
|---|---|---|---|
| **Intercept ($\beta_0$, Mean RPS)** | `0.19698` | `[0.19099, 0.20332]` | **Yes** |
| **Standardised `max_prob` ($\beta_{\text{max\_prob}}$)** | **`-0.03033`** | `[-0.03676, -0.02321]` | **Yes** |
| **Standardised `disagreement` ($\beta_{\text{disagreement}}$)** | **`-0.00015`** | `[-0.00538, +0.00521]` | No (Adds Nothing Beyond max_prob) |

- **Model Fit & Collinearity:** Univariate $R^2$ (`max_prob` only) = **`0.05159`**, Joint $R^2$ (`max_prob` + `disagreement`) = **`0.05159`** ($\Delta R^2 = +0.000001$). Pearson correlation between `max_prob` and `disagreement` is **`-0.1250`**.
- **Plain Conclusion on `disagreement`:** **Base-learner `disagreement` adds nothing statistically detectable beyond `max_prob` for predicting per-match RPS.** Once `max_prob` is controlled for ($\hat{\beta}_{\text{max\_prob}} = -0.03033$, 95% CI `[-0.03676, -0.02321]`), the partial slope on `disagreement` is `-0.00015` with a 95% bootstrap confidence interval `[-0.00538, +0.00521]` that spans zero and changes $R^2$ by only `+0.000001`.

---

## 4. Plain-Language Findings Backed by Intervals & Hypotheses
1. **Post-Hoc Temperature Scaling Does Not Improve Upon the Uncalibrated `simple_average` Ensemble:** On the 1,900 development matches, temperature scaling changes pooled log loss from `0.9704` to `0.9710` ($\Delta = +0.000597$, 95% CI `[-0.000007, +0.001185]`) and RPS from `0.1970` to `0.1971` ($\Delta = +0.000154$, 95% CI `[-0.000009, +0.000310]`). Because the 95% interval for `(calibrated minus uncalibrated)` log loss does not lie below zero, the pre-registered rule retains the **uncalibrated `simple_average`** combiner. **Hypothesis:** Each of the five base learners is already fitted by log-likelihood / cross-entropy with strong L2 or leaf-size regularisation, and averaging five calibrated simplex vectors naturally dampens extreme probabilities (yielding fitted temperatures $T \in [0.9620, 1.0219]$ close to $1.0$).
2. **Pre-Registered Confidence Claims for `entropy` and `max_prob` Are Strongly Supported Across All 5 Seasons:** Higher `entropy` is strongly associated with larger per-match RPS (pooled Spearman $\rho = +0.4361$, 95% CI `[+0.3883, +0.4844]`, positive in `5/5` development seasons), and higher `max_prob` is strongly associated with lower per-match RPS ($\rho = -0.4358$, 95% CI `[-0.4817, -0.3857]`, negative in `5/5` seasons) and higher classification accuracy ($\rho = +0.2582$, 95% CI `[+0.2176, +0.3002]`, positive in `5/5` seasons). Filtering from 100% coverage to the top 20% most confident matches (`max_prob >= 0.6443`, $N = 380$) increases ensemble accuracy from **54.42%** (`[52.26%, 56.68%]`) to **75.26%** (`[71.05%, 79.47%]`), closely tracking Bet365 (**55.47%** at 100% coverage to **75.26%** at top 20% coverage).
3. **Base-Learner `disagreement` Shows Only a Weak Univariate Link With RPS and Adds Nothing Beyond `max_prob`:** Univariately, `disagreement` has a small positive Spearman correlation with per-match RPS ($\rho = +0.0516$, 95% CI `[+0.0069, +0.0968]`, positive in `4/5` dev seasons), nearly an order of magnitude weaker than `entropy` ($\rho = +0.4361$). Furthermore, in the joint OLS regression controlling for `max_prob`, the standardized partial slope on `disagreement` collapses to `-0.00015` (95% CI `[-0.00538, +0.00521]`, spanning zero; $\Delta R^2 = +0.000001$). Thus, **base-learner `disagreement` adds no predictive information about match error beyond `max_prob`**. **Hypothesis:** What little univariate association `disagreement` has with per-match RPS arises from its modest negative correlation with `max_prob` ($r = -0.1250$); in addition, in lopsided fixtures where all five base learners agree on the favoured winner, architectural differences between statistical ratings (`Dixon-Coles`, `Elo`) and tree/linear shot-form models still produce non-zero total variation spread around the favourite's win probability even though realized match error is low, so outcome entropy (`entropy` / `max_prob`) dominates match-level predictability.