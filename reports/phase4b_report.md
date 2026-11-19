# Phase 4b Evaluation Report: Machine-Learning Base Models & Diagnostics

## Executive Summary
- **Evaluation Scope:** Development seasons (`2013/14` to `2017/18`), totaling **1900 matches** (380 matches × 5 seasons).
- **Protocol & Kernel:** Expanding walk-forward window (`full_uniform`), training on all seasons strictly prior to each target development season.
- **Predictions Artifact:** Validated and saved to `data/predictions/dev_phase4b.parquet` (5700 rows across 3 ML models × 1900 matches; statistical model predictions reside in `data/predictions/dev_phase4a.parquet`).
- **Total Runtime:** **11.27s** (5-season fit times: Logistic Regression **0.132s**, Random Forest **4.283s**, LightGBM **3.742s**).

---

## 1. Pooled Development Set Performance (2013/14 – 2017/18)
Evaluated on the identical 1900 development matches across all five base models, baseline, and bookmaker benchmarks:

| Method | Kernel | Matches | Log Loss | Brier Score | RPS (Primary) | Accuracy | Macro-F1 |
|---|---|---|---|---|---|---|---|
| **Dixon-Coles (full_uniform)** | `full_uniform` | 1900 | 0.9934 | 0.5913 | **0.2044** | 52.47% | 0.3813 |
| **Elo + Ordered Logit (full_uniform)** | `full_uniform` | 1900 | 0.9734 | 0.5771 | **0.1980** | 54.58% | 0.3991 |
| **Logistic Regression (full_uniform)** | `full_uniform` | 1900 | 0.9767 | 0.5791 | **0.1986** | 54.11% | 0.3935 |
| **Random Forest (full_uniform)** | `full_uniform` | 1900 | 0.9764 | 0.5793 | **0.1989** | 54.16% | 0.3929 |
| **LightGBM (full_uniform)** | `full_uniform` | 1900 | 0.9798 | 0.5812 | **0.1995** | 54.47% | 0.3970 |
| **Expanding Class Frequency** | `expanding` | 1900 | 1.0647 | 0.6432 | **0.2296** | 45.68% | 0.2091 |
| **Bet365 (implied)** | `market` | 1900 | 0.9578 | 0.5664 | **0.1931** | 55.47% | 0.4081 |
| **Pinnacle (implied)** | `market` | 1900 | 0.9570 | 0.5659 | **0.1929** | 55.32% | 0.4069 |

---

## 2. Per-Season RPS Breakdown

| Season | Dixon-Coles | Elo | Logistic Regression | Random Forest | LightGBM | Expanding Class Freq | Bet365 | Pinnacle |
|---|---|---|---|---|---|---|---|---|
| 2013/14 | 0.2016 | 0.1960 | 0.1978 | 0.1975 | 0.1954 | 0.2354 | 0.1918 | 0.1914 |
| 2014/15 | 0.2031 | 0.2028 | 0.2033 | 0.2053 | 0.2059 | 0.2299 | 0.1969 | 0.1970 |
| 2015/16 | 0.2291 | 0.2127 | 0.2133 | 0.2105 | 0.2121 | 0.2291 | 0.2098 | 0.2095 |
| 2016/17 | 0.1895 | 0.1876 | 0.1871 | 0.1896 | 0.1921 | 0.2277 | 0.1810 | 0.1808 |
| 2017/18 | 0.1988 | 0.1909 | 0.1918 | 0.1916 | 0.1919 | 0.2258 | 0.1862 | 0.1859 |

---

## 3. Step 0: Elo Re-Tuning Comparison & Frozen-Elo Diagnostic

### 3.1 Elo Re-Tuning on Wider Pre-Development Grid (2008/09–2012/13)
- **Previous Grid & Selection:** `K in [10.0, 20.0, 30.0]`, `home_advantage in [40.0, 70.0, 100.0]`, `season_regression in [0.0, 0.2, 0.4]` -> selected `K = 10.0`, `home_advantage = 40.0`, `season_regression = 0.2` (pre-dev mean RPS `0.194608`).
- **Wider Grid & Selection (`configs/models.yaml`):**
  - `k_factor = 10.0` (interior of grid `[4.0, 6.0, 8.0, 10.0, 14.0, 20.0]`)
  - `home_advantage = 0.0` (**at lower edge** of grid `[0.0, 20.0, 40.0, 60.0]`)
  - `season_regression = 0.2` (interior of grid `[0.1, 0.2, 0.3]`)
  - **Pre-Development Mean RPS (2008/09–2012/13):** `0.194559`
  - *Boundary Note & Hypothesis:* `k_factor = 10.0` and `season_regression = 0.2` are interior points of the wider grid, whereas `home_advantage = 0.0` sits at the lower edge of `[0.0, 20.0, 40.0, 60.0]`. **Hypothesis:** Because the ordered-logit mapping $\sigma(\theta_1 - \beta d)$ fits free intercept thresholds $(\theta_1, \theta_2)$, adding a constant home-advantage offset to $d = R_H - R_A + H$ is absorbed into the fitted cutpoints at prediction time and only alters the rating trajectory through minor second-order shifts in expected score $E_H$ across balanced home/away schedules.

### 3.2 Old Elo vs Re-Tuned Elo vs Frozen-Elo Diagnostic vs Dixon-Coles (Development Set)

| Variant | In-Season Rating Updates? | Pooled Log Loss | Pooled Brier | Pooled RPS | Pooled Accuracy | Pooled Macro-F1 |
|---|---|---|---|---|---|---|
| **Elo (Old Grid: $K=10, H=40, \text{reg}=0.2$)** | Yes (date-grouped) | 0.9733 | 0.5771 | **0.1980** | 54.63% | 0.3997 |
| **Elo (Re-Tuned: $K=10, H=0, \text{reg}=0.2$)** | Yes (date-grouped) | 0.9734 | 0.5771 | **0.1980** | 54.58% | 0.3991 |
| **Frozen-Elo Diagnostic (no in-season updates)** | No (frozen at season start) | 0.9858 | 0.5864 | **0.2020** | 53.84% | 0.3895 |
| **Dixon-Coles (`full_uniform`)** | No (frozen at season start) | 0.9934 | 0.5913 | **0.2044** | 52.47% | 0.3813 |

#### Per-Season RPS: Old Elo vs Re-Tuned Elo vs Frozen-Elo vs Dixon-Coles
| Season | Elo (Old Grid) | Elo (Re-Tuned) | Frozen-Elo Diagnostic | Dixon-Coles (`full_uniform`) |
|---|---|---|---|---|
| 2013/14 | 0.1960 | 0.1960 | 0.2005 | 0.2016 |
| 2014/15 | 0.2027 | 0.2028 | 0.2012 | 0.2031 |
| 2015/16 | 0.2128 | 0.2127 | 0.2196 | 0.2291 |
| 2016/17 | 0.1875 | 0.1876 | 0.1954 | 0.1895 |
| 2017/18 | 0.1909 | 0.1909 | 0.1934 | 0.1988 |

- **Old vs New Elo Dev RPS:** Re-tuning changed pooled dev RPS from `0.197969` (old grid) to `0.197999` (re-tuned grid, $\Delta = +0.000030$), while Dixon-Coles remained unchanged at `0.204407` (`0.2044`).
- **Frozen-Elo vs Normal Elo:** Freezing Elo ratings at the start of each target season degraded pooled dev RPS from **0.1980** to **0.2020** (paired difference `Frozen minus Normal Elo` = `+0.00401`, 95% bootstrap CI `[+0.00201, +0.00592]`). **Hypothesis:** A substantial portion of normal Elo's advantage over static full-history Dixon-Coles (**0.2044**) is attributable to Elo's within-season matchday updates adapting to current-season team strength.

---

## 4. Paired Bootstrap 95% Confidence Intervals on RPS Differences
Match-level paired bootstrap differences (2,000 resamples, project seed 42 from `configs/seed.yaml`):

| Comparison (A minus B) | Mean $\Delta$ RPS | 95% Bootstrap CI | Excludes Zero? |
|---|---|---|---|
| **Logistic Regression minus Elo** | `+0.00064` | `[-0.00183, +0.00327]` | No |
| **Random Forest minus Elo** | `+0.00089` | `[-0.00152, +0.00336]` | No |
| **LightGBM minus Elo** | `+0.00148` | `[-0.00096, +0.00413]` | No |
| **Logistic Regression minus Dixon-Coles** | `-0.00576` | `[-0.00941, -0.00203]` | Yes |
| **Random Forest minus Dixon-Coles** | `-0.00552` | `[-0.00943, -0.00171]` | Yes |
| **LightGBM minus Dixon-Coles** | `-0.00493` | `[-0.00879, -0.00118]` | Yes |
| **Logistic Regression minus Bet365** | `+0.00550` | `[+0.00279, +0.00824]` | Yes |
| **Random Forest minus Bet365** | `+0.00575` | `[+0.00319, +0.00832]` | Yes |
| **LightGBM minus Bet365** | `+0.00633` | `[+0.00364, +0.00904]` | Yes |
| **LightGBM minus Logistic Regression** | `+0.00083` | `[-0.00081, +0.00249]` | No |

---

## 5. Hyperparameters, Features, Fit Times, Sign Check, and Gain Importances

### 5.1 Tuned Hyperparameters & Boundary Audit (Pre-Development Seasons 2008/09–2012/13)
1. **Multinomial Logistic Regression (`logistic_regression`, extended grid):** Tuned in `1.02s`, pre-dev mean RPS `0.196687`.
   - `C = 0.001` (interior of grid `[0.0003, 0.001, 0.003, 0.01, 0.03]`)
2. **Random Forest (`random_forest`, 500 trees, extended grid):** Tuned in `31.26s`, pre-dev mean RPS `0.196247`.
   - `max_depth = 8` (**at lower edge** of grid `[8, 10, 12]`)
   - `min_samples_leaf = 40` (**at lower edge** of grid `[40, 80, 160]`)
   - `max_features = sqrt` (fixed single-element grid `['sqrt']`)
3. **LightGBM (`lightgbm`, early stopping on last training season):** Tuned in `143.44s`, pre-dev mean RPS `0.197560`.
   - `num_leaves = 4` (**at lower edge** of grid `[4, 8, 16]`)
   - `min_data_in_leaf = 20` (**at lower edge** of grid `[20, 50, 100]`)
   - `feature_fraction = 0.5` (**at lower edge** of grid `[0.5, 0.8]`)
   - `lambda_l2 = 10.0` (**at upper edge** of grid `[1.0, 10.0]`)

### 5.2 Logistic Regression Feature List (Verified by Code)
`LogisticRegressionModel` uses **32 base `diff_*` columns** from `configs/feature_columns.yaml` (all `diff_*` columns except `diff_matchweek`), plus **5 missingness indicator flags** (`isna_roll_5, isna_roll_10, isna_venue_roll_5, isna_ewm_5, isna_ewm_10`), totaling **37 standardized predictors**:

Base `diff_*` columns (32): `diff_roll_pts_5`, `diff_roll_gf_5`, `diff_roll_ga_5`, `diff_roll_shots_5`, `diff_roll_shots_against_5`, `diff_roll_sot_5`, `diff_roll_sot_against_5`, `diff_roll_pts_10`, `diff_roll_gf_10`, `diff_roll_ga_10`, `diff_roll_shots_10`, `diff_roll_shots_against_10`, `diff_roll_sot_10`, `diff_roll_sot_against_10`, `diff_venue_roll_pts_5`, `diff_venue_roll_gf_5`, `diff_venue_roll_ga_5`, `diff_venue_roll_shots_5`, `diff_venue_roll_shots_against_5`, `diff_venue_roll_sot_5`, `diff_venue_roll_sot_against_5`, `diff_ewm_pts_5`, `diff_ewm_gf_5`, `diff_ewm_ga_5`, `diff_ewm_pts_10`, `diff_ewm_gf_10`, `diff_ewm_ga_10`, `diff_rest_days`, `diff_rest_days_gt_14`, `diff_n_prior_matches`, `diff_matches_since_reset`, `diff_is_promoted`.

### 5.3 Per-Season Fit Times & LightGBM Early-Stopped Boosting Rounds (Development Run)
| Target Season | Training Matches | Logistic Regression Fit (s) | Random Forest Fit (s) | LightGBM Fit (s) | LightGBM Chosen Rounds |
|---|---|---|---|---|---|
| 2013/14 | 4940 | 0.0289s | 0.8010s | 0.8821s | 179 |
| 2014/15 | 5320 | 0.0242s | 0.7997s | 0.9355s | 181 |
| 2015/16 | 5700 | 0.0243s | 0.8519s | 0.6524s | 105 |
| 2016/17 | 6080 | 0.0272s | 0.8903s | 0.5028s | 62 |
| 2017/18 | 6460 | 0.0270s | 0.9402s | 0.7690s | 116 |

### 5.4 Standardized Logistic-Regression Coefficients (Directional Sign Check Only)
*Note: Because the 32 rolling, venue-rolling, and exponentially weighted difference features are strongly collinear, standardized logistic regression coefficients do not measure standalone feature importance. The 10 largest-magnitude coefficients from the `2000/01`–`2016/17` fit are shown below strictly as a directional sign check (confirming positive home-minus-away offensive/points differentials carry positive signs for Home and negative signs for Away, while defensive concession differentials carry the opposite signs):*

| Feature | Coef (Home, H=0) | Coef (Draw, D=1) | Coef (Away, A=2) |
|---|---|---|---|
| `diff_ewm_gf_10` | +0.0751 | -0.0199 | -0.0552 |
| `diff_ewm_pts_10` | +0.0595 | +0.0021 | -0.0616 |
| `diff_ewm_ga_10` | -0.0551 | +0.0040 | +0.0511 |
| `diff_is_promoted` | -0.0524 | +0.0264 | +0.0260 |
| `diff_matches_since_reset` | +0.0476 | -0.0006 | -0.0470 |
| `diff_roll_shots_against_5` | -0.0361 | -0.0088 | +0.0449 |
| `diff_roll_shots_10` | +0.0281 | +0.0146 | -0.0427 |
| `diff_ewm_gf_5` | +0.0403 | -0.0100 | -0.0303 |
| `diff_ewm_pts_5` | +0.0322 | +0.0070 | -0.0392 |
| `diff_roll_shots_5` | +0.0212 | +0.0175 | -0.0386 |

### 5.5 Top 15 LightGBM Gain Importances (Fitted on 2000/01–2016/17)
*Note: Gain importances computed over strongly correlated rolling and exponentially weighted form features are unstable across folds and split choices, as tree splits partition gain among interchangeable collinear predictors.*

| Rank | Feature | Total Gain Importance | Split Count |
|---|---|---|---|
| 1 | `diff_ewm_pts_10` | 4149.21 | 71 |
| 2 | `diff_ewm_gf_10` | 1428.66 | 51 |
| 3 | `diff_roll_sot_10` | 1356.68 | 37 |
| 4 | `diff_roll_shots_5` | 930.60 | 29 |
| 5 | `diff_roll_shots_against_5` | 907.08 | 33 |
| 6 | `home_ewm_ga_10` | 852.02 | 46 |
| 7 | `away_ewm_gf_10` | 851.56 | 26 |
| 8 | `diff_ewm_pts_5` | 821.41 | 16 |
| 9 | `diff_roll_shots_against_10` | 740.70 | 28 |
| 10 | `away_ewm_pts_10` | 712.30 | 34 |
| 11 | `diff_ewm_ga_10` | 626.38 | 31 |
| 12 | `diff_roll_shots_10` | 515.46 | 19 |
| 13 | `diff_n_prior_matches` | 511.07 | 31 |
| 14 | `home_ewm_gf_10` | 498.53 | 25 |
| 15 | `home_ewm_pts_10` | 405.26 | 20 |

---

## 6. Cross-Model Diversity & Equal-Weight Average Diagnostic (Not Part of Any Ladder)
*Diagnostic note: The tables below inspect prediction diversity across the five base models on the 1900 development matches and evaluate an untuned equal-weight average (`1/5` per model). This equal-weight average is a diagnostic only and is not part of the Phase 5 combiner ladder.*

### 6.1 Pairwise Pearson Correlation Matrix of Per-Match RPS Across the Five Base Models
| Model | Dixon-Coles | Elo | Logistic Regression | Random Forest | LightGBM |
|---|---|---|---|---|---|
| **Dixon-Coles** | 1.0000 | 0.8690 | 0.8168 | 0.7914 | 0.7974 |
| **Elo** | 0.8690 | 1.0000 | 0.9176 | 0.9200 | 0.9175 |
| **Logistic Regression** | 0.8168 | 0.9176 | 1.0000 | 0.9734 | 0.9668 |
| **Random Forest** | 0.7914 | 0.9200 | 0.9734 | 1.0000 | 0.9842 |
| **LightGBM** | 0.7974 | 0.9175 | 0.9668 | 0.9842 | 1.0000 |

### 6.2 Mean Absolute Difference in $P(\text{Home})$ Between Each Pair of Base Models
| Model | Dixon-Coles | Elo | Logistic Regression | Random Forest | LightGBM |
|---|---|---|---|---|---|
| **Dixon-Coles** | 0.0000 | 0.0756 | 0.0889 | 0.0893 | 0.0867 |
| **Elo** | 0.0756 | 0.0000 | 0.0611 | 0.0587 | 0.0594 |
| **Logistic Regression** | 0.0889 | 0.0611 | 0.0000 | 0.0378 | 0.0407 |
| **Random Forest** | 0.0893 | 0.0587 | 0.0378 | 0.0000 | 0.0252 |
| **LightGBM** | 0.0867 | 0.0594 | 0.0407 | 0.0252 | 0.0000 |

### 6.3 Untuned Equal-Weight Average Diagnostic (No Tuned Weights)
- **Diagnostic Equal-Weight 5-Model Average (`1/5` each of Dixon-Coles, Elo, Logistic Regression, Random Forest, LightGBM):**
  - Pooled RPS: **0.1973** (`0.197282`)
  - Pooled Log Loss: **0.9714**, Brier: **0.5759**, Accuracy: **54.47%**, Macro-F1: **0.3958**
- **Comparison vs Best Single Model by Dev RPS (Elo, RPS `0.1980` / `0.197999`):**
  - Paired difference (`Equal-Weight Average minus Elo`): **`-0.00072`**
  - 95% Bootstrap CI: **`[-0.00236, +0.00095]`** (includes zero)
  - *Hypothesis:* Averaging long-memory ratings/goals models (`Dixon-Coles`, `Elo`) with short-window shot/form feature models (`Logistic Regression`, `Random Forest`, `LightGBM`) reduces individual model variance because the two model families exhibit non-trivial disagreement in $P(\text{Home})$.

---

## 7. Sanity Check & Hypotheses
- **Sanity Bounds Check (`0.190 <= RPS <= 0.2296`):** All five base models fall strictly inside the expected non-leaking skill range between `0.190` and the Expanding Class Frequency baseline (`0.2296`): Dixon-Coles (**0.2044**), Elo (**0.1980**), Logistic Regression (**0.1986**), Random Forest (**0.1989**), LightGBM (**0.1995**). No model scored below `0.190` (which would call for a leakage investigation) or above `0.2296` (which would suggest a bug).