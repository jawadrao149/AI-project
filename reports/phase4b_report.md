# Phase 4b Evaluation Report: Machine-Learning Base Models & Elo Diagnostics

## Executive Summary
- **Evaluation Scope:** Development seasons (`2013/14` to `2017/18`), totaling **1900 matches** (380 matches × 5 seasons).
- **Protocol & Kernel:** Expanding walk-forward window (`full_uniform`), training on all seasons strictly prior to each target development season.
- **Predictions Artifact:** Validated and saved to `data/predictions/dev_phase4b.parquet` (3800 rows across 2 runnable ML models × 1900 matches).
- **LightGBM System Library Blocker:** `lightgbm==4.7.0` is pinned in `requirements.txt` and implemented in `src/models/lightgbm_model.py`, but could not be imported at runtime because the macOS OpenMP dynamic library (`libomp.dylib`) is absent on the host system. Per project instructions, no system packages were installed and the LightGBM execution step was halted with the exact linker error recorded in Section 4.4.
- **Total Runtime:** **15.56s** (Logistic Regression 5-season fit time: **0.299s**; Random Forest 5-season fit time: **9.382s**).

---

## 1. Pooled Development Set Performance (2013/14 – 2017/18)
Evaluated on the identical 1900 development matches:

| Method | Kernel | Matches | Log Loss | Brier Score | RPS (Primary) | Accuracy | Macro-F1 |
|---|---|---|---|---|---|---|---|
| **Dixon-Coles (full_uniform)** | `full_uniform` | 1900 | 0.9934 | 0.5913 | **0.2044** | 52.47% | 0.3813 |
| **Elo + Ordered Logit (full_uniform)** | `full_uniform` | 1900 | 0.9734 | 0.5771 | **0.1980** | 54.58% | 0.3991 |
| **Logistic Regression (full_uniform)** | `full_uniform` | 1900 | 0.9764 | 0.5784 | **0.1984** | 54.00% | 0.3954 |
| **Random Forest (full_uniform)** | `full_uniform` | 1900 | 0.9764 | 0.5793 | **0.1989** | 54.16% | 0.3929 |
| **Expanding Class Frequency** | `expanding` | 1900 | 1.0647 | 0.6432 | **0.2296** | 45.68% | 0.2091 |
| **Bet365 (implied)** | `market` | 1900 | 0.9578 | 0.5664 | **0.1931** | 55.47% | 0.4081 |
| **Pinnacle (implied)** | `market` | 1900 | 0.9570 | 0.5659 | **0.1929** | 55.32% | 0.4069 |
| **LightGBM (full_uniform)** | `full_uniform` | — | — | — | **Blocked (`libomp.dylib` missing)** | — | — |

---

## 2. Per-Season RPS Breakdown

| Season | Dixon-Coles | Elo | Logistic Regression | Random Forest | LightGBM | Expanding Class Freq | Bet365 | Pinnacle |
|---|---|---|---|---|---|---|---|---|
| 2013/14 | 0.2016 | 0.1960 | 0.1970 | 0.1975 | Blocked (`libomp`) | 0.2354 | 0.1918 | 0.1914 |
| 2014/15 | 0.2031 | 0.2028 | 0.2035 | 0.2053 | Blocked (`libomp`) | 0.2299 | 0.1969 | 0.1970 |
| 2015/16 | 0.2291 | 0.2127 | 0.2137 | 0.2105 | Blocked (`libomp`) | 0.2291 | 0.2098 | 0.2095 |
| 2016/17 | 0.1895 | 0.1876 | 0.1863 | 0.1896 | Blocked (`libomp`) | 0.2277 | 0.1810 | 0.1808 |
| 2017/18 | 0.1988 | 0.1909 | 0.1913 | 0.1916 | Blocked (`libomp`) | 0.2258 | 0.1862 | 0.1859 |

---

## 3. Step 0: Elo Re-Tuning Comparison & Frozen-Elo Diagnostic

### 3.1 Elo Re-Tuning on Wider Pre-Development Grid (2008/09–2012/13)
- **Previous Grid & Selection:** `K in [10.0, 20.0, 30.0]`, `home_advantage in [40.0, 70.0, 100.0]`, `season_regression in [0.0, 0.2, 0.4]` -> selected `K = 10.0`, `home_advantage = 40.0`, `season_regression = 0.2` (pre-dev mean RPS `0.194608`).
- **Wider Grid & Selection (`configs/models.yaml`):**
  - `k_factor = 10.0` (interior of grid `[4.0, 6.0, 8.0, 10.0, 14.0, 20.0]`)
  - `home_advantage = 0.0` (**at lower edge** of grid `[0.0, 20.0, 40.0, 60.0]`)
  - `season_regression = 0.2` (interior of grid `[0.1, 0.2, 0.3]`)
  - **Pre-Development Mean RPS (2008/09–2012/13):** `0.194559`
  - *Boundary Note & Hypothesis:* `k_factor = 10.0` and `season_regression = 0.2` are interior points of the wider grid, whereas `home_advantage = 0.0` sits at the lower edge of `[0.0, 20.0, 40.0, 60.0]`. **Hypothesis:** Because the ordered-logit mapping $\sigma(\theta_1 - \beta d)$ fits free intercept thresholds $(\theta_1, \theta_2)$, adding a constant home-advantage offset to $d = R_H - R_A + H$ is absorbed directly into the fitted thresholds $(\theta_1, \theta_2)$ at prediction time and only alters the rating trajectory through minor second-order shifts in expected score $E_H$ across balanced home/away schedules.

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
- **Frozen-Elo vs Normal Elo:** Freezing Elo ratings at the start of each target season degraded pooled dev RPS from **0.1980** to **0.2020** (paired difference `Frozen minus Normal Elo` = `+0.00401`, 95% bootstrap CI `[+0.00201, +0.00592]`). **Hypothesis:** A substantial portion of normal Elo's advantage over static full-history Dixon-Coles (**0.2044**) comes from Elo's within-season matchday updates adapting to current-season team strength.

---

## 4. Paired Bootstrap 95% Confidence Intervals on RPS Differences
Match-level paired bootstrap differences (2,000 resamples, project seed 42 from `configs/seed.yaml`):

| Comparison (A minus B) | Mean $\Delta$ RPS | 95% Bootstrap CI | Excludes Zero? |
|---|---|---|---|
| **Logistic Regression minus Elo** | `+0.00035` | `[-0.00207, +0.00294]` | No |
| **Random Forest minus Elo** | `+0.00089` | `[-0.00152, +0.00336]` | No |
| **Logistic Regression minus Bet365** | `+0.00521` | `[+0.00255, +0.00800]` | Yes |
| **Random Forest minus Bet365** | `+0.00575` | `[+0.00319, +0.00832]` | Yes |
| **LightGBM minus Elo** | — | — | Blocked (`libomp.dylib` missing) |
| **LightGBM minus Bet365** | — | — | Blocked (`libomp.dylib` missing) |
| **LightGBM minus Logistic Regression** | — | — | Blocked (`libomp.dylib` missing) |

---

## 5. Hyperparameters, Features, Fit Times, and Feature Importances

### 5.1 Tuned Hyperparameters & Boundary Audit (Pre-Development Seasons 2008/09–2012/13)
1. **Multinomial Logistic Regression (`logistic_regression`):** Tuned in `1.33s`, pre-dev mean RPS `0.196978`.
   - `C = 0.003` (**at lower edge** of grid `[0.003, 0.01, 0.03, 0.1, 0.3, 1.0]`)
   - *Hypothesis on boundary selection:* The 32 rolling/venue/EWM difference features are strongly collinear (e.g. L5, L10, EWM-5, and EWM-10 points/goals/shots), so strong L2 shrinkage (`C = 0.003`) dampens variance and prevents overfitting on correlated form predictors.
2. **Random Forest (`random_forest`, 500 trees):** Tuned in `159.89s`, pre-dev mean RPS `0.196247`.
   - `max_depth = 8` (**at upper edge** of grid `[4, 6, 8]`)
   - `min_samples_leaf = 40` (**at upper edge** of grid `[10, 20, 40]`)
   - `max_features = sqrt` (first option of 2-element grid `['sqrt', 0.3]`)

### 5.2 Logistic Regression Feature List (Verified by Code)
`LogisticRegressionModel` uses **32 base `diff_*` columns** from `configs/feature_columns.yaml` (all `diff_*` columns except `diff_matchweek`), plus **5 missingness indicator flags** (`isna_roll_5, isna_roll_10, isna_venue_roll_5, isna_ewm_5, isna_ewm_10`), totaling **37 standardized predictors**:

Base `diff_*` columns (32): `diff_roll_pts_5`, `diff_roll_gf_5`, `diff_roll_ga_5`, `diff_roll_shots_5`, `diff_roll_shots_against_5`, `diff_roll_sot_5`, `diff_roll_sot_against_5`, `diff_roll_pts_10`, `diff_roll_gf_10`, `diff_roll_ga_10`, `diff_roll_shots_10`, `diff_roll_shots_against_10`, `diff_roll_sot_10`, `diff_roll_sot_against_10`, `diff_venue_roll_pts_5`, `diff_venue_roll_gf_5`, `diff_venue_roll_ga_5`, `diff_venue_roll_shots_5`, `diff_venue_roll_shots_against_5`, `diff_venue_roll_sot_5`, `diff_venue_roll_sot_against_5`, `diff_ewm_pts_5`, `diff_ewm_gf_5`, `diff_ewm_ga_5`, `diff_ewm_pts_10`, `diff_ewm_gf_10`, `diff_ewm_ga_10`, `diff_rest_days`, `diff_rest_days_gt_14`, `diff_n_prior_matches`, `diff_matches_since_reset`, `diff_is_promoted`.

### 5.3 Per-Season Fit Times (Development Run)
| Target Season | Training Matches | Logistic Regression Fit (s) | Random Forest Fit (s) | LightGBM Fit (s) |
|---|---|---|---|---|
| 2013/14 | 4940 | 0.0602s | 1.7362s | Blocked (`libomp`) |
| 2014/15 | 5320 | 0.0551s | 1.8187s | Blocked (`libomp`) |
| 2015/16 | 5700 | 0.0574s | 1.8544s | Blocked (`libomp`) |
| 2016/17 | 6080 | 0.0621s | 1.9223s | Blocked (`libomp`) |
| 2017/18 | 6460 | 0.0640s | 2.0503s | Blocked (`libomp`) |

### 5.4 Top 10 Standardized Logistic-Regression Coefficients (Fitted on 2000/01–2016/17)
Ranked by maximum absolute standardized coefficient across `[H (0), D (1), A (2)]`:

| Rank | Feature | Coef (Home, H=0) | Coef (Draw, D=1) | Coef (Away, A=2) | Max $|\text{Coef}|$ | L2 Norm |
|---|---|---|---|---|---|---|
| 1 | `diff_ewm_gf_10` | +0.1188 | -0.0360 | -0.0827 | **0.1188** | 0.1491 |
| 2 | `diff_ewm_pts_10` | +0.0840 | +0.0060 | -0.0900 | **0.0900** | 0.1232 |
| 3 | `diff_ewm_ga_10` | -0.0760 | +0.0018 | +0.0742 | **0.0760** | 0.1062 |
| 4 | `diff_roll_shots_against_5` | -0.0481 | -0.0157 | +0.0639 | **0.0639** | 0.0815 |
| 5 | `diff_is_promoted` | -0.0628 | +0.0369 | +0.0260 | **0.0628** | 0.0773 |
| 6 | `diff_matches_since_reset` | +0.0540 | +0.0035 | -0.0575 | **0.0575** | 0.0790 |
| 7 | `diff_ewm_pts_5` | +0.0435 | +0.0139 | -0.0574 | **0.0574** | 0.0734 |
| 8 | `diff_roll_shots_10` | +0.0252 | +0.0273 | -0.0525 | **0.0525** | 0.0643 |
| 9 | `diff_ewm_ga_5` | -0.0520 | +0.0042 | +0.0478 | **0.0520** | 0.0708 |
| 10 | `diff_ewm_gf_5` | +0.0518 | -0.0095 | -0.0424 | **0.0518** | 0.0676 |

### 5.5 LightGBM Status / Top 15 Gain Importances
LightGBM (`lightgbm==4.7.0`) could not be imported because the macOS OpenMP runtime library `libomp.dylib` is not installed on the machine. Exact error captured at import time:

```text
OSError: dlopen(/Users/raojawad/Documents/Developer/AI-project/.venv/lib/python3.11/site-packages/lightgbm/lib/lib_lightgbm.dylib, 0x0006): Library not loaded: @rpath/libomp.dylib
  Referenced from: <59CCDAC2-EBAE-32F7-ADF4-469B834532C9> /Users/raojawad/Documents/Developer/AI-project/.venv/lib/python3.11/site-packages/lightgbm/lib/lib_lightgbm.dylib
  Reason: tried: '/opt/homebrew/opt/libomp/lib/libomp.dylib' (no such file), '/System/Volumes/Preboot/Cryptexes/OS/opt/homebrew/opt/libomp/lib/libomp.dylib' (no such file), '/opt/local/lib/libomp/libomp.dylib' (no such file), '/System/Volumes/Preboot/Cryptexes/OS/opt/local/lib/libomp/libomp.dylib' (no such file), '/opt/homebrew/opt/libomp/lib/libomp.dylib' (no such file), '/System/Volumes/Preboot/Cryptexes/OS/opt/homebrew/opt/libomp/lib/libomp.dylib' (no such file), '/opt/local/lib/libomp/libomp.dylib' (no such file), '/System/Volumes/Preboot/Cryptexes/OS/opt/local/lib/libomp/libomp.dylib' (no such file), '/Users/raojawad/.local/share/uv/python/cpython-3.11.15-macos-aarch64-none/lib/libomp.dylib' (no such file), '/Users/raojawad/.local/share/uv/python/cpython-3.11.15-macos-aarch64-none/lib/libomp.dylib' (no such file)
```
Per the Phase 4b specification (*"If lightgbm cannot be imported because of a missing system library, report the exact error and stop that part instead of installing system packages"*), no system packages were modified.

---

## 6. Sanity Check & Hypotheses
- **Sanity Bounds Check (`0.190 <= RPS <= 0.2296`):** All evaluated models fall strictly inside the expected non-leaking skill range between the bookmaker benchmark (`0.1931`) and the Expanding Class Frequency baseline (`0.2296`): Dixon-Coles (**0.2044**), Elo + Ordered Logit (**0.1980**), Logistic Regression (**0.1984**), Random Forest (**0.1989**). No model scored below `0.190` (which would indicate leakage) or above `0.2296` (which would indicate a bug).
- **Comparison of ML Models vs Statistical Models:** `Random Forest` (**0.1989** RPS) and `Logistic Regression` (**0.1984** RPS) both outperform static full-history `Dixon-Coles` (**0.2044** RPS), while trailing sequential `Elo` (**0.1980** RPS) by `+0.00089` and `+0.00035` RPS respectively. **Hypothesis:** The 5- and 10-match rolling/EWM shot and point features capture short-term form better than un-decayed 13-to-17-year static Poisson ratings, whereas Elo's long-memory team rating backbone combined with in-season matchday updates captures persistent club hierarchy more effectively than 5-to-10-match rolling windows alone.