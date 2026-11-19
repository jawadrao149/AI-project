# Phase 6a Evaluation Report: Combiner Ladder on Development Seasons

## Executive Summary
- **Pre-Registered Base Learners (`configs/base_learners.yaml`):** `dixon_coles` (`kernel = 'exp_h1'`), `elo` (`kernel = 'none'`), `logistic_regression` (`kernel = 'full_uniform'`), `random_forest` (`kernel = 'full_uniform'`), `lightgbm` (`kernel = 'full_uniform'`). Walk-forward predictions generated across `2008/09` to `2017/18` (**19,000 rows** in `data/predictions/base_walkforward.parquet`; development predictions match stored Phase 4a/4b/5a tables with maximum absolute deviation **`2.22e-16`** $\le 10^{-8}$).
- **Combiner Ladder (`data/predictions/ladder.parquet`):** Fitted strictly on earlier meta-training seasons for each target season `2010/11` to `2017/18` (**9,120 rows** across `simple_average`, `weighted_vote`, and `stack`).
- **Development Set Pooled RPS (`2013/14`–`2017/18`, 1,900 matches):** `simple_average` = **`0.1970`** (`0.196983`), `weighted_vote` = **`0.1969`** (`0.196898`), `stack` = **`0.1971`** (`0.197131`), compared against the best single base learner `elo` at **`0.1980`** (`0.197999`).
- **Pre-Registered Ladder Selection Rule Outcome (`configs/ladder_rule.yaml` -> `configs/chosen_combiner.yaml`):** **`simple_average`** (pooled dev RPS **`0.1970`** / `0.196983`). Retained starting headline 'simple_average' (pooled dev RPS 0.196983): neither 'weighted_vote' (diff -0.00008, 95% CI [-0.00034, +0.00015]) nor 'stack' (diff +0.00015, 95% CI [-0.00064, +0.00093]) had a 95% paired bootstrap confidence interval strictly below zero.
- **Total Experiment Runtime:** **19.13s**.

---

## 1. Pooled Performance Tables

### 1.1 Primary Table: Development Seasons (`2013/14` to `2017/18`, 1,900 Matches)

| Method | Model Key | Kernel | Matches | Log Loss | Brier Score | RPS (Primary) | Accuracy | Macro-F1 |
|---|---|---|---|---|---|---|---|---|
| **Base Learner: Dixon-Coles (`exp_h1`)** | `dixon_coles` | `exp_h1` | 1900 | 0.9797 | 0.5824 | **0.2000** (`0.200005`) | 53.16% | 0.3893 |
| **Base Learner: Elo + Ordered Logit (`none`)** | `elo` | `none` | 1900 | 0.9734 | 0.5771 | **0.1980** (`0.197999`) | 54.58% | 0.3991 |
| **Base Learner: Logistic Regression (`full_uniform`)** | `logistic_regression` | `full_uniform` | 1900 | 0.9767 | 0.5791 | **0.1986** (`0.198642`) | 54.11% | 0.3935 |
| **Base Learner: Random Forest (`full_uniform`)** | `random_forest` | `full_uniform` | 1900 | 0.9764 | 0.5793 | **0.1989** (`0.198888`) | 54.16% | 0.3929 |
| **Base Learner: LightGBM (`full_uniform`)** | `lightgbm` | `full_uniform` | 1900 | 0.9798 | 0.5812 | **0.1995** (`0.199474`) | 54.47% | 0.3970 |
| **Combiner 1: Simple Average (`simple_average`)** | `ensemble` | `simple_average` | 1900 | 0.9704 | 0.5753 | **0.1970** (`0.196983`) | 54.42% | 0.3956 |
| **Combiner 2: Regularised Weighted Vote (`weighted_vote`)** | `ensemble` | `weighted_vote` | 1900 | 0.9700 | 0.5752 | **0.1969** (`0.196898`) | 54.68% | 0.3982 |
| **Combiner 3: Log-Odds Stacking (`stack`)** | `ensemble` | `stack` | 1900 | 0.9716 | 0.5759 | **0.1971** (`0.197131`) | 54.84% | 0.4017 |
| **Baseline: Expanding Class Frequency (`expanding`)** | `expanding_class_frequency` | `expanding` | 1900 | 1.0647 | 0.6432 | **0.2296** (`0.229568`) | 45.68% | 0.2091 |
| **Benchmark: Bet365 Implied (`market`)** | `bet365` | `market` | 1900 | 0.9578 | 0.5664 | **0.1931** (`0.193141`) | 55.47% | 0.4081 |
| **Benchmark: Pinnacle Implied (`market`)** | `pinnacle` | `market` | 1900 | 0.9570 | 0.5659 | **0.1929** (`0.192927`) | 55.32% | 0.4069 |

### 1.2 Secondary Table: `2010/11` to `2012/13` (Pre-Development, Used for Tuning — 1,140 Matches)
*Methodological Note: Base learner hyperparameters were tuned on `2008/09` to `2012/13`, so base predictions for those seasons are slightly optimistic for every learner equally. Because `weighted_vote` and `stack` are fitted on out-of-sample base predictions from earlier pre-development seasons (`2008/09`–`2011/12`), this table is strictly a secondary pre-development diagnostic and is never used for model or combiner selection. Pinnacle odds are absent in `2010/11`–`2011/12` and start in `2012/13` (380 matches).*

| Method (Pre-Development, Used for Tuning) | Model Key | Kernel | Matches | Log Loss | Brier Score | RPS (Primary) | Accuracy | Macro-F1 |
|---|---|---|---|---|---|---|---|---|
| **Base Learner: Dixon-Coles (`exp_h1`)** | `dixon_coles` | `exp_h1` | 1140 | 0.9930 | 0.5927 | **0.1988** (`0.198792`) | 51.23% | 0.3716 |
| **Base Learner: Elo + Ordered Logit (`none`)** | `elo` | `none` | 1140 | 0.9939 | 0.5942 | **0.1992** (`0.199228`) | 51.58% | 0.3741 |
| **Base Learner: Logistic Regression (`full_uniform`)** | `logistic_regression` | `full_uniform` | 1140 | 0.9993 | 0.5981 | **0.2004** (`0.200401`) | 50.96% | 0.3702 |
| **Base Learner: Random Forest (`full_uniform`)** | `random_forest` | `full_uniform` | 1140 | 1.0009 | 0.5989 | **0.2007** (`0.200680`) | 50.88% | 0.3648 |
| **Base Learner: LightGBM (`full_uniform`)** | `lightgbm` | `full_uniform` | 1140 | 1.0056 | 0.6015 | **0.2016** (`0.201560`) | 50.44% | 0.3624 |
| **Combiner 1: Simple Average (`simple_average`)** | `ensemble` | `simple_average` | 1140 | 0.9920 | 0.5927 | **0.1982** (`0.198194`) | 51.32% | 0.3711 |
| **Combiner 2: Regularised Weighted Vote (`weighted_vote`)** | `ensemble` | `weighted_vote` | 1140 | 0.9912 | 0.5922 | **0.1980** (`0.198019`) | 51.58% | 0.3732 |
| **Combiner 3: Log-Odds Stacking (`stack`)** | `ensemble` | `stack` | 1140 | 0.9948 | 0.5943 | **0.1988** (`0.198824`) | 51.14% | 0.3673 |
| **Baseline: Expanding Class Frequency (`expanding`)** | `expanding_class_frequency` | `expanding` | 1140 | 1.0691 | 0.6460 | **0.2235** (`0.223468`) | 45.26% | 0.2077 |
| **Benchmark: Bet365 Implied (`market`)** | `bet365` | `market` | 1140 | 0.9864 | 0.5881 | **0.1963** (`0.196259`) | 52.02% | 0.3785 |

---

## 2. Per-Season RPS Breakdown (`2010/11`–`2012/13` Pre-Development & `2013/14`–`2017/18` Development)

| Method | Kernel | `2010/11` (Pre-Dev) | `2011/12` (Pre-Dev) | `2012/13` (Pre-Dev) | `2013/14` (Dev) | `2014/15` (Dev) | `2015/16` (Dev) | `2016/17` (Dev) | `2017/18` (Dev) | Dev Pooled (`13/14`–`17/18`) |
|---|---|---|---|---|---|---|---|---|---|---|
| **Base Learner: Dixon-Coles (`exp_h1`)** | `exp_h1` | 0.2020 | 0.2065 | 0.1879 | 0.1973 | 0.1987 | 0.2157 | 0.1962 | 0.1922 | **0.2000** |
| **Base Learner: Elo + Ordered Logit (`none`)** | `none` | 0.2036 | 0.2041 | 0.1900 | 0.1960 | 0.2028 | 0.2127 | 0.1876 | 0.1909 | **0.1980** |
| **Base Learner: Logistic Regression (`full_uniform`)** | `full_uniform` | 0.2012 | 0.2052 | 0.1948 | 0.1978 | 0.2033 | 0.2133 | 0.1871 | 0.1918 | **0.1986** |
| **Base Learner: Random Forest (`full_uniform`)** | `full_uniform` | 0.2042 | 0.2052 | 0.1926 | 0.1975 | 0.2053 | 0.2105 | 0.1896 | 0.1916 | **0.1989** |
| **Base Learner: LightGBM (`full_uniform`)** | `full_uniform` | 0.2038 | 0.2064 | 0.1945 | 0.1954 | 0.2059 | 0.2121 | 0.1921 | 0.1919 | **0.1995** |
| **Combiner 1: Simple Average (`simple_average`)** | `simple_average` | 0.2008 | 0.2036 | 0.1902 | 0.1947 | 0.2015 | 0.2103 | 0.1885 | 0.1900 | **0.1970** |
| **Combiner 2: Regularised Weighted Vote (`weighted_vote`)** | `weighted_vote` | 0.2008 | 0.2035 | 0.1898 | 0.1946 | 0.2010 | 0.2104 | 0.1886 | 0.1899 | **0.1969** |
| **Combiner 3: Log-Odds Stacking (`stack`)** | `stack` | 0.2009 | 0.2055 | 0.1900 | 0.1945 | 0.2011 | 0.2110 | 0.1891 | 0.1899 | **0.1971** |
| **Baseline: Expanding Class Frequency (`expanding`)** | `expanding` | 0.2155 | 0.2307 | 0.2241 | 0.2354 | 0.2299 | 0.2291 | 0.2277 | 0.2258 | **0.2296** |
| **Benchmark: Bet365 Implied (`market`)** | `market` | 0.2003 | 0.2013 | 0.1871 | 0.1918 | 0.1969 | 0.2098 | 0.1810 | 0.1862 | **0.1931** |
| **Benchmark: Pinnacle Implied (`market`)** | `market` | — | — | 0.1868 | 0.1914 | 0.1970 | 0.2095 | 0.1808 | 0.1859 | **0.1929** |

---

## 3. Paired Bootstrap 95% Confidence Intervals & Season-Level Consistency (Development Set)

### 3.1 Match-Level Paired Bootstrap 95% Confidence Intervals on RPS (1,900 Development Matches)
Best single base learner on development RPS (selected by code): **`elo`** (`kernel = 'none'`, pooled dev RPS **`0.1980`** / `0.197999`). Paired bootstrap uses `2,000` resamples with project seed `42`:

| Comparison (A minus B) | Mean $\Delta$ RPS | 95% Bootstrap CI | CI Half-Width | Entirely $< 0$? | Interval Excludes Zero? |
|---|---|---|---|---|---|
| `simple_average` minus Best Base Learner (`elo`, `none`) | `-0.00102` | `[-0.00248, +0.00050]` | `0.00149` | No | No |
| `weighted_vote` minus Best Base Learner (`elo`, `none`) | `-0.00110` | `[-0.00240, +0.00024]` | `0.00132` | No | No |
| `stack` minus Best Base Learner (`elo`, `none`) | `-0.00087` | `[-0.00215, +0.00037]` | `0.00126` | No | No |
| `weighted_vote` minus `simple_average` | `-0.00008` | `[-0.00034, +0.00015]` | `0.00024` | No | No |
| `stack` minus `simple_average` | `+0.00015` | `[-0.00064, +0.00093]` | `0.00079` | No | No |
| `stack` minus `weighted_vote` | `+0.00023` | `[-0.00039, +0.00085]` | `0.00062` | No | No |
| `simple_average` minus `Bet365` | `+0.00384` | `[+0.00162, +0.00600]` | `0.00219` | No | **Yes** |
| `weighted_vote` minus `Bet365` | `+0.00376` | `[+0.00156, +0.00585]` | `0.00214` | No | **Yes** |
| `stack` minus `Bet365` | `+0.00399` | `[+0.00193, +0.00598]` | `0.00203` | No | **Yes** |

### 3.2 Season-Level Consistency: Combiners minus Best Single Base Learner (`2013/14` to `2017/18`)
> **Uncertainty Caveat:** Match-level paired bootstrap confidence intervals treat the 1,900 matches as independent resampling units and therefore **understate uncertainty** because matches within a season share common teams, league table dynamics, and persistent model errors. Examining season-by-season differences across the 5 development seasons provides an essential check against single-season flukes:

| Combiner minus `elo (none)` | `2013/14` $\Delta$ RPS | `2014/15` $\Delta$ RPS | `2015/16` $\Delta$ RPS | `2016/17` $\Delta$ RPS | `2017/18` $\Delta$ RPS | 5-Season Mean $\Delta$ | Dev Seasons with $\Delta < 0$ (Out of 5) |
|---|---|---|---|---|---|---|---|
| **`simple_average`** | `-0.00132` | `-0.00132` | `-0.00247` | `+0.00094` | `-0.00091` | **`-0.00102`** | **`4 / 5`** |
| **`weighted_vote`** | `-0.00135` | `-0.00180` | `-0.00233` | `+0.00100` | `-0.00102` | **`-0.00110`** | **`4 / 5`** |
| **`stack`** | `-0.00146` | `-0.00174` | `-0.00171` | `+0.00154` | `-0.00097` | **`-0.00087`** | **`4 / 5`** |

### 3.3 Smallest Detectable RPS Difference on 1,900 Development Matches
- Computed from the half-widths $\frac{1}{2}(\text{CI}_{\text{upper}} - \text{CI}_{\text{lower}})$ of the 9 paired bootstrap 95% confidence intervals in Section 3.1:
  - **Overall Half-Width Summary (9 comparisons):** Mean = **`0.00134`** RPS, Median = **`0.00132`** RPS, Range = **`0.00024` to `0.00219`** RPS.
  - **By Comparison Type:** Combiner vs Combiner (`weighted_vote`/`stack` vs `simple_average`) has mean half-width **`0.00055`** RPS (because convex combinations of the same 5 base learners are tightly correlated), whereas Combiner vs Best Single Base Learner (`elo`) has mean half-width **`0.00136`** RPS.

---

## 4. Fitted Combiner Parameters & Stack Coefficient Sign Check

### 4.1 `weighted_vote` Fitted Learner Weights per Target Season (Softmax + L2 Penalty $\lambda = 0.05$ Toward $1/5 = 0.2000$)
| Target Season | Split | Meta-Train Range | Meta Matches | `dixon_coles` | `elo` | `logistic_regression` | `random_forest` | `lightgbm` | Weight Sum |
|---|---|---|---|---|---|---|---|---|---|
| `2010/11` | Pre-Dev | `2008/09–2009/10` | 760 | `0.2179` | `0.2804` | `0.1749` | `0.1905` | `0.1363` | `1.0000` |
| `2011/12` | Pre-Dev | `2008/09–2010/11` | 1140 | `0.2350` | `0.2438` | `0.1993` | `0.1766` | `0.1452` | `1.0000` |
| `2012/13` | Pre-Dev | `2008/09–2011/12` | 1520 | `0.2292` | `0.2446` | `0.2045` | `0.1792` | `0.1425` | `1.0000` |
| `2013/14` | **Development** | `2008/09–2012/13` | 1900 | `0.2493` | `0.2485` | `0.1929` | `0.1764` | `0.1329` | `1.0000` |
| `2014/15` | **Development** | `2008/09–2013/14` | 2280 | `0.2476` | `0.2417` | `0.1894` | `0.1730` | `0.1482` | `1.0000` |
| `2015/16` | **Development** | `2008/09–2014/15` | 2660 | `0.2612` | `0.2378` | `0.1887` | `0.1679` | `0.1445` | `1.0000` |
| `2016/17` | **Development** | `2008/09–2015/16` | 3040 | `0.2508` | `0.2368` | `0.1857` | `0.1782` | `0.1485` | `1.0000` |
| `2017/18` | **Development** | `2008/09–2016/17` | 3420 | `0.2350` | `0.2407` | `0.1998` | `0.1799` | `0.1447` | `1.0000` |

- **Weight Trajectory Observation & Hypothesis:** Ranked by mean fitted weight across the 8 target seasons (`2010/11` to `2017/18`), the learners order as: `elo` (mean weight `0.2468`), `dixon_coles` (mean weight `0.2407`), `logistic_regression` (mean weight `0.1919`), `random_forest` (mean weight `0.1777`), `lightgbm` (mean weight `0.1428`). **Hypothesis:** Because the two statistical team-strength models (`elo` and `dixon_coles`) are less correlated with the three shot/form feature models (`logistic_regression`, `random_forest`, `lightgbm`) than the three ML models are with one another, the log-loss optimizer allocates roughly half of the total simplex weight to the two statistical learners and partitions the remaining half across the three collinear ML learners while the L2 penalty ($\lambda = 0.05$) prevents weight collapse.

### 4.2 `stack` Inner Walk-Forward Chosen $C$ per Target Season (Grid `[0.01, 0.03, 0.1, 0.3, 1.0]`)
| Target Season | Split | Meta Matches | Inner Holdout Season | Chosen $C$ | $C=0.01$ Val RPS | $C=0.03$ Val RPS | $C=0.1$ Val RPS | $C=0.3$ Val RPS | $C=1.0$ Val RPS |
|---|---|---|---|---|---|---|---|---|---|
| `2010/11` | Pre-Dev | 760 | `2009/10` | **`0.01`** | **`0.1884`** | `0.1891` | `0.1896` | `0.1901` | `0.1911` |
| `2011/12` | Pre-Dev | 1140 | `2010/11` | **`0.01`** | **`0.2009`** | `0.2018` | `0.2028` | `0.2039` | `0.2050` |
| `2012/13` | Pre-Dev | 1520 | `2011/12` | **`0.01`** | **`0.2055`** | `0.2056` | `0.2057` | `0.2059` | `0.2061` |
| `2013/14` | **Development** | 1900 | `2012/13` | **`0.03`** | `0.1900` | **`0.1899`** | `0.1903` | `0.1908` | `0.1911` |
| `2014/15` | **Development** | 2280 | `2013/14` | **`0.01`** | **`0.1945`** | `0.1945` | `0.1948` | `0.1950` | `0.1952` |
| `2015/16` | **Development** | 2660 | `2014/15` | **`0.01`** | **`0.2011`** | `0.2014` | `0.2021` | `0.2026` | `0.2029` |
| `2016/17` | **Development** | 3040 | `2015/16` | **`0.01`** | **`0.2110`** | `0.2115` | `0.2117` | `0.2118` | `0.2119` |
| `2017/18` | **Development** | 3420 | `2016/17` | **`0.01`** | **`0.1891`** | `0.1894` | `0.1897` | `0.1900` | `0.1901` |

### 4.3 `stack` Standardized Coefficients Fitted for Target Season `2017/18` (Directional Sign Check Only)
*Note: Because the 10 log-odds features $\log(p_H/p_D)$ and $\log(p_A/p_D)$ across the five base learners are strongly collinear, individual coefficient magnitudes do not measure standalone learner importance. The table below serves strictly as a directional sign check (verifying that $\log(p_H/p_D)$ carries positive weights for Home Win $H$ and negative weights for Away Win $A$, while $\log(p_A/p_D)$ carries positive weights for Away Win $A$ and negative weights for Home Win $H$):*

| Meta-Feature | Coef (Home, $H=0$) | Coef (Draw, $D=1$) | Coef (Away, $A=2$) |
|---|---|---|---|
| `dixon_coles_log_pH_over_pD` | `+0.0601` | `-0.0195` | `-0.0406` |
| `dixon_coles_log_pA_over_pD` | `-0.1134` | `-0.0387` | `+0.1521` |
| `elo_log_pH_over_pD` | `+0.1297` | `-0.0830` | `-0.0467` |
| `elo_log_pA_over_pD` | `-0.0133` | `-0.0774` | `+0.0907` |
| `logistic_regression_log_pH_over_pD` | `+0.0894` | `-0.0461` | `-0.0433` |
| `logistic_regression_log_pA_over_pD` | `-0.0735` | `+0.0176` | `+0.0559` |
| `random_forest_log_pH_over_pD` | `+0.0879` | `-0.0605` | `-0.0274` |
| `random_forest_log_pA_over_pD` | `-0.0514` | `-0.0100` | `+0.0614` |
| `lightgbm_log_pH_over_pD` | `-0.0125` | `+0.0535` | `-0.0410` |
| `lightgbm_log_pA_over_pD` | `+0.0145` | `-0.0297` | `+0.0153` |

---

## 5. Pre-Registered Ladder Rule Execution (`configs/chosen_combiner.yaml`) & Sanity Check

| Step | Candidate Combiner | Compared Against | Candidate RPS | Reference RPS | Mean $\Delta$ RPS | 95% Bootstrap CI | Entirely $< 0$? | Switched? | Headline After Step |
|---|---|---|---|---|---|---|---|---|---|
| Step 1 | `weighted_vote` | `simple_average` | 0.196898 | 0.196983 | `-0.000084` | `[-0.000338, +0.000150]` | No | No | **`simple_average`** |
| Step 2 | `stack` | `simple_average` | 0.197131 | 0.196983 | `+0.000149` | `[-0.000643, +0.000929]` | No | No | **`simple_average`** |

- **Chosen Headline Combiner:** **`simple_average`** (pooled dev RPS **`0.1970`** / `0.196983`).
- **Rule Explanation:** Retained starting headline 'simple_average' (pooled dev RPS 0.196983): neither 'weighted_vote' (diff -0.00008, 95% CI [-0.00034, +0.00015]) nor 'stack' (diff +0.00015, 95% CI [-0.00064, +0.00093]) had a 95% paired bootstrap confidence interval strictly below zero.
- **Hypothesis on Combiner Ladder Behaviour:** **Hypothesis:** Because all five base learners are already well-regularised and achieve similar development RPS (`0.1980` to `0.2000`), their equal-weight average (`simple_average`, RPS `0.1970`) captures nearly all of the variance-reduction benefit of ensembling (`4/5` dev seasons below the best single learner `elo`). Adding free meta-parameters in `stack` (30 coefficients + 3 intercepts over 10 collinear log-odds ratios) slightly increases out-of-sample estimation variance on finite meta-training windows, whereas `weighted_vote` (4 simplex degrees of freedom shrunk toward `1/5`) slightly edges `simple_average` without crossing the 95% bootstrap threshold.
- **Sanity Bounds Check (`0.190 <= RPS <= 0.2296`):** All three combiners fall strictly within `[0.190, 0.2296]` on the development set: `simple_average` (**`0.1970`**), `weighted_vote` (**`0.1969`**), `stack` (**`0.1971`**). No combiner scored below `0.190` RPS (so no leakage investigation is triggered) or above `0.2296`.