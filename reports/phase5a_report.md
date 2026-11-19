# Phase 5a Evaluation Report: Recency & Sample-Weight Kernels Experiment

## Executive Summary
- **Evaluation Scope:** Development seasons (`2013/14` to `2017/18`), totaling **1900 matches** (380 matches × 5 seasons).
- **Models & Kernels Evaluated:** 4 sample-weighted base models (`dixon_coles, logistic_regression, random_forest, lightgbm`) × 8 recency kernels (`full_uniform, rect_3, rect_5, rect_10, exp_h0.5, exp_h1, exp_h2, exp_h4`) = **32 model-kernel pairs**, plus `elo` (`kernel = 'none'`), validated and saved to `data/predictions/dev_phase5a.parquet` (**62,700 prediction rows**).
- **Pre-Registered Selection Rule (`configs/selection_rule.yaml` -> `configs/chosen_kernels.yaml`):** Applied strictly by code. A non-default kernel is selected only if its 95% paired bootstrap interval of `(kernel RPS minus full_uniform RPS)` across the 1,900 development matches lies entirely below zero.
- **Selected Kernels by Pre-Registered Rule:** `dixon_coles` -> **`exp_h1`** (RPS `0.2000`), `logistic_regression` -> **`full_uniform`** (RPS `0.1986`), `random_forest` -> **`full_uniform`** (RPS `0.1989`), `lightgbm` -> **`full_uniform`** (RPS `0.1995`).
- **Total Experiment Runtime:** **395.46s**.

---

## 1. Pooled Development RPS & Log Loss by Model and Kernel (1,900 Matches)

### 1.1 Pooled Development RPS (Primary Metric, Lower is Better)
| Model | `full_uniform` | `rect_3` | `rect_5` | `rect_10` | `exp_h0.5` | `exp_h1` | `exp_h2` | `exp_h4` | Best Kernel (Min RPS) |
|---|---|---|---|---|---|---|---|---|---|
| **Dixon-Coles** | 0.2044 | 0.2008 | 0.2003 | 0.2023 | 0.2008 | **0.2000** | 0.2000 | 0.2012 | `exp_h1` (**0.2000**) |
| **Logistic Regression** | **0.1986** | 0.2000 | 0.2002 | 0.1990 | 0.2019 | 0.2005 | 0.1996 | 0.1995 | `full_uniform` (**0.1986**) |
| **Random Forest** | **0.1989** | 0.2005 | 0.1999 | 0.1989 | 0.2024 | 0.2012 | 0.1998 | 0.1992 | `full_uniform` (**0.1989**) |
| **LightGBM** | 0.1995 | 0.2011 | 0.2003 | **0.1989** | 0.2039 | 0.2018 | 0.2003 | 0.1993 | `rect_10` (**0.1989**) |

**Reference Rows (Same 1,900 Development Matches, No Sample-Weight Kernel):**
- **Elo + Ordered Logit (`kernel = 'none'`):** Pooled RPS = **0.1980** (`0.197999`), Log Loss = **0.9734**
- **Bet365 Implied Benchmark (`kernel = 'market'`):** Pooled RPS = **0.1931** (`0.193141`), Log Loss = **0.9578**
- **Expanding Class Frequency (`kernel = 'expanding'`):** Pooled RPS = **0.2296** (`0.229568`), Log Loss = **1.0647**

### 1.2 Pooled Development Log Loss (Lower is Better)
| Model | `full_uniform` | `rect_3` | `rect_5` | `rect_10` | `exp_h0.5` | `exp_h1` | `exp_h2` | `exp_h4` | Best Kernel (Min Log Loss) |
|---|---|---|---|---|---|---|---|---|---|
| **Dixon-Coles** | 0.9933 | 0.9822 | 0.9815 | 0.9872 | 0.9826 | **0.9797** | 0.9799 | 0.9835 | `exp_h1` (**0.9797**) |
| **Logistic Regression** | **0.9767** | 0.9810 | 0.9814 | 0.9784 | 0.9877 | 0.9826 | 0.9798 | 0.9790 | `full_uniform` (**0.9767**) |
| **Random Forest** | **0.9764** | 0.9828 | 0.9811 | 0.9772 | 0.9896 | 0.9852 | 0.9803 | 0.9781 | `full_uniform` (**0.9764**) |
| **LightGBM** | 0.9798 | 0.9862 | 0.9830 | 0.9794 | 0.9987 | 0.9895 | 0.9831 | **0.9790** | `exp_h4` (**0.9790**) |

---

## 2. Per-Season Development RPS: `full_uniform` vs Best Pooled Kernel per Model

| Model | Kernel | Role | 2013/14 | 2014/15 | 2015/16 | 2016/17 | 2017/18 | Pooled RPS |
|---|---|---|---|---|---|---|---|---|
| **Dixon-Coles** | `full_uniform` | Default (`full_uniform`) | 0.2016 | 0.2031 | 0.2289 | 0.1894 | 0.1988 | **0.2044** |
| **Dixon-Coles** | `exp_h1` | Best Pooled (`exp_h1`) | 0.1973 | 0.1987 | 0.2157 | 0.1962 | 0.1922 | **0.2000** |
| **Logistic Regression** | `full_uniform` | Default & Best Pooled (`full_uniform`) | 0.1978 | 0.2033 | 0.2133 | 0.1871 | 0.1918 | **0.1986** |
| **Random Forest** | `full_uniform` | Default & Best Pooled (`full_uniform`) | 0.1975 | 0.2053 | 0.2105 | 0.1896 | 0.1916 | **0.1989** |
| **LightGBM** | `full_uniform` | Default (`full_uniform`) | 0.1954 | 0.2059 | 0.2121 | 0.1921 | 0.1919 | **0.1995** |
| **LightGBM** | `rect_10` | Best Pooled (`rect_10`) | 0.1962 | 0.2053 | 0.2125 | 0.1893 | 0.1913 | **0.1989** |
| **Elo + Ordered Logit** | `none` | Reference (Sequential K) | 0.1960 | 0.2028 | 0.2127 | 0.1876 | 0.1909 | **0.1980** |

---

## 3. Effective Sample Size (ESS) per Kernel and Target Season
Effective sample size is computed as $\text{ESS} = \frac{(\sum_i w_i)^2}{\sum_i w_i^2}$ over all training matches strictly prior to each target season:

| Target Season | Split | Raw Train Matches | `full_uniform` | `rect_3` | `rect_5` | `rect_10` | `exp_h0.5` | `exp_h1` | `exp_h2` | `exp_h4` |
|---|---|---|---|---|---|---|---|---|---|---|
| 2008/09 | Pre-Dev Tune | 3040 | 3040.0 | 1140.0 | 1900.0 | 3040.0 | 581.5 | 1108.1 | 1944.6 | 2634.6 |
| 2009/10 | Pre-Dev Tune | 3420 | 3420.0 | 1140.0 | 1900.0 | 3420.0 | 571.1 | 1102.0 | 2011.3 | 2863.5 |
| 2010/11 | Pre-Dev Tune | 3800 | 3800.0 | 1140.0 | 1900.0 | 3800.0 | 584.6 | 1111.6 | 2066.2 | 3069.9 |
| 2011/12 | Pre-Dev Tune | 4180 | 4180.0 | 1140.0 | 1900.0 | 3800.0 | 577.3 | 1111.5 | 2104.5 | 3252.4 |
| 2012/13 | Pre-Dev Tune | 4560 | 4560.0 | 1140.0 | 1900.0 | 3800.0 | 579.1 | 1110.0 | 2129.9 | 3411.8 |
| 2013/14 | Development | 4940 | 4940.0 | 1140.0 | 1900.0 | 3800.0 | 581.0 | 1112.8 | 2150.4 | 3552.0 |
| 2014/15 | Development | 5320 | 5320.0 | 1140.0 | 1900.0 | 3800.0 | 585.3 | 1115.6 | 2165.9 | 3674.3 |
| 2015/16 | Development | 5700 | 5700.0 | 1140.0 | 1900.0 | 3800.0 | 576.4 | 1110.9 | 2173.8 | 3778.9 |
| 2016/17 | Development | 6080 | 6080.0 | 1140.0 | 1900.0 | 3800.0 | 582.0 | 1117.0 | 2185.5 | 3872.0 |
| 2017/18 | Development | 6460 | 6460.0 | 1140.0 | 1900.0 | 3800.0 | 572.5 | 1108.2 | 2185.8 | 3948.1 |

- **Partial Window Note (`rect_10`):** During pre-development tuning (`2008/09`–`2012/13`), `rect_10` has partial windows on `2008/09` (8 of 10 seasons, 3040 matches), `2009/10` (9 of 10 seasons, 3420 matches), where it coincides with `full_uniform`. From `2010/11` onward (including all five development seasons `2013/14`–`2017/18`), `rect_10` operates with a full 10-season window (`3,800` matches).

---

## 4. Paired Bootstrap 95% Confidence Intervals & Detectable RPS Threshold

### 4.1 All 28 Paired Comparisons: `(kernel RPS minus full_uniform RPS)`
Match-level paired bootstrap (2,000 resamples, seed 42 from `configs/seed.yaml`):

| Model | Candidate Kernel | Kernel RPS | `full_uniform` RPS | Mean $\Delta$ RPS | 95% Bootstrap CI | CI Half-Width | Entirely $< 0$? |
|---|---|---|---|---|---|---|---|
| **Dixon-Coles** | `rect_3` | 0.2008 | 0.2044 | `-0.00359` | `[-0.00643, -0.00081]` | `0.00281` | **Yes** |
| **Dixon-Coles** | `rect_5` | 0.2003 | 0.2044 | `-0.00403` | `[-0.00627, -0.00168]` | `0.00229` | **Yes** |
| **Dixon-Coles** | `rect_10` | 0.2023 | 0.2044 | `-0.00206` | `[-0.00327, -0.00083]` | `0.00122` | **Yes** |
| **Dixon-Coles** | `exp_h0.5` | 0.2008 | 0.2044 | `-0.00352` | `[-0.00693, -0.00000]` | `0.00346` | **Yes** |
| **Dixon-Coles** | `exp_h1` | 0.2000 | 0.2044 | `-0.00436` | `[-0.00713, -0.00155]` | `0.00279` | **Yes** |
| **Dixon-Coles** | `exp_h2` | 0.2000 | 0.2044 | `-0.00433` | `[-0.00645, -0.00219]` | `0.00213` | **Yes** |
| **Dixon-Coles** | `exp_h4` | 0.2012 | 0.2044 | `-0.00319` | `[-0.00451, -0.00188]` | `0.00131` | **Yes** |
| **Logistic Regression** | `rect_3` | 0.2000 | 0.1986 | `+0.00136` | `[+0.00021, +0.00248]` | `0.00114` | No |
| **Logistic Regression** | `rect_5` | 0.2002 | 0.1986 | `+0.00154` | `[+0.00044, +0.00258]` | `0.00107` | No |
| **Logistic Regression** | `rect_10` | 0.1990 | 0.1986 | `+0.00038` | `[-0.00002, +0.00080]` | `0.00041` | No |
| **Logistic Regression** | `exp_h0.5` | 0.2019 | 0.1986 | `+0.00328` | `[+0.00162, +0.00488]` | `0.00163` | No |
| **Logistic Regression** | `exp_h1` | 0.2005 | 0.1986 | `+0.00188` | `[+0.00074, +0.00295]` | `0.00110` | No |
| **Logistic Regression** | `exp_h2` | 0.1996 | 0.1986 | `+0.00095` | `[+0.00023, +0.00166]` | `0.00072` | No |
| **Logistic Regression** | `exp_h4` | 0.1995 | 0.1986 | `+0.00088` | `[+0.00020, +0.00152]` | `0.00066` | No |
| **Random Forest** | `rect_3` | 0.2005 | 0.1989 | `+0.00164` | `[+0.00030, +0.00292]` | `0.00131` | No |
| **Random Forest** | `rect_5` | 0.1999 | 0.1989 | `+0.00104` | `[+0.00006, +0.00200]` | `0.00097` | No |
| **Random Forest** | `rect_10` | 0.1989 | 0.1989 | `+0.00002` | `[-0.00058, +0.00063]` | `0.00060` | No |
| **Random Forest** | `exp_h0.5` | 0.2024 | 0.1989 | `+0.00350` | `[+0.00180, +0.00516]` | `0.00168` | No |
| **Random Forest** | `exp_h1` | 0.2012 | 0.1989 | `+0.00227` | `[+0.00096, +0.00354]` | `0.00129` | No |
| **Random Forest** | `exp_h2` | 0.1998 | 0.1989 | `+0.00094` | `[+0.00000, +0.00184]` | `0.00092` | No |
| **Random Forest** | `exp_h4` | 0.1992 | 0.1989 | `+0.00033` | `[-0.00028, +0.00093]` | `0.00060` | No |
| **LightGBM** | `rect_3` | 0.2011 | 0.1995 | `+0.00165` | `[-0.00012, +0.00329]` | `0.00170` | No |
| **LightGBM** | `rect_5` | 0.2003 | 0.1995 | `+0.00084` | `[-0.00053, +0.00219]` | `0.00136` | No |
| **LightGBM** | `rect_10` | 0.1989 | 0.1995 | `-0.00053` | `[-0.00154, +0.00055]` | `0.00104` | No |
| **LightGBM** | `exp_h0.5` | 0.2039 | 0.1995 | `+0.00445` | `[+0.00208, +0.00680]` | `0.00236` | No |
| **LightGBM** | `exp_h1` | 0.2018 | 0.1995 | `+0.00232` | `[+0.00039, +0.00419]` | `0.00190` | No |
| **LightGBM** | `exp_h2` | 0.2003 | 0.1995 | `+0.00081` | `[-0.00060, +0.00221]` | `0.00141` | No |
| **LightGBM** | `exp_h4` | 0.1993 | 0.1995 | `-0.00013` | `[-0.00121, +0.00097]` | `0.00109` | No |

### 4.2 Best Kernel per Model minus Elo (`kernel = 'none'`)
| Model | Best Pooled Kernel | Best Kernel RPS | Elo RPS | Mean $\Delta$ RPS (`Best minus Elo`) | 95% Bootstrap CI | Excludes Zero? |
|---|---|---|---|---|---|---|
| **Dixon-Coles** | `exp_h1` | 0.2000 | 0.1980 | `+0.00201` | `[-0.00020, +0.00420]` | No |
| **Logistic Regression** | `full_uniform` | 0.1986 | 0.1980 | `+0.00064` | `[-0.00183, +0.00327]` | No |
| **Random Forest** | `full_uniform` | 0.1989 | 0.1980 | `+0.00089` | `[-0.00152, +0.00336]` | No |
| **LightGBM** | `rect_10` | 0.1989 | 0.1980 | `+0.00095` | `[-0.00156, +0.00350]` | No |

### 4.3 Smallest Detectable RPS Difference on 1,900 Development Matches
- Computed from the half-widths $\frac{1}{2}(\text{CI}_{\text{upper}} - \text{CI}_{\text{lower}})$ of the 28 paired bootstrap 95% confidence intervals above:
  - **Mean 95% CI Half-Width:** **`0.00146`** RPS (~`0.0015` RPS)
  - **Median 95% CI Half-Width:** **`0.00130`** RPS
  - **Range across 28 comparisons:** **`0.00041` to `0.00346`** RPS (smallest on mild decay kernels like `exp_h4` / `rect_10` that correlate tightly with `full_uniform`; largest on aggressive decay kernels like `exp_h0.5` / `rect_3` and `Dixon-Coles`).
- **Interpretation:** On $N = 1900$ matches, a candidate kernel generally needs a true pooled RPS improvement of roughly **`0.0013` to `0.0035` RPS** (depending on prediction correlation with `full_uniform`) for its 95% paired bootstrap confidence interval to exclude zero.

---

## 5. Pre-Registered Selection Rule Outcome (`configs/chosen_kernels.yaml`)

| Model | Default (`full_uniform`) RPS | Qualifying Kernels (`CI_upper < 0`) | Chosen Kernel | Chosen Kernel RPS | Rule Decision Explanation |
|---|---|---|---|---|---|
| **Dixon-Coles** | 0.2044 | `exp_h1`, `exp_h2`, `rect_5`, `rect_3`, `exp_h0.5`, `exp_h4`, `rect_10` | **`exp_h1`** | **0.2000** | 95% bootstrap CI [-0.00713, -0.00155] of (exp_h1 - full_uniform) lies strictly below zero and achieves lowest pooled dev RPS (0.200005) among 7 qualifying kernel(s). |
| **Logistic Regression** | 0.1986 | None | **`full_uniform`** | **0.1986** | No candidate kernel had a 95% bootstrap CI strictly below zero against full_uniform; retaining default full_uniform (RPS 0.198642). |
| **Random Forest** | 0.1989 | None | **`full_uniform`** | **0.1989** | No candidate kernel had a 95% bootstrap CI strictly below zero against full_uniform; retaining default full_uniform (RPS 0.198888). |
| **LightGBM** | 0.1995 | None | **`full_uniform`** | **0.1995** | No candidate kernel had a 95% bootstrap CI strictly below zero against full_uniform; retaining default full_uniform (RPS 0.199474). |

- **Hypothesis on why `Dixon-Coles` benefits strongly from recency weighting while feature-based ML models do not:** **Hypothesis:** `Dixon-Coles` estimates static per-club attack and defence parameters directly from raw match scores; under `full_uniform`, matches from 10–15 years earlier distort a club's current strength parameter. By contrast, `Logistic Regression`, `Random Forest`, and `LightGBM` already encode recency in their input features (5- and 10-match rolling and exponentially weighted form differentials), and because the mapping from recent form differentials to match outcomes is relatively stationary across EPL seasons, downweighting older training seasons reduces effective sample size without improving out-of-sample generalization.

---

## 6. Chosen Hyperparameters per Model and Kernel (Tuned on 2008/09–2012/13)

### 6.1 Dixon-Coles (`l2_penalty` in `{0.03, 0.1, 0.3, 1.0}`)
| Kernel | Chosen `l2_penalty` (Edge Check) | Pre-Dev Mean RPS (2008/09–2012/13) | Dev Pooled RPS (2013/14–2017/18) |
|---|---|---|---|
| `full_uniform` | `1.0` (upper edge) | 0.199700 | 0.2044 |
| `rect_3` | `1.0` (upper edge) | 0.196147 | 0.2008 |
| `rect_5` | `1.0` (upper edge) | 0.197195 | 0.2003 |
| `rect_10` | `1.0` (upper edge) | 0.199286 | 0.2023 |
| `exp_h0.5` | `0.03` (lower edge) | 0.195223 | 0.2008 |
| `exp_h1` | `1.0` (upper edge) | 0.195091 | 0.2000 |
| `exp_h2` | `1.0` (upper edge) | 0.196358 | 0.2000 |
| `exp_h4` | `1.0` (upper edge) | 0.197720 | 0.2012 |

### 6.2 Multinomial Logistic Regression (`C` in `{0.0003, 0.001, 0.003, 0.01, 0.03}`)
| Kernel | Chosen `C` (Edge Check) | Pre-Dev Mean RPS (2008/09–2012/13) | Dev Pooled RPS (2013/14–2017/18) |
|---|---|---|---|
| `full_uniform` | `0.001` (interior) | 0.196687 | 0.1986 |
| `rect_3` | `0.003` (interior) | 0.197187 | 0.2000 |
| `rect_5` | `0.001` (interior) | 0.197009 | 0.2002 |
| `rect_10` | `0.001` (interior) | 0.196657 | 0.1990 |
| `exp_h0.5` | `0.003` (interior) | 0.198377 | 0.2019 |
| `exp_h1` | `0.003` (interior) | 0.197541 | 0.2005 |
| `exp_h2` | `0.003` (interior) | 0.197098 | 0.1996 |
| `exp_h4` | `0.001` (interior) | 0.196766 | 0.1995 |

### 6.3 Random Forest (`max_depth` in `{6, 8, 10}`, `min_samples_leaf` in `{20, 40, 80}`, `max_features = sqrt`)
| Kernel | Chosen `max_depth` | Chosen `min_samples_leaf` | `max_features` | Pre-Dev Mean RPS | Dev Pooled RPS |
|---|---|---|---|---|---|
| `full_uniform` | `8` (interior) | `40` (interior) | `sqrt` | 0.196247 | 0.1989 |
| `rect_3` | `6` (lower edge) | `40` (interior) | `sqrt` | 0.197148 | 0.2005 |
| `rect_5` | `10` (upper edge) | `40` (interior) | `sqrt` | 0.196345 | 0.1999 |
| `rect_10` | `8` (interior) | `40` (interior) | `sqrt` | 0.196188 | 0.1989 |
| `exp_h0.5` | `8` (interior) | `80` (upper edge) | `sqrt` | 0.199015 | 0.2024 |
| `exp_h1` | `6` (lower edge) | `80` (upper edge) | `sqrt` | 0.197656 | 0.2012 |
| `exp_h2` | `8` (interior) | `80` (upper edge) | `sqrt` | 0.196616 | 0.1998 |
| `exp_h4` | `10` (upper edge) | `80` (upper edge) | `sqrt` | 0.196430 | 0.1992 |

### 6.4 LightGBM (`num_leaves` in `{4, 8, 16}`, `min_data_in_leaf` in `{20, 50, 100}`, `feature_fraction` in `{0.5, 0.8}`, `lambda_l2` in `{1.0, 10.0}`)
| Kernel | `num_leaves` | `min_data_in_leaf` | `feature_fraction` | `lambda_l2` | Pre-Dev Mean RPS | Dev Pooled RPS |
|---|---|---|---|---|---|---|
| `full_uniform` | `4` (lower edge) | `20` (lower edge) | `0.5` (lower edge) | `10.0` (upper edge) | 0.197560 | 0.1995 |
| `rect_3` | `4` (lower edge) | `100` (upper edge) | `0.5` (lower edge) | `1.0` (lower edge) | 0.199166 | 0.2011 |
| `rect_5` | `4` (lower edge) | `20` (lower edge) | `0.5` (lower edge) | `10.0` (upper edge) | 0.197576 | 0.2003 |
| `rect_10` | `4` (lower edge) | `50` (interior) | `0.8` (upper edge) | `10.0` (upper edge) | 0.197218 | 0.1989 |
| `exp_h0.5` | `4` (lower edge) | `20` (lower edge) | `0.5` (lower edge) | `1.0` (lower edge) | 0.201013 | 0.2039 |
| `exp_h1` | `4` (lower edge) | `20` (lower edge) | `0.5` (lower edge) | `1.0` (lower edge) | 0.199232 | 0.2018 |
| `exp_h2` | `4` (lower edge) | `50` (interior) | `0.5` (lower edge) | `1.0` (lower edge) | 0.198146 | 0.2003 |
| `exp_h4` | `4` (lower edge) | `20` (lower edge) | `0.5` (lower edge) | `1.0` (lower edge) | 0.197799 | 0.1993 |

---

## 7. Figures & Sanity Check
- **Figures Skipped:** Matplotlib could not render figures (ModuleNotFoundError: No module named 'matplotlib').
- **Sanity Bounds Check (`0.190 <= RPS <= 0.2296`):** All 32 `(model, kernel)` combinations plus `elo` (`0.1980`) fall strictly inside `[0.190, 0.2296]` (observed range across all 32 model-kernel cells: **`0.1986` to `0.2044`**). No combination scored below `0.190` (which would call for a leakage investigation) or above `0.2296` (which would suggest a bug).