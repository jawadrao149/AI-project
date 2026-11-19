# Phase 5b Evaluation Report: Model Staleness & Multi-Season Decay Experiment

## Executive Summary
- **Evaluation Scope:** Development target seasons (`2013/14` to `2017/18`), trained once at each cutoff season $c \in \{`2012/13`, `2013/14`, `2014/15`, `2015/16`, `2016/17`\}$ and evaluated without retraining at forecast horizons $h \in \{1, 2, 3, 4, 5\}$ seasons ahead (`5, 4, 3, 2, 1` cutoff-target season pairs = `1,900, 1,520, 1,140, 760, 380` matches per horizon; **15 pairs = 5,700 match predictions per model series**, **34,200 total rows** in `data/predictions/dev_phase5b_decay.parquet`).
- **Step 0 (One-Time Dixon-Coles `l2_penalty` Grid Extension to `[0.3, 1.0, 3.0, 10.0]`):** Under the extended grid, `exp_h1` (`l2_penalty = 1.0`) and `exp_h2` (`l2_penalty = 3.0`) are strictly interior points, whereas 5 kernels (`full_uniform`, `rect_3`, `rect_5`, `rect_10`, `exp_h4`) sit at the upper edge (`10.0`) and `exp_h0.5` sits at the lower edge (`0.3`); per instructions, no further grid extension is performed. Re-applying `configs/selection_rule.yaml` unchanged by code selects **`exp_h1`** (old chosen kernel: `exp_h1`, changed: **`False`**; pooled dev RPS `0.200005` -> `0.200005`).
- **Total Experiment Runtime:** **13.70s**.

---

## 1. Step 0: One-Time Extension of the Dixon-Coles `l2_penalty` Grid
Dixon-Coles was re-tuned once on the pre-development seasons (`2008/09` to `2012/13`) with `l2_penalty` in `[0.3, 1.0, 3.0, 10.0]` (replacing `[0.03, 0.1, 0.3, 1.0]`), only the Dixon-Coles development predictions across all 8 kernels were re-run in `data/predictions/dev_phase5a.parquet`, and `configs/selection_rule.yaml` was re-applied unchanged by code:

| Kernel | Old `l2_penalty` | New `l2_penalty` (Edge Check) | Old Pre-Dev Mean RPS | New Pre-Dev Mean RPS | Old Pooled Dev RPS | New Pooled Dev RPS | $\Delta$ Dev RPS (New minus Old) | New 95% CI vs `full_uniform` |
|---|---|---|---|---|---|---|---|---|
| `full_uniform` | `1.0` | `10.0` (upper edge) | 0.199700 | 0.199445 | 0.204366 (`0.2044`) | **0.204151** (`0.2042`) | `-0.000215` | `[+0.00000, +0.00000]` (baseline) |
| `rect_3` | `1.0` | `10.0` (upper edge) | 0.196147 | 0.195900 | 0.200777 (`0.2008`) | **0.201096** (`0.2011`) | `+0.000319` | `[-0.00576, -0.00046]` |
| `rect_5` | `1.0` | `10.0` (upper edge) | 0.197195 | 0.197014 | 0.200333 (`0.2003`) | **0.200338** (`0.2003`) | `+0.000005` | `[-0.00600, -0.00167]` |
| `rect_10` | `1.0` | `10.0` (upper edge) | 0.199286 | 0.199048 | 0.202307 (`0.2023`) | **0.202032** (`0.2020`) | `-0.000275` | `[-0.00325, -0.00100]` |
| `exp_h0.5` | `0.03` | `0.3` (lower edge) | 0.195223 | 0.195450 | 0.200841 (`0.2008`) | **0.200983** (`0.2010`) | `+0.000142` | `[-0.00660, +0.00033]` |
| `exp_h1` | `1.0` | `1.0` (interior) | 0.195091 | 0.195091 | 0.200005 (`0.2000`) | **0.200005** (`0.2000`) | `+0.000000` | `[-0.00683, -0.00140]` |
| `exp_h2` | `1.0` | `3.0` (interior) | 0.196358 | 0.196148 | 0.200036 (`0.2000`) | **0.200039** (`0.2000`) | `+0.000003` | `[-0.00617, -0.00208]` |
| `exp_h4` | `1.0` | `10.0` (upper edge) | 0.197720 | 0.197413 | 0.201174 (`0.2012`) | **0.201161** (`0.2012`) | `-0.000013` | `[-0.00431, -0.00169]` |

- **Edge Check & Selection Rule Outcome:** For `exp_h1` (`l2_penalty = 1.0`) and `exp_h2` (`l2_penalty = 3.0`), the chosen hyperparameter now lies strictly in the interior of `[0.3, 1.0, 3.0, 10.0]`. For `full_uniform`, `rect_3`, `rect_5`, `rect_10`, `exp_h4`, the chosen value (`10.0`) sits at the upper edge of `[0.3, 1.0, 3.0, 10.0]`, and for `exp_h0.5` (`0.3`) it sits at the lower edge; per specification, we report this boundary status and do not extend the grid further. 6 of 7 non-default kernels have 95% paired bootstrap CIs strictly below zero against `full_uniform` (`0.204151`), and **`exp_h1`** remains the chosen kernel with the lowest pooled development RPS (**`0.200005`**, unchanged).

---

## 2. Protocol & Exact Definition of "Frozen" by Model Family
For each cutoff season $c \in \{\text{2012/13}, \text{2013/14}, \text{2014/15}, \text{2015/16}, \text{2016/17}\}$, each model is trained **once** on all seasons up to and including $c$ (every training match has `Date` strictly earlier than the first match of season $c+1$), with kernel sample weights computed relative to the first match date of season $c+1$. The fitted model is then frozen and used to predict every subsequent development season $c+h$ ($h = 1, \dots, 5$) without retraining:

1. **Dixon-Coles (`exp_h1` and `full_uniform`) — Zero New Information After Cutoff $c$:** Keeps its fitted club attack parameters $a_i$, defence parameters $d_i$, home advantage $\gamma$, low-score dependence parameter $\rho$, and bottom-3 promoted-club fallback strengths from cutoff season $c$ completely static across horizons $h = 1..5$. It reads only fixture team identities (`HomeTeam`, `AwayTeam`) and receives no post-cutoff match outcomes or shot statistics.
2. **Elo + Ordered Logit (`kernel = 'none'`) — Zero New Information After Cutoff $c$:** Runs sequential date-grouped Elo updates through the end of cutoff season $c$ and fits the ordered-logit parameters $(\beta, \theta_1, \theta_2)$ on the pre-match rating differences up to season $c$. At the transition out of completed training season $c$, it applies the single end-of-season-$c$ regression toward the mean (`season_regression = 0.2`) and computes the promoted-club fallback rating from the 3 lowest-rated clubs of season $c$, and then **freezes all ratings and ordered-logit parameters across all future seasons $c+1, \dots, c+5$ with no matchday updates and no further between-season regressions**. (For completeness, without even the single end-of-season-$c$ transition regression, raw end-of-$c$ Elo scores $h=1$: `0.2017`, $h=2$: `0.2036`, $h=3$: `0.2017`, $h=4$: `0.1895`, $h=5$: `0.1930`; applying the single end-of-$c$ transition matches the Phase 4b `elo_frozen` definition and matches opening-day `dev_phase4a.parquet` Elo predictions identically.)
3. **Feature-Based ML Models (`logistic_regression`, `random_forest`, `lightgbm` with `full_uniform`) — Frozen Parameters, Fresh Pre-Kickoff Features:** Keep their fitted classifier parameters, training-window median imputers, and (for logistic regression) feature standardizer fixed at their cutoff-$c$ values across horizons $h = 1..5$, but read pre-match features from `data/processed/features.parquet` computed from results and shots observed strictly before each kickoff in season $c+h$. Consequently, **the feature-based models continue to receive fresh pre-kickoff team-form measurements while their learned feature-to-probability mapping is frozen, whereas Dixon-Coles and Elo receive no new information of any kind after cutoff season $c$**.

> **Important Methodological Note on Horizons 4 and 5:** Horizon $h = 1$ averages over all 5 cutoff-target pairs (`1,900` matches across `2013/14`–`2017/18`), $h = 2$ over 4 pairs (`1,520` matches), and $h = 3$ over 3 pairs (`1,140` matches), whereas **horizon $h = 4$ rests on only 2 cutoff-target pairs (`760` matches in target seasons `2016/17` and `2017/18`) and horizon $h = 5$ rests on a single cutoff-target pair (`380` matches in target season `2017/18` from cutoff `2012/13`)**. **Hypothesis:** Because `2016/17` and `2017/18` had lower match outcome predictability loss for favourites (Bet365 RPS `0.1810` in `2016/17` and `0.1862` in `2017/18`, compared to `0.2098` in `2015/16`), raw mean RPS is lower at $h = 4$ and $h = 5$ due to target-season composition, and even paired differences at $h = 4, 5$ provide weak evidence confounded with single-season variation.

---

## 3. Frozen Model Performance & Excess RPS Over Bet365 by Horizon
Match-level paired bootstrap 95% confidence intervals (`2,000` resamples, project seed `42`) on `(Frozen Model RPS minus Bet365 RPS)` evaluated on the identical matches at each horizon:

| Model (`kernel`) | Horizon $h$ | Cutoff-Target Pairs | Matches | Frozen Mean RPS | Bet365 Mean RPS (Same Matches) | Excess RPS (`Model minus Bet365`) | 95% Bootstrap CI | Evidence Strength |
|---|---|---|---|---|---|---|---|---|
| **Dixon-Coles (chosen: `exp_h1`)** | $h = 1$ | 5 | 1900 | **0.2000** | 0.1931 | `+0.00686` | `[+0.00400, +0.00974]` | 5 pairs |
| **Dixon-Coles (chosen: `exp_h1`)** | $h = 2$ | 4 | 1520 | **0.2036** | 0.1935 | `+0.01009` | `[+0.00643, +0.01377]` | 4 pairs |
| **Dixon-Coles (chosen: `exp_h1`)** | $h = 3$ | 3 | 1140 | **0.2027** | 0.1923 | `+0.01036` | `[+0.00614, +0.01472]` | 3 pairs |
| **Dixon-Coles (chosen: `exp_h1`)** | $h = 4$ | 2 | 760 | **0.1923** | 0.1836 | `+0.00875` | `[+0.00355, +0.01391]` | Weak (1–2 pairs, season-confounded) |
| **Dixon-Coles (chosen: `exp_h1`)** | $h = 5$ | 1 | 380 | **0.1957** | 0.1862 | `+0.00947` | `[+0.00154, +0.01716]` | Weak (1–2 pairs, season-confounded) |
| **Dixon-Coles (`full_uniform`)** | $h = 1$ | 5 | 1900 | **0.2042** | 0.1931 | `+0.01101` | `[+0.00751, +0.01439]` | 5 pairs |
| **Dixon-Coles (`full_uniform`)** | $h = 2$ | 4 | 1520 | **0.2064** | 0.1935 | `+0.01295` | `[+0.00885, +0.01707]` | 4 pairs |
| **Dixon-Coles (`full_uniform`)** | $h = 3$ | 3 | 1140 | **0.2075** | 0.1923 | `+0.01516` | `[+0.01027, +0.02040]` | 3 pairs |
| **Dixon-Coles (`full_uniform`)** | $h = 4$ | 2 | 760 | **0.1959** | 0.1836 | `+0.01234` | `[+0.00641, +0.01849]` | Weak (1–2 pairs, season-confounded) |
| **Dixon-Coles (`full_uniform`)** | $h = 5$ | 1 | 380 | **0.2030** | 0.1862 | `+0.01685` | `[+0.00721, +0.02642]` | Weak (1–2 pairs, season-confounded) |
| **Elo + Ordered Logit (`none`, frozen)** | $h = 1$ | 5 | 1900 | **0.2020** | 0.1931 | `+0.00887` | `[+0.00578, +0.01194]` | 5 pairs |
| **Elo + Ordered Logit (`none`, frozen)** | $h = 2$ | 4 | 1520 | **0.2031** | 0.1935 | `+0.00963` | `[+0.00597, +0.01335]` | 4 pairs |
| **Elo + Ordered Logit (`none`, frozen)** | $h = 3$ | 3 | 1140 | **0.2012** | 0.1923 | `+0.00886` | `[+0.00468, +0.01318]` | 3 pairs |
| **Elo + Ordered Logit (`none`, frozen)** | $h = 4$ | 2 | 760 | **0.1907** | 0.1836 | `+0.00716` | `[+0.00185, +0.01241]` | Weak (1–2 pairs, season-confounded) |
| **Elo + Ordered Logit (`none`, frozen)** | $h = 5$ | 1 | 380 | **0.1936** | 0.1862 | `+0.00744` | `[-0.00034, +0.01531]` | Weak (1–2 pairs, season-confounded) |
| **Logistic Regression (`full_uniform`)** | $h = 1$ | 5 | 1900 | **0.1986** | 0.1931 | `+0.00550` | `[+0.00279, +0.00824]` | 5 pairs |
| **Logistic Regression (`full_uniform`)** | $h = 2$ | 4 | 1520 | **0.1988** | 0.1935 | `+0.00535` | `[+0.00248, +0.00819]` | 4 pairs |
| **Logistic Regression (`full_uniform`)** | $h = 3$ | 3 | 1140 | **0.1973** | 0.1923 | `+0.00493` | `[+0.00160, +0.00855]` | 3 pairs |
| **Logistic Regression (`full_uniform`)** | $h = 4$ | 2 | 760 | **0.1891** | 0.1836 | `+0.00553` | `[+0.00132, +0.00970]` | Weak (1–2 pairs, season-confounded) |
| **Logistic Regression (`full_uniform`)** | $h = 5$ | 1 | 380 | **0.1925** | 0.1862 | `+0.00629` | `[+0.00099, +0.01190]` | Weak (1–2 pairs, season-confounded) |
| **Random Forest (`full_uniform`)** | $h = 1$ | 5 | 1900 | **0.1989** | 0.1931 | `+0.00575` | `[+0.00319, +0.00832]` | 5 pairs |
| **Random Forest (`full_uniform`)** | $h = 2$ | 4 | 1520 | **0.1991** | 0.1935 | `+0.00561` | `[+0.00277, +0.00831]` | 4 pairs |
| **Random Forest (`full_uniform`)** | $h = 3$ | 3 | 1140 | **0.1968** | 0.1923 | `+0.00451` | `[+0.00106, +0.00792]` | 3 pairs |
| **Random Forest (`full_uniform`)** | $h = 4$ | 2 | 760 | **0.1907** | 0.1836 | `+0.00710` | `[+0.00285, +0.01131]` | Weak (1–2 pairs, season-confounded) |
| **Random Forest (`full_uniform`)** | $h = 5$ | 1 | 380 | **0.1924** | 0.1862 | `+0.00621` | `[+0.00085, +0.01146]` | Weak (1–2 pairs, season-confounded) |
| **LightGBM (`full_uniform`)** | $h = 1$ | 5 | 1900 | **0.1995** | 0.1931 | `+0.00633` | `[+0.00364, +0.00904]` | 5 pairs |
| **LightGBM (`full_uniform`)** | $h = 2$ | 4 | 1520 | **0.2000** | 0.1935 | `+0.00655` | `[+0.00362, +0.00956]` | 4 pairs |
| **LightGBM (`full_uniform`)** | $h = 3$ | 3 | 1140 | **0.1973** | 0.1923 | `+0.00503` | `[+0.00170, +0.00862]` | 3 pairs |
| **LightGBM (`full_uniform`)** | $h = 4$ | 2 | 760 | **0.1894** | 0.1836 | `+0.00583` | `[+0.00161, +0.00993]` | Weak (1–2 pairs, season-confounded) |
| **LightGBM (`full_uniform`)** | $h = 5$ | 1 | 380 | **0.1924** | 0.1862 | `+0.00623` | `[+0.00117, +0.01150]` | Weak (1–2 pairs, season-confounded) |

---

## 4. The Cost of Not Retraining: `Frozen minus Retrained` RPS by Horizon
For each target season $s = c+h$, the frozen model (trained at cutoff $c$) is compared match-by-match against the retrained model (trained on all seasons up to $s-1$, i.e., the horizon-1 walk-forward model for season $s$). By construction, at horizon $h = 1$ ($c = s-1$), the frozen and retrained models are identical and the difference is identically zero:

| Model (`kernel`) | Horizon $h$ | Pairs | Matches | Frozen Mean RPS | Retrained Mean RPS (Same Matches) | Cost of Not Retraining (`Frozen minus Retrained`) | 95% Bootstrap CI | Interval Excludes Zero? |
|---|---|---|---|---|---|---|---|---|
| **Dixon-Coles (chosen: `exp_h1`)** | $h = 1$ | 5 | 1900 | 0.2000 | 0.2000 | `+0.00000` | `[+0.00000, +0.00000]` | Identically 0 (`h=1`) |
| **Dixon-Coles (chosen: `exp_h1`)** | $h = 2$ | 4 | 1520 | 0.2036 | 0.2007 | `+0.00288` | `[+0.00055, +0.00520]` | **Yes** |
| **Dixon-Coles (chosen: `exp_h1`)** | $h = 3$ | 3 | 1140 | 0.2027 | 0.2014 | `+0.00132` | `[-0.00208, +0.00495]` | No (Noise) |
| **Dixon-Coles (chosen: `exp_h1`)** | $h = 4$ | 2 | 760 | 0.1923 | 0.1942 | `-0.00190` | `[-0.00618, +0.00264]` | No (Noise) |
| **Dixon-Coles (chosen: `exp_h1`)** | $h = 5$ | 1 | 380 | 0.1957 | 0.1922 | `+0.00341` | `[-0.00222, +0.00900]` | No (Noise) |
| **Dixon-Coles (`full_uniform`)** | $h = 1$ | 5 | 1900 | 0.2042 | 0.2042 | `+0.00000` | `[+0.00000, +0.00000]` | Identically 0 (`h=1`) |
| **Dixon-Coles (`full_uniform`)** | $h = 2$ | 4 | 1520 | 0.2064 | 0.2047 | `+0.00171` | `[+0.00098, +0.00246]` | **Yes** |
| **Dixon-Coles (`full_uniform`)** | $h = 3$ | 3 | 1140 | 0.2075 | 0.2052 | `+0.00223` | `[+0.00098, +0.00349]` | **Yes** |
| **Dixon-Coles (`full_uniform`)** | $h = 4$ | 2 | 760 | 0.1959 | 0.1940 | `+0.00193` | `[+0.00041, +0.00347]` | **Yes** |
| **Dixon-Coles (`full_uniform`)** | $h = 5$ | 1 | 380 | 0.2030 | 0.1985 | `+0.00452` | `[+0.00205, +0.00697]` | **Yes** |
| **Elo + Ordered Logit (`none`, frozen)** | $h = 1$ | 5 | 1900 | 0.2020 | 0.2020 | `+0.00000` | `[+0.00000, +0.00000]` | Identically 0 (`h=1`) |
| **Elo + Ordered Logit (`none`, frozen)** | $h = 2$ | 4 | 1520 | 0.2031 | 0.2024 | `+0.00071` | `[-0.00171, +0.00310]` | No (Noise) |
| **Elo + Ordered Logit (`none`, frozen)** | $h = 3$ | 3 | 1140 | 0.2012 | 0.2028 | `-0.00160` | `[-0.00480, +0.00149]` | No (Noise) |
| **Elo + Ordered Logit (`none`, frozen)** | $h = 4$ | 2 | 760 | 0.1907 | 0.1944 | `-0.00365` | `[-0.00739, +0.00043]` | No (Noise) |
| **Elo + Ordered Logit (`none`, frozen)** | $h = 5$ | 1 | 380 | 0.1936 | 0.1934 | `+0.00025` | `[-0.00489, +0.00532]` | No (Noise) |
| **Logistic Regression (`full_uniform`)** | $h = 1$ | 5 | 1900 | 0.1986 | 0.1986 | `+0.00000` | `[+0.00000, +0.00000]` | Identically 0 (`h=1`) |
| **Logistic Regression (`full_uniform`)** | $h = 2$ | 4 | 1520 | 0.1988 | 0.1989 | `-0.00004` | `[-0.00032, +0.00025]` | No (Noise) |
| **Logistic Regression (`full_uniform`)** | $h = 3$ | 3 | 1140 | 0.1973 | 0.1974 | `-0.00013` | `[-0.00063, +0.00038]` | No (Noise) |
| **Logistic Regression (`full_uniform`)** | $h = 4$ | 2 | 760 | 0.1891 | 0.1894 | `-0.00033` | `[-0.00110, +0.00044]` | No (Noise) |
| **Logistic Regression (`full_uniform`)** | $h = 5$ | 1 | 380 | 0.1925 | 0.1918 | `+0.00069` | `[-0.00037, +0.00174]` | No (Noise) |
| **Random Forest (`full_uniform`)** | $h = 1$ | 5 | 1900 | 0.1989 | 0.1989 | `+0.00000` | `[+0.00000, +0.00000]` | Identically 0 (`h=1`) |
| **Random Forest (`full_uniform`)** | $h = 2$ | 4 | 1520 | 0.1991 | 0.1992 | `-0.00016` | `[-0.00065, +0.00040]` | No (Noise) |
| **Random Forest (`full_uniform`)** | $h = 3$ | 3 | 1140 | 0.1968 | 0.1972 | `-0.00039` | `[-0.00119, +0.00041]` | No (Noise) |
| **Random Forest (`full_uniform`)** | $h = 4$ | 2 | 760 | 0.1907 | 0.1906 | `+0.00009` | `[-0.00089, +0.00103]` | No (Noise) |
| **Random Forest (`full_uniform`)** | $h = 5$ | 1 | 380 | 0.1924 | 0.1916 | `+0.00084` | `[-0.00085, +0.00264]` | No (Noise) |
| **LightGBM (`full_uniform`)** | $h = 1$ | 5 | 1900 | 0.1995 | 0.1995 | `+0.00000` | `[+0.00000, +0.00000]` | Identically 0 (`h=1`) |
| **LightGBM (`full_uniform`)** | $h = 2$ | 4 | 1520 | 0.2000 | 0.2005 | `-0.00046` | `[-0.00176, +0.00082]` | No (Noise) |
| **LightGBM (`full_uniform`)** | $h = 3$ | 3 | 1140 | 0.1973 | 0.1987 | `-0.00134` | `[-0.00302, +0.00046]` | No (Noise) |
| **LightGBM (`full_uniform`)** | $h = 4$ | 2 | 760 | 0.1894 | 0.1920 | `-0.00258` | `[-0.00496, -0.00027]` | **Yes** |
| **LightGBM (`full_uniform`)** | $h = 5$ | 1 | 380 | 0.1924 | 0.1919 | `+0.00053` | `[-0.00163, +0.00282]` | No (Noise) |

### 4.1 Companion Elo Comparison: Frozen Elo minus In-Season-Updating Walk-Forward Elo (`dev_phase4a.parquet`)
*Note: In Table 4 above, Frozen Elo (no in-season updates) is compared against season-start retrained Frozen Elo (`EloModel(freeze_in_season=True)` retrained before each season $s$), which isolates pure multi-season staleness and equals zero at $h = 1$. For reference against the in-season-updating walk-forward Elo from `dev_phase4a.parquet` / `dev_phase5a.parquet` (which updates ratings after every matchday within season $s$), the total gap (multi-season staleness plus loss of within-season matchday updates) is:*

| Comparison | Horizon $h$ | Matches | Frozen Elo RPS | In-Season-Updating Walk-Forward Elo RPS | Total Difference (`Frozen minus In-Season Updating`) | 95% Bootstrap CI | Excludes Zero? |
|---|---|---|---|---|---|---|---|
| **Frozen Elo vs In-Season-Updating Elo** | $h = 1$ | 1900 | 0.2020 | 0.1980 | `+0.00401` | `[+0.00201, +0.00592]` | **Yes** |
| **Frozen Elo vs In-Season-Updating Elo** | $h = 2$ | 1520 | 0.2031 | 0.1985 | `+0.00460` | `[+0.00158, +0.00753]` | **Yes** |
| **Frozen Elo vs In-Season-Updating Elo** | $h = 3$ | 1140 | 0.2012 | 0.1971 | `+0.00412` | `[+0.00056, +0.00763]` | **Yes** |
| **Frozen Elo vs In-Season-Updating Elo** | $h = 4$ | 760 | 0.1907 | 0.1892 | `+0.00150` | `[-0.00249, +0.00558]` | No |
| **Frozen Elo vs In-Season-Updating Elo** | $h = 5$ | 380 | 0.1936 | 0.1909 | `+0.00272` | `[-0.00349, +0.00886]` | No |

---

## 5. Per-Season Table of Frozen Excess Over Bet365 Across Horizons
Each cell below reports **`Excess RPS = Frozen Model RPS minus Bet365 RPS`** (with `Frozen RPS` in parentheses) for target development season $s$ (columns) at horizon $h$ (rows, where cutoff season is $c = s - h$). Cells marked `—` correspond to cutoff seasons before `2012/13`, which are outside the Phase 5b cutoff grid:

### 5.1 Dixon-Coles (chosen: `exp_h1`)
| Horizon $h$ | `2013/14` (Bet365 `0.1918`) | `2014/15` (Bet365 `0.1969`) | `2015/16` (Bet365 `0.2098`) | `2016/17` (Bet365 `0.1810`) | `2017/18` (Bet365 `0.1862`) | Horizon Mean Excess |
|---|---|---|---|---|---|---|
| **$h = 1$** | `+0.0055` (`0.1973`, $c=$`2012/13`) | `+0.0017` (`0.1987`, $c=$`2013/14`) | `+0.0058` (`0.2157`, $c=$`2014/15`) | `+0.0152` (`0.1962`, $c=$`2015/16`) | `+0.0061` (`0.1922`, $c=$`2016/17`) | **`+0.0069`** |
| **$h = 2$** | — | `+0.0035` (`0.2005`, $c=$`2012/13`) | `+0.0112` (`0.2210`, $c=$`2013/14`) | `+0.0105` (`0.1915`, $c=$`2014/15`) | `+0.0151` (`0.2013`, $c=$`2015/16`) | **`+0.0101`** |
| **$h = 3$** | — | — | `+0.0105` (`0.2203`, $c=$`2012/13`) | `+0.0080` (`0.1889`, $c=$`2013/14`) | `+0.0126` (`0.1988`, $c=$`2014/15`) | **`+0.0104`** |
| **$h = 4$** | — | — | — | `+0.0072` (`0.1881`, $c=$`2012/13`) | `+0.0103` (`0.1965`, $c=$`2013/14`) | **`+0.0088`** |
| **$h = 5$** | — | — | — | — | `+0.0095` (`0.1957`, $c=$`2012/13`) | **`+0.0095`** |

### 5.2 Dixon-Coles (`full_uniform`)
| Horizon $h$ | `2013/14` (Bet365 `0.1918`) | `2014/15` (Bet365 `0.1969`) | `2015/16` (Bet365 `0.2098`) | `2016/17` (Bet365 `0.1810`) | `2017/18` (Bet365 `0.1862`) | Horizon Mean Excess |
|---|---|---|---|---|---|---|
| **$h = 1$** | `+0.0101` (`0.2019`, $c=$`2012/13`) | `+0.0062` (`0.2031`, $c=$`2013/14`) | `+0.0180` (`0.2278`, $c=$`2014/15`) | `+0.0085` (`0.1895`, $c=$`2015/16`) | `+0.0123` (`0.1985`, $c=$`2016/17`) | **`+0.0110`** |
| **$h = 2$** | — | `+0.0076` (`0.2046`, $c=$`2012/13`) | `+0.0202` (`0.2300`, $c=$`2013/14`) | `+0.0091` (`0.1901`, $c=$`2014/15`) | `+0.0149` (`0.2011`, $c=$`2015/16`) | **`+0.0130`** |
| **$h = 3$** | — | — | `+0.0214` (`0.2312`, $c=$`2012/13`) | `+0.0083` (`0.1892`, $c=$`2013/14`) | `+0.0158` (`0.2020`, $c=$`2014/15`) | **`+0.0152`** |
| **$h = 4$** | — | — | — | `+0.0086` (`0.1896`, $c=$`2012/13`) | `+0.0161` (`0.2023`, $c=$`2013/14`) | **`+0.0123`** |
| **$h = 5$** | — | — | — | — | `+0.0168` (`0.2030`, $c=$`2012/13`) | **`+0.0168`** |

### 5.3 Elo + Ordered Logit (`none`, frozen)
| Horizon $h$ | `2013/14` (Bet365 `0.1918`) | `2014/15` (Bet365 `0.1969`) | `2015/16` (Bet365 `0.2098`) | `2016/17` (Bet365 `0.1810`) | `2017/18` (Bet365 `0.1862`) | Horizon Mean Excess |
|---|---|---|---|---|---|---|
| **$h = 1$** | `+0.0087` (`0.2005`, $c=$`2012/13`) | `+0.0043` (`0.2012`, $c=$`2013/14`) | `+0.0098` (`0.2196`, $c=$`2014/15`) | `+0.0144` (`0.1954`, $c=$`2015/16`) | `+0.0072` (`0.1934`, $c=$`2016/17`) | **`+0.0089`** |
| **$h = 2$** | — | `+0.0062` (`0.2032`, $c=$`2012/13`) | `+0.0103` (`0.2201`, $c=$`2013/14`) | `+0.0060` (`0.1869`, $c=$`2014/15`) | `+0.0160` (`0.2022`, $c=$`2015/16`) | **`+0.0096`** |
| **$h = 3$** | — | — | `+0.0123` (`0.2222`, $c=$`2012/13`) | `+0.0037` (`0.1846`, $c=$`2013/14`) | `+0.0106` (`0.1968`, $c=$`2014/15`) | **`+0.0089`** |
| **$h = 4$** | — | — | — | `+0.0078` (`0.1887`, $c=$`2012/13`) | `+0.0066` (`0.1928`, $c=$`2013/14`) | **`+0.0072`** |
| **$h = 5$** | — | — | — | — | `+0.0074` (`0.1936`, $c=$`2012/13`) | **`+0.0074`** |

### 5.4 Logistic Regression (`full_uniform`)
| Horizon $h$ | `2013/14` (Bet365 `0.1918`) | `2014/15` (Bet365 `0.1969`) | `2015/16` (Bet365 `0.2098`) | `2016/17` (Bet365 `0.1810`) | `2017/18` (Bet365 `0.1862`) | Horizon Mean Excess |
|---|---|---|---|---|---|---|
| **$h = 1$** | `+0.0059` (`0.1978`, $c=$`2012/13`) | `+0.0064` (`0.2033`, $c=$`2013/14`) | `+0.0035` (`0.2133`, $c=$`2014/15`) | `+0.0061` (`0.1871`, $c=$`2015/16`) | `+0.0056` (`0.1918`, $c=$`2016/17`) | **`+0.0055`** |
| **$h = 2$** | — | `+0.0066` (`0.2035`, $c=$`2012/13`) | `+0.0043` (`0.2141`, $c=$`2013/14`) | `+0.0050` (`0.1859`, $c=$`2014/15`) | `+0.0056` (`0.1918`, $c=$`2015/16`) | **`+0.0054`** |
| **$h = 3$** | — | — | `+0.0044` (`0.2142`, $c=$`2012/13`) | `+0.0049` (`0.1858`, $c=$`2013/14`) | `+0.0055` (`0.1917`, $c=$`2014/15`) | **`+0.0049`** |
| **$h = 4$** | — | — | — | `+0.0051` (`0.1860`, $c=$`2012/13`) | `+0.0060` (`0.1922`, $c=$`2013/14`) | **`+0.0055`** |
| **$h = 5$** | — | — | — | — | `+0.0063` (`0.1925`, $c=$`2012/13`) | **`+0.0063`** |

### 5.5 Random Forest (`full_uniform`)
| Horizon $h$ | `2013/14` (Bet365 `0.1918`) | `2014/15` (Bet365 `0.1969`) | `2015/16` (Bet365 `0.2098`) | `2016/17` (Bet365 `0.1810`) | `2017/18` (Bet365 `0.1862`) | Horizon Mean Excess |
|---|---|---|---|---|---|---|
| **$h = 1$** | `+0.0056` (`0.1975`, $c=$`2012/13`) | `+0.0084` (`0.2053`, $c=$`2013/14`) | `+0.0007` (`0.2105`, $c=$`2014/15`) | `+0.0087` (`0.1896`, $c=$`2015/16`) | `+0.0054` (`0.1916`, $c=$`2016/17`) | **`+0.0057`** |
| **$h = 2$** | — | `+0.0086` (`0.2055`, $c=$`2012/13`) | `+0.0006` (`0.2104`, $c=$`2013/14`) | `+0.0076` (`0.1886`, $c=$`2014/15`) | `+0.0057` (`0.1919`, $c=$`2015/16`) | **`+0.0056`** |
| **$h = 3$** | — | — | `+0.0008` (`0.2106`, $c=$`2012/13`) | `+0.0073` (`0.1882`, $c=$`2013/14`) | `+0.0054` (`0.1916`, $c=$`2014/15`) | **`+0.0045`** |
| **$h = 4$** | — | — | — | `+0.0084` (`0.1894`, $c=$`2012/13`) | `+0.0058` (`0.1920`, $c=$`2013/14`) | **`+0.0071`** |
| **$h = 5$** | — | — | — | — | `+0.0062` (`0.1924`, $c=$`2012/13`) | **`+0.0062`** |

### 5.6 LightGBM (`full_uniform`)
| Horizon $h$ | `2013/14` (Bet365 `0.1918`) | `2014/15` (Bet365 `0.1969`) | `2015/16` (Bet365 `0.2098`) | `2016/17` (Bet365 `0.1810`) | `2017/18` (Bet365 `0.1862`) | Horizon Mean Excess |
|---|---|---|---|---|---|---|
| **$h = 1$** | `+0.0036` (`0.1954`, $c=$`2012/13`) | `+0.0090` (`0.2059`, $c=$`2013/14`) | `+0.0023` (`0.2121`, $c=$`2014/15`) | `+0.0111` (`0.1921`, $c=$`2015/16`) | `+0.0057` (`0.1919`, $c=$`2016/17`) | **`+0.0063`** |
| **$h = 2$** | — | `+0.0084` (`0.2053`, $c=$`2012/13`) | `+0.0042` (`0.2140`, $c=$`2013/14`) | `+0.0065` (`0.1874`, $c=$`2014/15`) | `+0.0072` (`0.1934`, $c=$`2015/16`) | **`+0.0066`** |
| **$h = 3$** | — | — | `+0.0047` (`0.2145`, $c=$`2012/13`) | `+0.0045` (`0.1854`, $c=$`2013/14`) | `+0.0059` (`0.1921`, $c=$`2014/15`) | **`+0.0050`** |
| **$h = 4$** | — | — | — | `+0.0056` (`0.1866`, $c=$`2012/13`) | `+0.0060` (`0.1922`, $c=$`2013/14`) | **`+0.0058`** |
| **$h = 5$** | — | — | — | — | `+0.0062` (`0.1924`, $c=$`2012/13`) | **`+0.0062`** |

---

## 6. Interval-Supported Findings, Noise vs Signal, & Sanity Bounds Check
1. **Static Team-Strength Models (`Dixon-Coles` and `Elo`) — Interval-Supported Decay vs Single-Season Noise:** For `Dixon-Coles (full_uniform)`, the cost of not retraining (`Frozen minus Retrained`) is positive with 95% bootstrap intervals strictly above zero across all four multi-season horizons $h \in \{2, 3, 4, 5\}$: $h=2$: `+0.00171` (`[+0.00098, +0.00246]`), $h=3$: `+0.00223` (`[+0.00098, +0.00349]`), $h=4$: `+0.00193` (`[+0.00041, +0.00347]`), and $h=5$: `+0.00452` (`[+0.00205, +0.00697]`). For `Dixon-Coles (exp_h1)`, the cost of not retraining is positive and its 95% interval excludes zero at $h=2$ (`+0.00288`, CI `[+0.00055, +0.00520]`), whereas at $h=3$ (`+0.00132`, CI `[-0.00208, +0.00495]`), $h=4$ (`-0.00190`, CI `[-0.00618, +0.00264]`), and $h=5$ (`+0.00341`, CI `[-0.00222, +0.00900]`) the 95% intervals include zero and those fluctuations are noise. Similarly, for `Elo (frozen)` compared against season-start retrained Frozen Elo, all four intervals at $h = 2..5$ include zero ($h=2$: `+0.00071` `[-0.00171, +0.00310]`, $h=3$: `-0.00160` `[-0.00480, +0.00149]`, $h=4$: `-0.00365` `[-0.00739, +0.00043]`, $h=5$: `+0.00025` `[-0.00489, +0.00532]`, noise), whereas compared against in-season-updating walk-forward Elo (`dev_phase4a.parquet`, Table 4.1) the 95% intervals exclude zero at $h=1$ (`+0.00401`, CI `[+0.00201, +0.00592]`), $h=2$ (`+0.00460`, CI `[+0.00158, +0.00753]`), and $h=3$ (`+0.00412`, CI `[+0.00056, +0.00763]`) and include zero at $h=4, 5$. **Hypothesis:** As seen in the per-season tables (Sections 5.1 and 5.3), retraining short-memory identity models (`Dixon-Coles exp_h1` and `Elo`) immediately after the `2015/16` outlier season (Leicester City's title and Chelsea's 10th-place finish) yielded elevated loss in `2016/17` when clubs reverted toward their pre-`2015/16` hierarchy, partially offsetting multi-season staleness in the small $h=3, 4$ subsets that include `2016/17`.
2. **Feature-Based ML Models (`Logistic Regression`, `Random Forest`, `LightGBM`) Show No Positive Parameter Decay Across $h = 2..5$ (Differences Are Noise):** Across horizons $h = 2..5$, the cost of not retraining for `logistic_regression` (max $|\Delta|$ across $h=2..5$ is `0.00069`, `0/4` intervals exclude zero), `random_forest` (max $|\Delta|$ across $h=2..5$ is `0.00084`, `0/4` intervals exclude zero), `lightgbm` (max $|\Delta|$ across $h=2..5$ is `0.00258`, `1/4` intervals exclude zero) remains near zero; every 95% confidence interval for `Logistic Regression` and `Random Forest` spans zero (noise), and for `LightGBM` horizons $h=2, 3, 5$ span zero (noise) while the 2-pair $h=4$ subset is slightly negative. **Hypothesis:** Because the ML models take club-agnostic rolling and exponentially weighted form differentials (computed freshly before each kickoff from `features.parquet`) rather than club-identity intercepts, the relationship between pre-match shot/points differentials and `[pH, pD, pA]` outcomes is largely stationary over 1–5 seasons once trained on 13+ seasons (`2000/01`–`2012/13`), whereas identity-based models (`Dixon-Coles` and `Elo`) depend on fixed club parameters when not given fresh match results.
3. **Sanity Bounds Check (`RPS < 0.190` at Horizon 1 or `RPS > 0.2296` Anywhere):**
   - **Horizon 1 Lower Bound (`>= 0.190`):** No model scored below `0.190` RPS at horizon 1 (minimum horizon-1 mean RPS is **`0.1986`**). No leakage investigation is triggered.
   - **Horizon Mean RPS Upper Bound (`<= 0.2296`):** No model scored above `0.2296` in any pooled horizon summary ($h = 1..5$; maximum horizon mean RPS is **`0.2075`**).
   - **Plain Report (Single-Season Cutoff-Target Pairs > 0.2296):** Within individual 380-match target seasons (specifically the `2015/16` Leicester City outlier season at multi-year horizons $h \ge 2$), the following 2 single-season cutoff-target cell(s) exceeded `0.2296`: `dixon_coles (full_uniform)` at cutoff `2012/13` -> target `2015/16` ($h = 3$, RPS **`0.2312`**); `dixon_coles (full_uniform)` at cutoff `2013/14` -> target `2015/16` ($h = 2$, RPS **`0.2300`**).

- **Figures Skipped:** `matplotlib` could not be imported in this environment (`ModuleNotFoundError: No module named 'matplotlib'`), so `reports/figures/decay_excess.png` and `reports/figures/decay_cost_of_not_retraining.png` were skipped.