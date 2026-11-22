# Phase 7a Final-Test Protocol Dry-Run Report (Development Seasons)

## Provenance & Protocol Freeze Metadata
- **Execution Mode:** `DRY RUN (Development Split Verification)`
- **Evaluated Seasons:** `2013/14` to `2017/18` (**5 seasons, 1,900 matches**; decay cutoff season `2012/13`, horizons $h = 1..5$).
- **Git Commit Hash (`HEAD`):** `4022d46a56585ebcd101ef85a3d16d67c315f2c2`
- **Locked Manifest SHA-256 (`configs/final_test_manifest.yaml`):** `492fcf319a3db3cabfcad4d22376d4af86561c3c7a0eedabd169965eec3b12a7`
- **Pre-Registered Protocol:** `configs/final_test_protocol.yaml`
- **Headline Method (`ensemble / simple_average`, uncalibrated):** Pooled RPS = **`0.1970`** (`0.196983`), Log Loss = **`0.9704`**, Brier = **`0.5753`**, Accuracy = **`54.42%`**, Macro-F1 = **`0.3956`** (vs Best Single Learner `elo` RPS **`0.1980`** and Primary Benchmark `Bet365` RPS **`0.1931`**).
- **Confirmatory Hypotheses Summary (13 tested items across H1–H7):** **`12` supported**, **`1` inconclusive**, **`0` contradicted**.

---

## 1. Pooled Performance Table (2013/14–2017/18, 1,900 Matches)

| Method | Model Key | Kernel | Matches | Log Loss | Brier Score | RPS (Primary) | Accuracy | Macro-F1 |
|---|---|---|---|---|---|---|---|---|
| Base Learner 1: Dixon-Coles (chosen `exp_h1`) | `dixon_coles` | `exp_h1` | 1900 | 0.9797 | 0.5824 | **0.2000** (`0.200005`) | 53.16% | 0.3893 |
| Base Learner 2: Elo + Ordered Logit (`none`) | `elo` | `none` | 1900 | 0.9734 | 0.5771 | **0.1980** (`0.197999`) | 54.58% | 0.3991 |
| Base Learner 3: Logistic Regression (chosen `full_uniform`) | `logistic_regression` | `full_uniform` | 1900 | 0.9767 | 0.5791 | **0.1986** (`0.198642`) | 54.11% | 0.3935 |
| Base Learner 4: Random Forest (chosen `full_uniform`) | `random_forest` | `full_uniform` | 1900 | 0.9764 | 0.5793 | **0.1989** (`0.198888`) | 54.16% | 0.3929 |
| Base Learner 5: LightGBM (chosen `full_uniform`) | `lightgbm` | `full_uniform` | 1900 | 0.9798 | 0.5812 | **0.1995** (`0.199474`) | 54.47% | 0.3970 |
| Kernel Comparison (H3/H5a): Dixon-Coles (`full_uniform`) | `dixon_coles` | `full_uniform` | 1900 | 0.9924 | 0.5909 | **0.2042** (`0.204151`) | 52.42% | 0.3789 |
| Kernel Comparison (H4a): Logistic Regression (`exp_h1`) | `logistic_regression` | `exp_h1` | 1900 | 0.9826 | 0.5840 | **0.2005** (`0.200520`) | 53.95% | 0.3960 |
| Kernel Comparison (H4b): Random Forest (`exp_h1`) | `random_forest` | `exp_h1` | 1900 | 0.9852 | 0.5853 | **0.2012** (`0.201160`) | 54.47% | 0.4017 |
| Kernel Comparison (H4c): LightGBM (`exp_h1`) | `lightgbm` | `exp_h1` | 1900 | 0.9895 | 0.5884 | **0.2018** (`0.201791`) | 53.37% | 0.4133 |
| **Headline Combiner: Simple Average (`simple_average`, Uncalibrated)** | `ensemble` | `simple_average` | 1900 | 0.9704 | 0.5753 | **0.1970** (`0.196983`) | 54.42% | 0.3956 |
| Ladder Combiner 2: Regularised Weighted Vote (`weighted_vote`) | `ensemble` | `weighted_vote` | 1900 | 0.9700 | 0.5752 | **0.1969** (`0.196898`) | 54.68% | 0.3982 |
| Ladder Combiner 3: Log-Odds Stacking (`stack`) | `ensemble` | `stack` | 1900 | 0.9716 | 0.5759 | **0.1971** (`0.197131`) | 54.84% | 0.4017 |
| Calibration Comparison (H6): Temp-Scaled Headline (`simple_average_temp`) | `ensemble` | `simple_average_temp` | 1900 | 0.9710 | 0.5757 | **0.1971** (`0.197136`) | 54.42% | 0.3956 |
| Baseline: Expanding Class Frequency (`expanding`) | `expanding_class_frequency` | `expanding` | 1900 | 1.0647 | 0.6432 | **0.2296** (`0.229568`) | 45.68% | 0.2091 |
| **Primary Benchmark: Bet365 Implied (`market`)** | `bet365` | `market` | 1900 | 0.9578 | 0.5664 | **0.1931** (`0.193141`) | 55.47% | 0.4081 |

---

## 2. Pre-Registered Confirmatory Hypotheses (H1–H7) & Season-Level Sign Consistency
Each hypothesis below is evaluated programmatically by `evaluate_hypothesis_status` in `src/experiments/report_final.py` using 2,000-resample match-level paired bootstrap 95% confidence intervals (`seed = 42`). Note that match-level intervals treat individual fixtures as independent and therefore **understate uncertainty** due to within-season team correlation; the rightmost column reports the number of individual seasons matching the predicted direction:

| ID | Hypothesis & Comparison | Metric | Predicted Direction | Pooled Estimate | 95% Bootstrap CI | Programmatic Status | Seasons Matching Predicted Sign |
|---|---|---|---|---|---|---|---|
| **H1** | Headline simple_average ensemble outperforms best single base learner (Elo) on RPS (`ensemble(simple_average) minus elo(none)`) | `rps` | `negative` | `-0.00102` | `[-0.00248, +0.00050]` | **`inconclusive`** | **`4 / 5`** |
| **H2** | Bookmaker benchmark (Bet365) outperforms headline simple_average ensemble on RPS (`ensemble(simple_average) minus bet365(market)`) | `rps` | `positive` | `+0.00384` | `[+0.00162, +0.00600]` | **`supported`** | **`5 / 5`** |
| **H3** | Exponential recency weighting (exp_h1) improves Dixon-Coles over full_uniform on RPS (`dixon_coles(exp_h1) minus dixon_coles(full_uniform)`) | `rps` | `negative` | `-0.00415` | `[-0.00684, -0.00140]` | **`supported`** | **`4 / 5`** |
| **H4a** | Exponential recency weighting (exp_h1) degrades Logistic Regression vs full_uniform on RPS (`logistic_regression(exp_h1) minus logistic_regression(full_uniform)`) | `rps` | `positive` | `+0.00188` | `[+0.00074, +0.00295]` | **`supported`** | **`3 / 5`** |
| **H4b** | Exponential recency weighting (exp_h1) degrades Random Forest vs full_uniform on RPS (`random_forest(exp_h1) minus random_forest(full_uniform)`) | `rps` | `positive` | `+0.00227` | `[+0.00096, +0.00354]` | **`supported`** | **`4 / 5`** |
| **H4c** | Exponential recency weighting (exp_h1) degrades LightGBM vs full_uniform on RPS (`lightgbm(exp_h1) minus lightgbm(full_uniform)`) | `rps` | `positive` | `+0.00232` | `[+0.00039, +0.00419]` | **`supported`** | **`4 / 5`** |
| **H5a** | Frozen Dixon-Coles (full_uniform) decays over multi-season horizons h >= 2 vs retrained walk-forward (`mean over horizons h >= 2 of (frozen dixon_coles(full_uniform) RPS minus retrained walk-forward dixon_coles(full_uniform) RPS)`) | `rps` | `positive` | `+0.00239` | `[+0.00145, +0.00339]` | **`supported`** | **`4 / 4`** |
| **H5b_lr** | Frozen Logistic Regression (full_uniform) shows no multi-season parameter decay over horizons h >= 2 (`mean over horizons h >= 2 of (frozen logistic_regression(full_uniform) RPS minus retrained walk-forward logistic_regression(full_uniform) RPS)`) | `rps` | `contains_zero` | `+0.00019` | `[-0.00024, +0.00061]` | **`supported`** | **`4 / 4`** |
| **H5b_rf** | Frozen Random Forest (full_uniform) shows no multi-season parameter decay over horizons h >= 2 (`mean over horizons h >= 2 of (frozen random_forest(full_uniform) RPS minus retrained walk-forward random_forest(full_uniform) RPS)`) | `rps` | `contains_zero` | `+0.00024` | `[-0.00053, +0.00103]` | **`supported`** | **`4 / 4`** |
| **H5b_lgbm** | Frozen LightGBM (full_uniform) shows no multi-season parameter decay over horizons h >= 2 (`mean over horizons h >= 2 of (frozen lightgbm(full_uniform) RPS minus retrained walk-forward lightgbm(full_uniform) RPS)`) | `rps` | `contains_zero` | `-0.00078` | `[-0.00218, +0.00062]` | **`supported`** | **`2 / 4`** |
| **H6** | Post-hoc temperature scaling does not improve headline ensemble log loss (`ensemble(simple_average_temp) minus ensemble(simple_average)`) | `log_loss` | `not_negative` | `+0.00060` | `[-0.00001, +0.00118]` | **`supported`** | **`4 / 5`** |
| **H7a** | Headline max_prob correlates negatively with per-match RPS (`Spearman(max_prob, per_match_rps) for ensemble(simple_average)`) | `spearman_rho` | `negative` | `-0.43578` | `[-0.48165, -0.38574]` | **`supported`** | **`5 / 5`** |
| **H7b** | Base-learner disagreement adds no linear information beyond max_prob in OLS for per-match RPS (`OLS slope on standardised disagreement controlling for standardised max_prob`) | `ols_beta_disagreement` | `contains_zero` | `-0.00015` | `[-0.00538, +0.00521]` | **`supported`** | **`5 / 5`** |

### 2.1 Per-Season Breakdown of Confirmatory Hypothesis Comparisons
| ID | Comparison | `2013/14` | `2014/15` | `2015/16` | `2016/17` | `2017/18` | Season Sign Count |
|---|---|---|---|---|---|---|---|
| **H1** | `ensemble(simple_average) minus elo(none)` | `-0.00132` | `-0.00132` | `-0.00247` | `+0.00094` | `-0.00091` | **`4 / 5`** |
| **H2** | `ensemble(simple_average) minus bet365(market)` | `+0.00287` | `+0.00455` | `+0.00044` | `+0.00755` | `+0.00380` | **`5 / 5`** |
| **H3** | `dixon_coles(exp_h1) minus dixon_coles(full_uniform)` | `-0.00462` | `-0.00445` | `-0.01213` | `+0.00674` | `-0.00627` | **`4 / 5`** |
| **H4a** | `logistic_regression(exp_h1) minus logistic_regression(full_uniform)` | `+0.00242` | `-0.00003` | `-0.00034` | `+0.00596` | `+0.00137` | **`3 / 5`** |
| **H4b** | `random_forest(exp_h1) minus random_forest(full_uniform)` | `+0.00421` | `-0.00081` | `+0.00206` | `+0.00444` | `+0.00147` | **`4 / 5`** |
| **H4c** | `lightgbm(exp_h1) minus lightgbm(full_uniform)` | `+0.00616` | `-0.00056` | `+0.00125` | `+0.00317` | `+0.00157` | **`4 / 5`** |
| **H5a** | `mean over horizons h >= 2 of (frozen dixon_coles(full_uniform) RPS minus retrained walk-forward dixon_coles(full_uniform) RPS)` | — ($h=1$) | `+0.00146` | `+0.00347` | `+0.00011` | `+0.00452` | **`4 / 4`** |
| **H5b_lr** | `mean over horizons h >= 2 of (frozen logistic_regression(full_uniform) RPS minus retrained walk-forward logistic_regression(full_uniform) RPS)` | — ($h=1$) | `+0.00019` | `+0.00091` | `-0.00105` | `+0.00069` | **`4 / 4`** |
| **H5b_rf** | `mean over horizons h >= 2 of (frozen random_forest(full_uniform) RPS minus retrained walk-forward random_forest(full_uniform) RPS)` | — ($h=1$) | `+0.00020` | `+0.00015` | `-0.00022` | `+0.00084` | **`4 / 4`** |
| **H5b_lgbm** | `mean over horizons h >= 2 of (frozen lightgbm(full_uniform) RPS minus retrained walk-forward lightgbm(full_uniform) RPS)` | — ($h=1$) | `-0.00056` | `+0.00238` | `-0.00549` | `+0.00053` | **`2 / 4`** |
| **H6** | `ensemble(simple_average_temp) minus ensemble(simple_average)` | `+0.00095` | `+0.00050` | `+0.00075` | `+0.00089` | `-0.00011` | **`4 / 5`** |
| **H7a** | `Spearman(max_prob, per_match_rps) for ensemble(simple_average)` | `-0.49319` | `-0.40132` | `-0.32700` | `-0.51332` | `-0.44148` | **`5 / 5`** |
| **H7b** | `OLS slope on standardised disagreement controlling for standardised max_prob` | `+0.00692` | `+0.00145` | `-0.00517` | `+0.00144` | `-0.00392` | **`5 / 5`** |

---

## 3. Per-Season RPS Breakdown Across All Evaluated Methods

| Method | Kernel | `2013/14` | `2014/15` | `2015/16` | `2016/17` | `2017/18` | Pooled RPS |
|---|---|---|---|---|---|---|---|
| Base Learner 1: Dixon-Coles (chosen `exp_h1`) | `exp_h1` | 0.1973 | 0.1987 | 0.2157 | 0.1962 | 0.1922 | **0.2000** |
| Base Learner 2: Elo + Ordered Logit (`none`) | `none` | 0.1960 | 0.2028 | 0.2127 | 0.1876 | 0.1909 | **0.1980** |
| Base Learner 3: Logistic Regression (chosen `full_uniform`) | `full_uniform` | 0.1978 | 0.2033 | 0.2133 | 0.1871 | 0.1918 | **0.1986** |
| Base Learner 4: Random Forest (chosen `full_uniform`) | `full_uniform` | 0.1975 | 0.2053 | 0.2105 | 0.1896 | 0.1916 | **0.1989** |
| Base Learner 5: LightGBM (chosen `full_uniform`) | `full_uniform` | 0.1954 | 0.2059 | 0.2121 | 0.1921 | 0.1919 | **0.1995** |
| Kernel Comparison (H3/H5a): Dixon-Coles (`full_uniform`) | `full_uniform` | 0.2019 | 0.2031 | 0.2278 | 0.1895 | 0.1985 | **0.2042** |
| Kernel Comparison (H4a): Logistic Regression (`exp_h1`) | `exp_h1` | 0.2002 | 0.2033 | 0.2130 | 0.1930 | 0.1932 | **0.2005** |
| Kernel Comparison (H4b): Random Forest (`exp_h1`) | `exp_h1` | 0.2017 | 0.2045 | 0.2126 | 0.1940 | 0.1930 | **0.2012** |
| Kernel Comparison (H4c): LightGBM (`exp_h1`) | `exp_h1` | 0.2016 | 0.2053 | 0.2134 | 0.1952 | 0.1935 | **0.2018** |
| **Headline Combiner: Simple Average (`simple_average`, Uncalibrated)** | `simple_average` | 0.1947 | 0.2015 | 0.2103 | 0.1885 | 0.1900 | **0.1970** |
| Ladder Combiner 2: Regularised Weighted Vote (`weighted_vote`) | `weighted_vote` | 0.1946 | 0.2010 | 0.2104 | 0.1886 | 0.1899 | **0.1969** |
| Ladder Combiner 3: Log-Odds Stacking (`stack`) | `stack` | 0.1945 | 0.2011 | 0.2110 | 0.1891 | 0.1899 | **0.1971** |
| Calibration Comparison (H6): Temp-Scaled Headline (`simple_average_temp`) | `simple_average_temp` | 0.1950 | 0.2016 | 0.2105 | 0.1888 | 0.1899 | **0.1971** |
| Baseline: Expanding Class Frequency (`expanding`) | `expanding` | 0.2354 | 0.2299 | 0.2291 | 0.2277 | 0.2258 | **0.2296** |
| **Primary Benchmark: Bet365 Implied (`market`)** | `market` | 0.1918 | 0.1969 | 0.2098 | 0.1810 | 0.1862 | **0.1931** |

---

## 4. Multi-Horizon Frozen-Cutoff Decay Analysis (Cutoff Season `2012/13`, Horizons $h = 1..5$)
Models trained once on all seasons up to and including `2012/13` and evaluated across `2013/14` ($h=1$) through `2017/18` ($h=5$) without retraining:

| Model (`kernel`) | Horizon $h$ | Target Season | Frozen RPS | Retrained Walk-Forward RPS | Bet365 RPS | Excess Over Bet365 (`Frozen - Bet365`) [95% CI] | Cost of Not Retraining (`Frozen - Retrained`) [95% CI] |
|---|---|---|---|---|---|---|---|
| **`dixon_coles` (`exp_h1`)** | $h = 1$ | `2013/14` | `0.1973` | `0.1973` | `0.1918` | `+0.00547` (`[-0.00097, +0.01199]`) | `+0.00000` (`[+0.00000, +0.00000]`) |
| **`dixon_coles` (`exp_h1`)** | $h = 2$ | `2014/15` | `0.2005` | `0.1987` | `0.1969` | `+0.00353` (`[-0.00220, +0.00928]`) | `+0.00180` (`[-0.00206, +0.00584]`) |
| **`dixon_coles` (`exp_h1`)** | $h = 3$ | `2015/16` | `0.2203` | `0.2157` | `0.2098` | `+0.01051` (`[+0.00303, +0.01808]`) | `+0.00468` (`[-0.00097, +0.01018]`) |
| **`dixon_coles` (`exp_h1`)** | $h = 4$ | `2016/17` | `0.1881` | `0.1962` | `0.1810` | `+0.00717` (`[-0.00033, +0.01404]`) | `-0.00808` (`[-0.01476, -0.00135]`) |
| **`dixon_coles` (`exp_h1`)** | $h = 5$ | `2017/18` | `0.1957` | `0.1922` | `0.1862` | `+0.00947` (`[+0.00154, +0.01716]`) | `+0.00341` (`[-0.00222, +0.00900]`) |
| **`dixon_coles` (`full_uniform`)** | $h = 1$ | `2013/14` | `0.2019` | `0.2019` | `0.1918` | `+0.01009` (`[+0.00177, +0.01814]`) | `+0.00000` (`[+0.00000, +0.00000]`) |
| **`dixon_coles` (`full_uniform`)** | $h = 2$ | `2014/15` | `0.2046` | `0.2031` | `0.1969` | `+0.00764` (`[+0.00054, +0.01465]`) | `+0.00146` (`[+0.00053, +0.00245]`) |
| **`dixon_coles` (`full_uniform`)** | $h = 3$ | `2015/16` | `0.2312` | `0.2278` | `0.2098` | `+0.02142` (`[+0.01194, +0.03121]`) | `+0.00347` (`[+0.00153, +0.00536]`) |
| **`dixon_coles` (`full_uniform`)** | $h = 4$ | `2016/17` | `0.1896` | `0.1895` | `0.1810` | `+0.00862` (`[+0.00084, +0.01660]`) | `+0.00011` (`[-0.00205, +0.00234]`) |
| **`dixon_coles` (`full_uniform`)** | $h = 5$ | `2017/18` | `0.2030` | `0.1985` | `0.1862` | `+0.01685` (`[+0.00721, +0.02642]`) | `+0.00452` (`[+0.00205, +0.00697]`) |
| **`elo` (`none`)** | $h = 1$ | `2013/14` | `0.2005` | `0.1960` | `0.1918` | `+0.00865` (`[+0.00103, +0.01641]`) | `+0.00447` (`[+0.00011, +0.00870]`) |
| **`elo` (`none`)** | $h = 2$ | `2014/15` | `0.2032` | `0.2028` | `0.1969` | `+0.00624` (`[-0.00043, +0.01306]`) | `+0.00038` (`[-0.00510, +0.00655]`) |
| **`elo` (`none`)** | $h = 3$ | `2015/16` | `0.2222` | `0.2127` | `0.2098` | `+0.01233` (`[+0.00396, +0.02041]`) | `+0.00943` (`[+0.00265, +0.01602]`) |
| **`elo` (`none`)** | $h = 4$ | `2016/17` | `0.1887` | `0.1876` | `0.1810` | `+0.00775` (`[-0.00034, +0.01550]`) | `+0.00115` (`[-0.00557, +0.00713]`) |
| **`elo` (`none`)** | $h = 5$ | `2017/18` | `0.1936` | `0.1909` | `0.1862` | `+0.00744` (`[-0.00034, +0.01531]`) | `+0.00272` (`[-0.00349, +0.00886]`) |
| **`lightgbm` (`full_uniform`)** | $h = 1$ | `2013/14` | `0.1954` | `0.1954` | `0.1918` | `+0.00360` (`[-0.00213, +0.00985]`) | `+0.00000` (`[+0.00000, +0.00000]`) |
| **`lightgbm` (`full_uniform`)** | $h = 2$ | `2014/15` | `0.2053` | `0.2059` | `0.1969` | `+0.00839` (`[+0.00338, +0.01346]`) | `-0.00056` (`[-0.00231, +0.00118]`) |
| **`lightgbm` (`full_uniform`)** | $h = 3$ | `2015/16` | `0.2145` | `0.2121` | `0.2098` | `+0.00469` (`[-0.00145, +0.01075]`) | `+0.00238` (`[+0.00021, +0.00457]`) |
| **`lightgbm` (`full_uniform`)** | $h = 4$ | `2016/17` | `0.1866` | `0.1921` | `0.1810` | `+0.00562` (`[-0.00113, +0.01186]`) | `-0.00549` (`[-0.00964, -0.00131]`) |
| **`lightgbm` (`full_uniform`)** | $h = 5$ | `2017/18` | `0.1924` | `0.1919` | `0.1862` | `+0.00623` (`[+0.00117, +0.01150]`) | `+0.00053` (`[-0.00163, +0.00282]`) |
| **`logistic_regression` (`full_uniform`)** | $h = 1$ | `2013/14` | `0.1978` | `0.1978` | `0.1918` | `+0.00595` (`[-0.00013, +0.01229]`) | `+0.00000` (`[+0.00000, +0.00000]`) |
| **`logistic_regression` (`full_uniform`)** | $h = 2$ | `2014/15` | `0.2035` | `0.2033` | `0.1969` | `+0.00657` (`[+0.00112, +0.01197]`) | `+0.00019` (`[-0.00012, +0.00049]`) |
| **`logistic_regression` (`full_uniform`)** | $h = 3$ | `2015/16` | `0.2142` | `0.2133` | `0.2098` | `+0.00439` (`[-0.00212, +0.01037]`) | `+0.00091` (`[+0.00034, +0.00148]`) |
| **`logistic_regression` (`full_uniform`)** | $h = 4$ | `2016/17` | `0.1860` | `0.1871` | `0.1810` | `+0.00505` (`[-0.00163, +0.01113]`) | `-0.00105` (`[-0.00226, +0.00020]`) |
| **`logistic_regression` (`full_uniform`)** | $h = 5$ | `2017/18` | `0.1925` | `0.1918` | `0.1862` | `+0.00629` (`[+0.00099, +0.01190]`) | `+0.00069` (`[-0.00037, +0.00174]`) |
| **`random_forest` (`full_uniform`)** | $h = 1$ | `2013/14` | `0.1975` | `0.1975` | `0.1918` | `+0.00565` (`[+0.00009, +0.01132]`) | `+0.00000` (`[+0.00000, +0.00000]`) |
| **`random_forest` (`full_uniform`)** | $h = 2$ | `2014/15` | `0.2055` | `0.2053` | `0.1969` | `+0.00858` (`[+0.00333, +0.01381]`) | `+0.00020` (`[-0.00101, +0.00141]`) |
| **`random_forest` (`full_uniform`)** | $h = 3$ | `2015/16` | `0.2106` | `0.2105` | `0.2098` | `+0.00082` (`[-0.00541, +0.00707]`) | `+0.00015` (`[-0.00147, +0.00165]`) |
| **`random_forest` (`full_uniform`)** | $h = 4$ | `2016/17` | `0.1894` | `0.1896` | `0.1810` | `+0.00843` (`[+0.00118, +0.01480]`) | `-0.00022` (`[-0.00188, +0.00138]`) |
| **`random_forest` (`full_uniform`)** | $h = 5$ | `2017/18` | `0.1924` | `0.1916` | `0.1862` | `+0.00621` (`[+0.00085, +0.01146]`) | `+0.00084` (`[-0.00085, +0.00264]`) |

---

## 5. Calibration Reliability & Confidence Analysis

### 5.1 Expected Calibration Error (ECE) & Perfect-Calibration Simulated Noise Floor
| Method | Class / Metric | Observed ECE | Perfect-Calibration Sim Mean ECE | Perfect-Calibration 95% Range | Observed Inside 95% Range? | Brier REL Component |
|---|---|---|---|---|---|---|
| **Headline Ensemble (`simple_average`, Uncalibrated)** | Home Win ($H$) | **`0.0282`** | `0.0270` | `[0.0154, 0.0401]` | **Yes** | `0.00096` |
| **Headline Ensemble (`simple_average`, Uncalibrated)** | Draw ($D$) | **`0.0112`** | `0.0248` | `[0.0142, 0.0369]` | No | `0.00019` |
| **Headline Ensemble (`simple_average`, Uncalibrated)** | Away Win ($A$) | **`0.0345`** | `0.0244` | `[0.0139, 0.0373]` | **Yes** | `0.00219` |
| **Headline Ensemble (`simple_average`, Uncalibrated)** | **Mean 3-Class** | **`0.0247`** | `0.0254` | `[0.0184, 0.0335]` | **Yes** | `0.00334` |
| **Headline Ensemble (`simple_average_temp`, Temp-Scaled)** | Home Win ($H$) | **`0.0235`** | `0.0267` | `[0.0151, 0.0397]` | **Yes** | `0.00074` |
| **Headline Ensemble (`simple_average_temp`, Temp-Scaled)** | Draw ($D$) | **`0.0226`** | `0.0248` | `[0.0142, 0.0372]` | **Yes** | `0.00069` |
| **Headline Ensemble (`simple_average_temp`, Temp-Scaled)** | Away Win ($A$) | **`0.0343`** | `0.0242` | `[0.0139, 0.0365]` | **Yes** | `0.00228` |
| **Headline Ensemble (`simple_average_temp`, Temp-Scaled)** | **Mean 3-Class** | **`0.0268`** | `0.0253` | `[0.0179, 0.0332]` | **Yes** | `0.00371` |
| **Bet365 Benchmark (`market`)** | Home Win ($H$) | **`0.0190`** | `0.0263` | `[0.0149, 0.0393]` | **Yes** | `0.00055` |
| **Bet365 Benchmark (`market`)** | Draw ($D$) | **`0.0292`** | `0.0248` | `[0.0139, 0.0377]` | **Yes** | `0.00114` |
| **Bet365 Benchmark (`market`)** | Away Win ($A$) | **`0.0266`** | `0.0243` | `[0.0138, 0.0367]` | **Yes** | `0.00100` |
| **Bet365 Benchmark (`market`)** | **Mean 3-Class** | **`0.0249`** | `0.0251` | `[0.0179, 0.0331]` | **Yes** | `0.00269` |

### 5.2 Confidence Spearman Correlations, Accuracy–Coverage Curve, & OLS Disagreement Regression
| Method | Confidence Measure | Target Outcome | Pooled Spearman $\rho$ | 95% Bootstrap CI |
|---|---|---|---|---|
| **Ensemble** | `max_prob` | Per-Match RPS | **`-0.4358`** | `[-0.4817, -0.3857]` |
| **Ensemble** | `entropy` | Per-Match RPS | **`+0.4361`** | `[+0.3883, +0.4844]` |
| **Ensemble** | `disagreement` | Per-Match RPS | **`+0.0516`** | `[+0.0069, +0.0968]` |
| **Ensemble** | `max_prob` | Correct Prediction (Accuracy) | **`+0.2582`** | `[+0.2176, +0.3002]` |
| **Bet365** | `max_prob` | Per-Match RPS | **`-0.4560`** | `[-0.5014, -0.4077]` |
| **Bet365** | `entropy` | Per-Match RPS | **`+0.4562`** | `[+0.4087, +0.5034]` |
| **Bet365** | `max_prob` | Correct Prediction (Accuracy) | **`+0.2756`** | `[+0.2330, +0.3185]` |

#### Accuracy–Coverage Curve by `max_prob`
| Coverage Subset | Matches ($N$) | Ensemble Min `max_prob` | Ensemble Accuracy [95% CI] | Ensemble Mean RPS | Bet365 Accuracy [95% CI] | Bet365 Mean RPS |
|---|---|---|---|---|---|---|
| **Top 100%** | 1900 | `0.3494` | **54.42%** (`[52.26%, 56.68%]`) | `0.1970` | **55.47%** (`[53.16%, 57.69%]`) | `0.1931` |
| **Top 80%** | 1520 | `0.4176` | **58.88%** (`[56.32%, 61.45%]`) | `0.1896` | **60.00%** (`[57.57%, 62.43%]`) | `0.1864` |
| **Top 60%** | 1140 | `0.4776` | **62.63%** (`[59.82%, 65.35%]`) | `0.1817` | **64.39%** (`[61.49%, 67.19%]`) | `0.1769` |
| **Top 40%** | 760 | `0.5363` | **67.11%** (`[63.68%, 70.39%]`) | `0.1690` | **70.53%** (`[67.37%, 73.68%]`) | `0.1575` |
| **Top 20%** | 380 | `0.6443` | **75.26%** (`[71.05%, 79.47%]`) | `0.1388` | **75.26%** (`[71.05%, 79.74%]`) | `0.1354` |

- **OLS Regression (`per_match_rps ~ z(max_prob) + z(disagreement)`):** Intercept $\hat{\beta}_0 = 0.19698$, $\hat{\beta}_{\text{max\_prob}} = -0.03033$ (95% CI `[-0.03676, -0.02321]`), $\hat{\beta}_{\text{disagreement}} = -0.00015$ (95% CI `[-0.00538, +0.00521]`, $\Delta R^2 = +0.000001$).

---

## 6. Exploratory Analyses (Clearly Labelled as Exploratory, Not Confirmatory)
*Exploratory Notice: The subsections below are pre-planned exploratory diagnostics from `configs/final_test_protocol.yaml` and are not confirmatory hypothesis tests.*

### 6.1 Exploratory Check: Are Away-Win Probabilities for Strong Away Favourites Under-Predicted?
Decile reliability table for Away Win (`A`), inspecting whether top deciles (Bins 9 and 10, representing strong away favourites) have observed away-win frequencies higher than their mean predicted probability:

| Decile Bin | Count | Headline Uncal Mean Pred $P(A)$ | Headline Uncal Obs Freq | Headline Signed Gap (`Pred - Obs`) | Bet365 Mean Pred $P(A)$ | Bet365 Obs Freq | Bet365 Signed Gap (`Pred - Obs`) |
|---|---|---|---|---|---|---|---|
| Bin 1 | 190 | `0.0832` | `0.0947` | `-0.0116` | `0.0661` | `0.0579` | `+0.0082` |
| Bin 2 | 190 | `0.1226` | `0.1000` | `+0.0226` | `0.1127` | `0.1368` | `-0.0242` |
| Bin 3 | 190 | `0.1768` | `0.2158` | `-0.0390` | `0.1725` | `0.1684` | `+0.0040` |
| Bin 4 | 190 | `0.2164` | `0.2211` | `-0.0047` | `0.2186` | `0.2316` | `-0.0130` |
| Bin 5 | 190 | `0.2471` | `0.2263` | `+0.0208` | `0.2580` | `0.2316` | `+0.0264` |
| Bin 6 | 190 | `0.2807` | `0.2316` | `+0.0491` | `0.2942` | `0.2632` | `+0.0310` |
| Bin 7 | 190 | `0.3185` | `0.3263` | `-0.0078` | `0.3349` | `0.2842` | `+0.0507` |
| Bin 8 | 190 | `0.3807` | `0.3632` | `+0.0176` | `0.4062` | `0.3789` | `+0.0272` |
| Bin 9 | 190 | `0.4741` | `0.5895` | `-0.1154` | `0.5222` | `0.5842` | `-0.0620` |
| Bin 10 | 190 | `0.5803` | `0.6368` | `-0.0565` | `0.6495` | `0.6684` | `-0.0189` |

- **Exploratory Away-Favourite Observation:** In Bin 9 ($n=190$), the headline ensemble predicts mean $P(A) = 0.4741$ vs observed away-win frequency `0.5895` (signed gap `Pred - Obs` = `-0.1154`); in Bin 10 ($n=190$), it predicts `0.5803` vs observed `0.6368` (signed gap `-0.0565`). **Hypothesis:** Because equal-weight averaging combines shrinkage-heavy statistical ratings (`Dixon-Coles`, `Elo`) and regularised tree/linear models, extreme away-favourite probabilities are moderately compressed toward the prior mean.

### 6.2 Exploratory Benchmark Comparison: Pinnacle vs Bet365 & Closing/Market-Average Odds
- **Pinnacle vs Bet365 (Intersection of `1,900` Covered Matches):** Pinnacle mean RPS = **`0.1929`**, Bet365 mean RPS = **`0.1931`** (`Bet365 minus Pinnacle` = `+0.00021`, 95% CI `[-0.00005, +0.00048]`), Headline Ensemble mean RPS on same matches = **`0.1970`** (`Ensemble minus Pinnacle` = `+0.00406`, 95% CI `[+0.00184, +0.00622]`).

| Extra Reference Bookmaker | Covered Matches ($N$) | Seasons Covered | Bookmaker RPS | Bookmaker Log Loss | Headline Ensemble RPS (Same Matches) | `Ensemble minus Bookmaker` RPS [95% CI] |
|---|---|---|---|---|---|---|
| **`Betbrain_Avg`** | 1,900 | `2013/14`–`2017/18` | **`0.1931`** | `0.9576` | `0.1970` | `+0.00388` (`[+0.00173, +0.00593]`) |

### 6.3 Exploratory Drift-Stress Season Breakdown (`2019/20` & `2020/21` / Seasonal Outcome Rates)
| Season | Matches | Observed Home Win % | Observed Draw % | Observed Away Win % | Headline Ensemble RPS | Elo RPS | Dixon-Coles (`exp_h1`) RPS | Bet365 RPS |
|---|---|---|---|---|---|---|---|---|
| `2013/14` | 380 | 47.11% | 20.53% | 32.37% | **0.1947** | 0.1960 | 0.1973 | 0.1918 |
| `2014/15` | 380 | 45.26% | 24.47% | 30.26% | **0.2015** | 0.2028 | 0.1987 | 0.1969 |
| `2015/16` | 380 | 41.32% | 28.16% | 30.53% | **0.2103** | 0.2127 | 0.2157 | 0.2098 |
| `2016/17` | 380 | 49.21% | 22.11% | 28.68% | **0.1885** | 0.1876 | 0.1962 | 0.1810 |
| `2017/18` | 380 | 45.53% | 26.05% | 28.42% | **0.1900** | 0.1909 | 0.1922 | 0.1862 |