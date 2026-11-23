# Phase 7 Final Test Evaluation Report (Held-Out Final Test Seasons)

## Provenance & Protocol Freeze Metadata
- **Execution Mode:** `LOCKED FINAL TEST`
- **Evaluated Seasons:** `2018/19` to `2025/26` (**8 seasons, 3,040 matches**; decay cutoff season `2017/18`, horizons $h = 1..8$).
- **Git Commit Hash (`HEAD`):** `16971f8fafcaf6b10c70947d18d0b6bde0ff59c9`
- **Locked Manifest SHA-256 (`configs/final_test_manifest.yaml`):** `492fcf319a3db3cabfcad4d22376d4af86561c3c7a0eedabd169965eec3b12a7`
- **Pre-Registered Protocol:** `configs/final_test_protocol.yaml`
- **Headline Method (`ensemble / simple_average`, uncalibrated):** Pooled RPS = **`0.2014`** (`0.201436`), Log Loss = **`0.9744`**, Brier = **`0.5784`**, Accuracy = **`53.78%`**, Macro-F1 = **`0.3944`** (vs Best Single Learner `elo` RPS **`0.2033`** and Primary Benchmark `Bet365` RPS **`0.1966`**).
- **Confirmatory Hypotheses Summary (13 tested items across H1–H7):** **`13` supported**, **`0` inconclusive**, **`0` contradicted**.

---

## 1. Pooled Performance Table (2018/19–2025/26, 3,040 Matches)

| Method | Model Key | Kernel | Matches | Log Loss | Brier Score | RPS (Primary) | Accuracy | Macro-F1 |
|---|---|---|---|---|---|---|---|---|
| Base Learner 1: Dixon-Coles (chosen `exp_h1`) | `dixon_coles` | `exp_h1` | 3040 | 0.9883 | 0.5882 | **0.2062** (`0.206238`) | 52.01% | 0.3836 |
| Base Learner 2: Elo + Ordered Logit (`none`) | `elo` | `none` | 3040 | 0.9799 | 0.5824 | **0.2033** (`0.203313`) | 53.09% | 0.3874 |
| Base Learner 3: Logistic Regression (chosen `full_uniform`) | `logistic_regression` | `full_uniform` | 3040 | 0.9804 | 0.5816 | **0.2027** (`0.202725`) | 53.59% | 0.3933 |
| Base Learner 4: Random Forest (chosen `full_uniform`) | `random_forest` | `full_uniform` | 3040 | 0.9800 | 0.5822 | **0.2032** (`0.203157`) | 52.99% | 0.3870 |
| Base Learner 5: LightGBM (chosen `full_uniform`) | `lightgbm` | `full_uniform` | 3040 | 0.9844 | 0.5844 | **0.2040** (`0.203961`) | 53.36% | 0.3942 |
| Kernel Comparison (H3/H5a): Dixon-Coles (`full_uniform`) | `dixon_coles` | `full_uniform` | 3040 | 1.0091 | 0.6019 | **0.2129** (`0.212896`) | 51.58% | 0.3726 |
| Kernel Comparison (H4a): Logistic Regression (`exp_h1`) | `logistic_regression` | `exp_h1` | 3040 | 0.9849 | 0.5853 | **0.2044** (`0.204393`) | 53.26% | 0.3920 |
| Kernel Comparison (H4b): Random Forest (`exp_h1`) | `random_forest` | `exp_h1` | 3040 | 0.9867 | 0.5865 | **0.2052** (`0.205181`) | 52.63% | 0.3870 |
| Kernel Comparison (H4c): LightGBM (`exp_h1`) | `lightgbm` | `exp_h1` | 3040 | 0.9931 | 0.5905 | **0.2066** (`0.206579`) | 52.60% | 0.3879 |
| **Headline Combiner: Simple Average (`simple_average`, Uncalibrated)** | `ensemble` | `simple_average` | 3040 | 0.9744 | 0.5784 | **0.2014** (`0.201436`) | 53.78% | 0.3944 |
| Ladder Combiner 2: Regularised Weighted Vote (`weighted_vote`) | `ensemble` | `weighted_vote` | 3040 | 0.9742 | 0.5783 | **0.2014** (`0.201415`) | 53.65% | 0.3935 |
| Ladder Combiner 3: Log-Odds Stacking (`stack`) | `ensemble` | `stack` | 3040 | 0.9747 | 0.5785 | **0.2015** (`0.201465`) | 53.59% | 0.3951 |
| Calibration Comparison (H6): Temp-Scaled Headline (`simple_average_temp`) | `ensemble` | `simple_average_temp` | 3040 | 0.9745 | 0.5784 | **0.2015** (`0.201493`) | 53.78% | 0.3944 |
| Baseline: Expanding Class Frequency (`expanding`) | `expanding_class_frequency` | `expanding` | 3040 | 1.0701 | 0.6477 | **0.2350** (`0.234971`) | 43.95% | 0.2035 |
| **Primary Benchmark: Bet365 Implied (`market`)** | `bet365` | `market` | 3040 | 0.9594 | 0.5683 | **0.1966** (`0.196633`) | 55.00% | 0.4074 |

---

## 2. Pre-Registered Confirmatory Hypotheses (H1–H7) & Season-Level Sign Consistency
Each hypothesis below is evaluated programmatically by `evaluate_hypothesis_status` in `src/experiments/report_final.py` using 2,000-resample match-level paired bootstrap 95% confidence intervals (`seed = 42`). Note that match-level intervals treat individual fixtures as independent and therefore **understate uncertainty** due to within-season team correlation; the rightmost column reports the number of individual seasons matching the predicted direction:

| ID | Hypothesis & Comparison | Metric | Predicted Direction | Pooled Estimate | 95% Bootstrap CI | Programmatic Status | Seasons Matching Predicted Sign |
|---|---|---|---|---|---|---|---|
| **H1** | Headline simple_average ensemble outperforms best single base learner (Elo) on RPS (`ensemble(simple_average) minus elo(none)`) | `rps` | `negative` | `-0.00188` | `[-0.00317, -0.00056]` | **`supported`** | **`7 / 8`** |
| **H2** | Bookmaker benchmark (Bet365) outperforms headline simple_average ensemble on RPS (`ensemble(simple_average) minus bet365(market)`) | `rps` | `positive` | `+0.00480` | `[+0.00324, +0.00638]` | **`supported`** | **`7 / 8`** |
| **H3** | Exponential recency weighting (exp_h1) improves Dixon-Coles over full_uniform on RPS (`dixon_coles(exp_h1) minus dixon_coles(full_uniform)`) | `rps` | `negative` | `-0.00666` | `[-0.00956, -0.00370]` | **`supported`** | **`7 / 8`** |
| **H4a** | Exponential recency weighting (exp_h1) degrades Logistic Regression vs full_uniform on RPS (`logistic_regression(exp_h1) minus logistic_regression(full_uniform)`) | `rps` | `positive` | `+0.00167` | `[+0.00056, +0.00282]` | **`supported`** | **`6 / 8`** |
| **H4b** | Exponential recency weighting (exp_h1) degrades Random Forest vs full_uniform on RPS (`random_forest(exp_h1) minus random_forest(full_uniform)`) | `rps` | `positive` | `+0.00202` | `[+0.00078, +0.00339]` | **`supported`** | **`7 / 8`** |
| **H4c** | Exponential recency weighting (exp_h1) degrades LightGBM vs full_uniform on RPS (`lightgbm(exp_h1) minus lightgbm(full_uniform)`) | `rps` | `positive` | `+0.00262` | `[+0.00082, +0.00442]` | **`supported`** | **`5 / 8`** |
| **H5a** | Frozen Dixon-Coles (full_uniform) decays over multi-season horizons h >= 2 vs retrained walk-forward (`mean over horizons h >= 2 of (frozen dixon_coles(full_uniform) RPS minus retrained walk-forward dixon_coles(full_uniform) RPS)`) | `rps` | `positive` | `+0.00305` | `[+0.00186, +0.00426]` | **`supported`** | **`7 / 7`** |
| **H5b_lr** | Frozen Logistic Regression (full_uniform) shows no multi-season parameter decay over horizons h >= 2 (`mean over horizons h >= 2 of (frozen logistic_regression(full_uniform) RPS minus retrained walk-forward logistic_regression(full_uniform) RPS)`) | `rps` | `contains_zero` | `+0.00030` | `[-0.00001, +0.00060]` | **`supported`** | **`7 / 7`** |
| **H5b_rf** | Frozen Random Forest (full_uniform) shows no multi-season parameter decay over horizons h >= 2 (`mean over horizons h >= 2 of (frozen random_forest(full_uniform) RPS minus retrained walk-forward random_forest(full_uniform) RPS)`) | `rps` | `contains_zero` | `+0.00054` | `[-0.00004, +0.00115]` | **`supported`** | **`6 / 7`** |
| **H5b_lgbm** | Frozen LightGBM (full_uniform) shows no multi-season parameter decay over horizons h >= 2 (`mean over horizons h >= 2 of (frozen lightgbm(full_uniform) RPS minus retrained walk-forward lightgbm(full_uniform) RPS)`) | `rps` | `contains_zero` | `+0.00004` | `[-0.00104, +0.00118]` | **`supported`** | **`7 / 7`** |
| **H6** | Post-hoc temperature scaling does not improve headline ensemble log loss (`ensemble(simple_average_temp) minus ensemble(simple_average)`) | `log_loss` | `not_negative` | `+0.00013` | `[-0.00070, +0.00095]` | **`supported`** | **`5 / 8`** |
| **H7a** | Headline max_prob correlates negatively with per-match RPS (`Spearman(max_prob, per_match_rps) for ensemble(simple_average)`) | `spearman_rho` | `negative` | `-0.47103` | `[-0.50901, -0.43102]` | **`supported`** | **`8 / 8`** |
| **H7b** | Base-learner disagreement adds no linear information beyond max_prob in OLS for per-match RPS (`OLS slope on standardised disagreement controlling for standardised max_prob`) | `ols_beta_disagreement` | `contains_zero` | `-0.00166` | `[-0.00600, +0.00298]` | **`supported`** | **`7 / 8`** |

### 2.1 Per-Season Breakdown of Confirmatory Hypothesis Comparisons
| ID | Comparison | `2018/19` | `2019/20` | `2020/21` | `2021/22` | `2022/23` | `2023/24` | `2024/25` | `2025/26` | Season Sign Count |
|---|---|---|---|---|---|---|---|---|---|---|
| **H1** | `ensemble(simple_average) minus elo(none)` | `-0.00000` | `-0.00160` | `-0.00582` | `-0.00184` | `-0.00158` | `-0.00138` | `-0.00331` | `+0.00053` | **`7 / 8`** |
| **H2** | `ensemble(simple_average) minus bet365(market)` | `+0.00540` | `-0.00052` | `+0.00604` | `+0.00662` | `+0.00387` | `+0.00512` | `+0.00952` | `+0.00237` | **`7 / 8`** |
| **H3** | `dixon_coles(exp_h1) minus dixon_coles(full_uniform)` | `-0.01286` | `-0.01140` | `-0.00046` | `-0.00703` | `+0.00616` | `-0.00808` | `-0.01735` | `-0.00224` | **`7 / 8`** |
| **H4a** | `logistic_regression(exp_h1) minus logistic_regression(full_uniform)` | `+0.00078` | `+0.00181` | `-0.00095` | `+0.00241` | `+0.00434` | `+0.00341` | `+0.00158` | `-0.00005` | **`6 / 8`** |
| **H4b** | `random_forest(exp_h1) minus random_forest(full_uniform)` | `-0.00093` | `+0.00099` | `+0.00527` | `+0.00171` | `+0.00573` | `+0.00043` | `+0.00062` | `+0.00238` | **`7 / 8`** |
| **H4c** | `lightgbm(exp_h1) minus lightgbm(full_uniform)` | `-0.00229` | `+0.00665` | `+0.00213` | `+0.00367` | `+0.00635` | `-0.00219` | `+0.00665` | `-0.00004` | **`5 / 8`** |
| **H5a** | `mean over horizons h >= 2 of (frozen dixon_coles(full_uniform) RPS minus retrained walk-forward dixon_coles(full_uniform) RPS)` | — ($h=1$) | `+0.00186` | `+0.00126` | `+0.00460` | `+0.00349` | `+0.00211` | `+0.00602` | `+0.00202` | **`7 / 7`** |
| **H5b_lr** | `mean over horizons h >= 2 of (frozen logistic_regression(full_uniform) RPS minus retrained walk-forward logistic_regression(full_uniform) RPS)` | — ($h=1$) | `-0.00006` | `+0.00036` | `+0.00028` | `-0.00042` | `+0.00031` | `+0.00089` | `+0.00076` | **`7 / 7`** |
| **H5b_rf** | `mean over horizons h >= 2 of (frozen random_forest(full_uniform) RPS minus retrained walk-forward random_forest(full_uniform) RPS)` | — ($h=1$) | `+0.00084` | `-0.00030` | `+0.00061` | `-0.00112` | `+0.00253` | `+0.00008` | `+0.00117` | **`6 / 7`** |
| **H5b_lgbm** | `mean over horizons h >= 2 of (frozen lightgbm(full_uniform) RPS minus retrained walk-forward lightgbm(full_uniform) RPS)` | — ($h=1$) | `+0.00091` | `-0.00054` | `-0.00005` | `-0.00137` | `-0.00042` | `+0.00098` | `+0.00075` | **`7 / 7`** |
| **H6** | `ensemble(simple_average_temp) minus ensemble(simple_average)` | `-0.00192` | `+0.00020` | `+0.00283` | `-0.00070` | `+0.00016` | `-0.00186` | `+0.00138` | `+0.00092` | **`5 / 8`** |
| **H7a** | `Spearman(max_prob, per_match_rps) for ensemble(simple_average)` | `-0.59802` | `-0.49150` | `-0.33397` | `-0.50728` | `-0.43477` | `-0.56035` | `-0.43075` | `-0.38936` | **`8 / 8`** |
| **H7b** | `OLS slope on standardised disagreement controlling for standardised max_prob` | `-0.01276` | `+0.00518` | `+0.00322` | `-0.00420` | `-0.00938` | `+0.00045` | `-0.00382` | `+0.00244` | **`7 / 8`** |

---

## 3. Per-Season RPS Breakdown Across All Evaluated Methods

| Method | Kernel | `2018/19` | `2019/20` | `2020/21` | `2021/22` | `2022/23` | `2023/24` | `2024/25` | `2025/26` | Pooled RPS |
|---|---|---|---|---|---|---|---|---|---|---|
| Base Learner 1: Dixon-Coles (chosen `exp_h1`) | `exp_h1` | 0.1898 | 0.1996 | 0.2243 | 0.1973 | 0.2199 | 0.1922 | 0.2154 | 0.2115 | **0.2062** |
| Base Learner 2: Elo + Ordered Logit (`none`) | `none` | 0.1911 | 0.1998 | 0.2256 | 0.1975 | 0.2045 | 0.1904 | 0.2101 | 0.2076 | **0.2033** |
| Base Learner 3: Logistic Regression (chosen `full_uniform`) | `full_uniform` | 0.1940 | 0.2010 | 0.2200 | 0.1970 | 0.2036 | 0.1888 | 0.2070 | 0.2104 | **0.2027** |
| Base Learner 4: Random Forest (chosen `full_uniform`) | `full_uniform` | 0.1946 | 0.2015 | 0.2205 | 0.1993 | 0.2014 | 0.1916 | 0.2072 | 0.2091 | **0.2032** |
| Base Learner 5: LightGBM (chosen `full_uniform`) | `full_uniform` | 0.1943 | 0.1999 | 0.2222 | 0.2003 | 0.2017 | 0.1938 | 0.2083 | 0.2111 | **0.2040** |
| Kernel Comparison (H3/H5a): Dixon-Coles (`full_uniform`) | `full_uniform` | 0.2027 | 0.2110 | 0.2247 | 0.2043 | 0.2137 | 0.2003 | 0.2327 | 0.2137 | **0.2129** |
| Kernel Comparison (H4a): Logistic Regression (`exp_h1`) | `exp_h1` | 0.1948 | 0.2028 | 0.2191 | 0.1994 | 0.2079 | 0.1922 | 0.2085 | 0.2103 | **0.2044** |
| Kernel Comparison (H4b): Random Forest (`exp_h1`) | `exp_h1` | 0.1937 | 0.2025 | 0.2258 | 0.2010 | 0.2071 | 0.1920 | 0.2078 | 0.2115 | **0.2052** |
| Kernel Comparison (H4c): LightGBM (`exp_h1`) | `exp_h1` | 0.1920 | 0.2066 | 0.2244 | 0.2039 | 0.2080 | 0.1916 | 0.2149 | 0.2111 | **0.2066** |
| **Headline Combiner: Simple Average (`simple_average`, Uncalibrated)** | `simple_average` | 0.1911 | 0.1982 | 0.2197 | 0.1957 | 0.2029 | 0.1890 | 0.2068 | 0.2081 | **0.2014** |
| Ladder Combiner 2: Regularised Weighted Vote (`weighted_vote`) | `weighted_vote` | 0.1907 | 0.1981 | 0.2199 | 0.1953 | 0.2035 | 0.1888 | 0.2069 | 0.2080 | **0.2014** |
| Ladder Combiner 3: Log-Odds Stacking (`stack`) | `stack` | 0.1895 | 0.1985 | 0.2196 | 0.1938 | 0.2083 | 0.1868 | 0.2071 | 0.2081 | **0.2015** |
| Calibration Comparison (H6): Temp-Scaled Headline (`simple_average_temp`) | `simple_average_temp` | 0.1907 | 0.1984 | 0.2205 | 0.1955 | 0.2029 | 0.1885 | 0.2072 | 0.2083 | **0.2015** |
| Baseline: Expanding Class Frequency (`expanding`) | `expanding` | 0.2381 | 0.2302 | 0.2486 | 0.2363 | 0.2275 | 0.2342 | 0.2370 | 0.2278 | **0.2350** |
| **Primary Benchmark: Bet365 Implied (`market`)** | `market` | 0.1857 | 0.1988 | 0.2137 | 0.1890 | 0.1990 | 0.1839 | 0.1972 | 0.2057 | **0.1966** |

---

## 4. Multi-Horizon Frozen-Cutoff Decay Analysis (Cutoff Season `2017/18`, Horizons $h = 1..8$)
Models trained once on all seasons up to and including `2017/18` and evaluated across `2018/19` ($h=1$) through `2025/26` ($h=8$) without retraining:

| Model (`kernel`) | Horizon $h$ | Target Season | Frozen RPS | Retrained Walk-Forward RPS | Bet365 RPS | Excess Over Bet365 (`Frozen - Bet365`) [95% CI] | Cost of Not Retraining (`Frozen - Retrained`) [95% CI] |
|---|---|---|---|---|---|---|---|
| **`dixon_coles` (`exp_h1`)** | $h = 1$ | `2018/19` | `0.1898` | `0.1898` | `0.1857` | `+0.00415` (`[-0.00201, +0.01008]`) | `+0.00000` (`[+0.00000, +0.00000]`) |
| **`dixon_coles` (`exp_h1`)** | $h = 2$ | `2019/20` | `0.2028` | `0.1996` | `0.1988` | `+0.00400` (`[-0.00421, +0.01200]`) | `+0.00320` (`[-0.00119, +0.00751]`) |
| **`dixon_coles` (`exp_h1`)** | $h = 3$ | `2020/21` | `0.2273` | `0.2243` | `0.2137` | `+0.01355` (`[+0.00367, +0.02307]`) | `+0.00297` (`[-0.00356, +0.00950]`) |
| **`dixon_coles` (`exp_h1`)** | $h = 4$ | `2021/22` | `0.1991` | `0.1973` | `0.1890` | `+0.01005` (`[+0.00162, +0.01852]`) | `+0.00178` (`[-0.00664, +0.01036]`) |
| **`dixon_coles` (`exp_h1`)** | $h = 5$ | `2022/23` | `0.2198` | `0.2199` | `0.1990` | `+0.02077` (`[+0.00960, +0.03239]`) | `-0.00008` (`[-0.00969, +0.00958]`) |
| **`dixon_coles` (`exp_h1`)** | $h = 6$ | `2023/24` | `0.2087` | `0.1922` | `0.1839` | `+0.02483` (`[+0.01350, +0.03695]`) | `+0.01651` (`[+0.00581, +0.02762]`) |
| **`dixon_coles` (`exp_h1`)** | $h = 7$ | `2024/25` | `0.2539` | `0.2154` | `0.1972` | `+0.05668` (`[+0.04077, +0.07155]`) | `+0.03856` (`[+0.02686, +0.05021]`) |
| **`dixon_coles` (`exp_h1`)** | $h = 8$ | `2025/26` | `0.2316` | `0.2115` | `0.2057` | `+0.02588` (`[+0.01379, +0.03828]`) | `+0.02013` (`[+0.00721, +0.03331]`) |
| **`dixon_coles` (`full_uniform`)** | $h = 1$ | `2018/19` | `0.2027` | `0.2027` | `0.1857` | `+0.01702` (`[+0.00799, +0.02601]`) | `+0.00000` (`[+0.00000, +0.00000]`) |
| **`dixon_coles` (`full_uniform`)** | $h = 2$ | `2019/20` | `0.2128` | `0.2110` | `0.1988` | `+0.01405` (`[+0.00301, +0.02471]`) | `+0.00186` (`[+0.00071, +0.00298]`) |
| **`dixon_coles` (`full_uniform`)** | $h = 3$ | `2020/21` | `0.2260` | `0.2247` | `0.2137` | `+0.01230` (`[+0.00186, +0.02294]`) | `+0.00126` (`[-0.00104, +0.00362]`) |
| **`dixon_coles` (`full_uniform`)** | $h = 4$ | `2021/22` | `0.2089` | `0.2043` | `0.1890` | `+0.01989` (`[+0.01117, +0.02906]`) | `+0.00460` (`[+0.00213, +0.00717]`) |
| **`dixon_coles` (`full_uniform`)** | $h = 5$ | `2022/23` | `0.2172` | `0.2137` | `0.1990` | `+0.01818` (`[+0.00692, +0.02959]`) | `+0.00349` (`[+0.00005, +0.00676]`) |
| **`dixon_coles` (`full_uniform`)** | $h = 6$ | `2023/24` | `0.2024` | `0.2003` | `0.1839` | `+0.01851` (`[+0.00849, +0.02878]`) | `+0.00211` (`[-0.00174, +0.00601]`) |
| **`dixon_coles` (`full_uniform`)** | $h = 7$ | `2024/25` | `0.2387` | `0.2327` | `0.1972` | `+0.04150` (`[+0.02810, +0.05398]`) | `+0.00602` (`[+0.00192, +0.01027]`) |
| **`dixon_coles` (`full_uniform`)** | $h = 8$ | `2025/26` | `0.2158` | `0.2137` | `0.2057` | `+0.01001` (`[+0.00090, +0.01952]`) | `+0.00202` (`[-0.00191, +0.00588]`) |
| **`elo` (`none`)** | $h = 1$ | `2018/19` | `0.1949` | `0.1911` | `0.1857` | `+0.00917` (`[+0.00250, +0.01585]`) | `+0.00376` (`[-0.00067, +0.00801]`) |
| **`elo` (`none`)** | $h = 2$ | `2019/20` | `0.2048` | `0.1998` | `0.1988` | `+0.00602` (`[-0.00240, +0.01396]`) | `+0.00494` (`[-0.00090, +0.01079]`) |
| **`elo` (`none`)** | $h = 3$ | `2020/21` | `0.2284` | `0.2256` | `0.2137` | `+0.01472` (`[+0.00518, +0.02401]`) | `+0.00286` (`[-0.00372, +0.00977]`) |
| **`elo` (`none`)** | $h = 4$ | `2021/22` | `0.2038` | `0.1975` | `0.1890` | `+0.01471` (`[+0.00639, +0.02326]`) | `+0.00625` (`[+0.00022, +0.01283]`) |
| **`elo` (`none`)** | $h = 5$ | `2022/23` | `0.2197` | `0.2045` | `0.1990` | `+0.02072` (`[+0.00956, +0.03216]`) | `+0.01527` (`[+0.00703, +0.02380]`) |
| **`elo` (`none`)** | $h = 6$ | `2023/24` | `0.2088` | `0.1904` | `0.1839` | `+0.02489` (`[+0.01344, +0.03722]`) | `+0.01838` (`[+0.00803, +0.02949]`) |
| **`elo` (`none`)** | $h = 7$ | `2024/25` | `0.2523` | `0.2101` | `0.1972` | `+0.05504` (`[+0.03943, +0.06957]`) | `+0.04220` (`[+0.02901, +0.05501]`) |
| **`elo` (`none`)** | $h = 8$ | `2025/26` | `0.2307` | `0.2076` | `0.2057` | `+0.02500` (`[+0.01295, +0.03716]`) | `+0.02316` (`[+0.00920, +0.03745]`) |
| **`lightgbm` (`full_uniform`)** | $h = 1$ | `2018/19` | `0.1943` | `0.1943` | `0.1857` | `+0.00863` (`[+0.00317, +0.01406]`) | `+0.00000` (`[+0.00000, +0.00000]`) |
| **`lightgbm` (`full_uniform`)** | $h = 2$ | `2019/20` | `0.2009` | `0.1999` | `0.1988` | `+0.00210` (`[-0.00418, +0.00836]`) | `+0.00091` (`[-0.00222, +0.00400]`) |
| **`lightgbm` (`full_uniform`)** | $h = 3$ | `2020/21` | `0.2217` | `0.2222` | `0.2137` | `+0.00797` (`[+0.00087, +0.01502]`) | `-0.00054` (`[-0.00386, +0.00254]`) |
| **`lightgbm` (`full_uniform`)** | $h = 4$ | `2021/22` | `0.2002` | `0.2003` | `0.1890` | `+0.01117` (`[+0.00548, +0.01706]`) | `-0.00005` (`[-0.00174, +0.00169]`) |
| **`lightgbm` (`full_uniform`)** | $h = 5$ | `2022/23` | `0.2003` | `0.2017` | `0.1990` | `+0.00129` (`[-0.00463, +0.00707]`) | `-0.00137` (`[-0.00409, +0.00131]`) |
| **`lightgbm` (`full_uniform`)** | $h = 6$ | `2023/24` | `0.1934` | `0.1938` | `0.1839` | `+0.00953` (`[+0.00370, +0.01535]`) | `-0.00042` (`[-0.00215, +0.00135]`) |
| **`lightgbm` (`full_uniform`)** | $h = 7$ | `2024/25` | `0.2093` | `0.2083` | `0.1972` | `+0.01204` (`[+0.00675, +0.01686]`) | `+0.00098` (`[-0.00373, +0.00558]`) |
| **`lightgbm` (`full_uniform`)** | $h = 8$ | `2025/26` | `0.2119` | `0.2111` | `0.2057` | `+0.00614` (`[+0.00041, +0.01227]`) | `+0.00075` (`[-0.00161, +0.00310]`) |
| **`logistic_regression` (`full_uniform`)** | $h = 1$ | `2018/19` | `0.1940` | `0.1940` | `0.1857` | `+0.00834` (`[+0.00226, +0.01403]`) | `+0.00000` (`[+0.00000, +0.00000]`) |
| **`logistic_regression` (`full_uniform`)** | $h = 2$ | `2019/20` | `0.2009` | `0.2010` | `0.1988` | `+0.00219` (`[-0.00498, +0.00908]`) | `-0.00006` (`[-0.00047, +0.00035]`) |
| **`logistic_regression` (`full_uniform`)** | $h = 3$ | `2020/21` | `0.2204` | `0.2200` | `0.2137` | `+0.00669` (`[-0.00005, +0.01348]`) | `+0.00036` (`[-0.00008, +0.00077]`) |
| **`logistic_regression` (`full_uniform`)** | $h = 4$ | `2021/22` | `0.1973` | `0.1970` | `0.1890` | `+0.00823` (`[+0.00253, +0.01441]`) | `+0.00028` (`[-0.00064, +0.00113]`) |
| **`logistic_regression` (`full_uniform`)** | $h = 5$ | `2022/23` | `0.2032` | `0.2036` | `0.1990` | `+0.00415` (`[-0.00169, +0.00993]`) | `-0.00042` (`[-0.00130, +0.00045]`) |
| **`logistic_regression` (`full_uniform`)** | $h = 6$ | `2023/24` | `0.1891` | `0.1888` | `0.1839` | `+0.00527` (`[-0.00045, +0.01099]`) | `+0.00031` (`[-0.00048, +0.00106]`) |
| **`logistic_regression` (`full_uniform`)** | $h = 7$ | `2024/25` | `0.2079` | `0.2070` | `0.1972` | `+0.01062` (`[+0.00455, +0.01694]`) | `+0.00089` (`[-0.00007, +0.00187]`) |
| **`logistic_regression` (`full_uniform`)** | $h = 8$ | `2025/26` | `0.2111` | `0.2104` | `0.2057` | `+0.00537` (`[-0.00015, +0.01139]`) | `+0.00076` (`[-0.00043, +0.00196]`) |
| **`random_forest` (`full_uniform`)** | $h = 1$ | `2018/19` | `0.1946` | `0.1946` | `0.1857` | `+0.00896` (`[+0.00349, +0.01426]`) | `+0.00000` (`[+0.00000, +0.00000]`) |
| **`random_forest` (`full_uniform`)** | $h = 2$ | `2019/20` | `0.2023` | `0.2015` | `0.1988` | `+0.00359` (`[-0.00261, +0.00978]`) | `+0.00084` (`[-0.00010, +0.00172]`) |
| **`random_forest` (`full_uniform`)** | $h = 3$ | `2020/21` | `0.2202` | `0.2205` | `0.2137` | `+0.00648` (`[-0.00046, +0.01313]`) | `-0.00030` (`[-0.00149, +0.00085]`) |
| **`random_forest` (`full_uniform`)** | $h = 4$ | `2021/22` | `0.1999` | `0.1993` | `0.1890` | `+0.01088` (`[+0.00554, +0.01613]`) | `+0.00061` (`[-0.00091, +0.00216]`) |
| **`random_forest` (`full_uniform`)** | $h = 5$ | `2022/23` | `0.2003` | `0.2014` | `0.1990` | `+0.00125` (`[-0.00456, +0.00682]`) | `-0.00112` (`[-0.00269, +0.00049]`) |
| **`random_forest` (`full_uniform`)** | $h = 6$ | `2023/24` | `0.1941` | `0.1916` | `0.1839` | `+0.01023` (`[+0.00422, +0.01630]`) | `+0.00253` (`[+0.00094, +0.00408]`) |
| **`random_forest` (`full_uniform`)** | $h = 7$ | `2024/25` | `0.2073` | `0.2072` | `0.1972` | `+0.01007` (`[+0.00520, +0.01473]`) | `+0.00008` (`[-0.00203, +0.00221]`) |
| **`random_forest` (`full_uniform`)** | $h = 8$ | `2025/26` | `0.2103` | `0.2091` | `0.2057` | `+0.00455` (`[-0.00124, +0.01061]`) | `+0.00117` (`[-0.00067, +0.00320]`) |

---

## 5. Calibration Reliability & Confidence Analysis

### 5.1 Expected Calibration Error (ECE) & Perfect-Calibration Simulated Noise Floor
| Method | Class / Metric | Observed ECE | Perfect-Calibration Sim Mean ECE | Perfect-Calibration 95% Range | Observed Inside 95% Range? | Brier REL Component |
|---|---|---|---|---|---|---|
| **Headline Ensemble (`simple_average`, Uncalibrated)** | Home Win ($H$) | **`0.0208`** | `0.0212` | `[0.0120, 0.0317]` | **Yes** | `0.00060` |
| **Headline Ensemble (`simple_average`, Uncalibrated)** | Draw ($D$) | **`0.0191`** | `0.0194` | `[0.0112, 0.0292]` | **Yes** | `0.00055` |
| **Headline Ensemble (`simple_average`, Uncalibrated)** | Away Win ($A$) | **`0.0278`** | `0.0195` | `[0.0109, 0.0299]` | **Yes** | `0.00101` |
| **Headline Ensemble (`simple_average`, Uncalibrated)** | **Mean 3-Class** | **`0.0226`** | `0.0200` | `[0.0144, 0.0263]` | **Yes** | `0.00216` |
| **Headline Ensemble (`simple_average_temp`, Temp-Scaled)** | Home Win ($H$) | **`0.0223`** | `0.0212` | `[0.0121, 0.0312]` | **Yes** | `0.00066` |
| **Headline Ensemble (`simple_average_temp`, Temp-Scaled)** | Draw ($D$) | **`0.0184`** | `0.0193` | `[0.0112, 0.0290]` | **Yes** | `0.00050` |
| **Headline Ensemble (`simple_average_temp`, Temp-Scaled)** | Away Win ($A$) | **`0.0263`** | `0.0193` | `[0.0111, 0.0295]` | **Yes** | `0.00089` |
| **Headline Ensemble (`simple_average_temp`, Temp-Scaled)** | **Mean 3-Class** | **`0.0223`** | `0.0199` | `[0.0143, 0.0264]` | **Yes** | `0.00205` |
| **Bet365 Benchmark (`market`)** | Home Win ($H$) | **`0.0204`** | `0.0209` | `[0.0118, 0.0311]` | **Yes** | `0.00070` |
| **Bet365 Benchmark (`market`)** | Draw ($D$) | **`0.0152`** | `0.0195` | `[0.0111, 0.0298]` | **Yes** | `0.00040` |
| **Bet365 Benchmark (`market`)** | Away Win ($A$) | **`0.0215`** | `0.0195` | `[0.0113, 0.0291]` | **Yes** | `0.00060` |
| **Bet365 Benchmark (`market`)** | **Mean 3-Class** | **`0.0190`** | `0.0200` | `[0.0147, 0.0260]` | **Yes** | `0.00171` |

### 5.2 Confidence Spearman Correlations, Accuracy–Coverage Curve, & OLS Disagreement Regression
| Method | Confidence Measure | Target Outcome | Pooled Spearman $\rho$ | 95% Bootstrap CI |
|---|---|---|---|---|
| **Ensemble** | `max_prob` | Per-Match RPS | **`-0.4710`** | `[-0.5090, -0.4310]` |
| **Ensemble** | `entropy` | Per-Match RPS | **`+0.4706`** | `[+0.4346, +0.5051]` |
| **Ensemble** | `disagreement` | Per-Match RPS | **`+0.0383`** | `[+0.0038, +0.0735]` |
| **Ensemble** | `max_prob` | Correct Prediction (Accuracy) | **`+0.2495`** | `[+0.2151, +0.2833]` |
| **Bet365** | `max_prob` | Per-Match RPS | **`-0.4893`** | `[-0.5242, -0.4545]` |
| **Bet365** | `entropy` | Per-Match RPS | **`+0.4887`** | `[+0.4499, +0.5228]` |
| **Bet365** | `max_prob` | Correct Prediction (Accuracy) | **`+0.2633`** | `[+0.2300, +0.2949]` |

#### Accuracy–Coverage Curve by `max_prob`
| Coverage Subset | Matches ($N$) | Ensemble Min `max_prob` | Ensemble Accuracy [95% CI] | Ensemble Mean RPS | Bet365 Accuracy [95% CI] | Bet365 Mean RPS |
|---|---|---|---|---|---|---|
| **Top 100%** | 3040 | `0.3488` | **53.78%** (`[52.04%, 55.59%]`) | `0.2014` | **55.00%** (`[53.26%, 56.84%]`) | `0.1966` |
| **Top 80%** | 2432 | `0.4130` | **57.40%** (`[55.55%, 59.38%]`) | `0.1930` | **58.51%** (`[56.66%, 60.44%]`) | `0.1883` |
| **Top 60%** | 1824 | `0.4756` | **62.06%** (`[59.65%, 64.14%]`) | `0.1817` | **64.04%** (`[61.84%, 66.23%]`) | `0.1751` |
| **Top 40%** | 1216 | `0.5482` | **66.94%** (`[64.31%, 69.82%]`) | `0.1654` | **69.49%** (`[66.86%, 71.96%]`) | `0.1559` |
| **Top 20%** | 608 | `0.6473` | **74.18%** (`[70.88%, 77.63%]`) | `0.1430` | **76.32%** (`[72.86%, 79.61%]`) | `0.1299` |

- **OLS Regression (`per_match_rps ~ z(max_prob) + z(disagreement)`):** Intercept $\hat{\beta}_0 = 0.20144$, $\hat{\beta}_{\text{max\_prob}} = -0.03522$ (95% CI `[-0.04095, -0.02938]`), $\hat{\beta}_{\text{disagreement}} = -0.00166$ (95% CI `[-0.00600, +0.00298]`, $\Delta R^2 = +0.000148$).

---

## 6. Exploratory Analyses (Clearly Labelled as Exploratory, Not Confirmatory)
*Exploratory Notice: The subsections below are pre-planned exploratory diagnostics from `configs/final_test_protocol.yaml` and are not confirmatory hypothesis tests.*

### 6.1 Exploratory Check: Are Away-Win Probabilities for Strong Away Favourites Under-Predicted?
Decile reliability table for Away Win (`A`), inspecting whether top deciles (Bins 9 and 10, representing strong away favourites) have observed away-win frequencies higher than their mean predicted probability:

| Decile Bin | Count | Headline Uncal Mean Pred $P(A)$ | Headline Uncal Obs Freq | Headline Signed Gap (`Pred - Obs`) | Bet365 Mean Pred $P(A)$ | Bet365 Obs Freq | Bet365 Signed Gap (`Pred - Obs`) |
|---|---|---|---|---|---|---|---|
| Bin 1 | 304 | `0.0837` | `0.0954` | `-0.0117` | `0.0737` | `0.1020` | `-0.0283` |
| Bin 2 | 304 | `0.1355` | `0.1250` | `+0.0105` | `0.1321` | `0.0954` | `+0.0367` |
| Bin 3 | 304 | `0.1811` | `0.2039` | `-0.0228` | `0.1797` | `0.2039` | `-0.0242` |
| Bin 4 | 304 | `0.2195` | `0.2303` | `-0.0107` | `0.2301` | `0.2138` | `+0.0163` |
| Bin 5 | 304 | `0.2601` | `0.2862` | `-0.0260` | `0.2743` | `0.2993` | `-0.0251` |
| Bin 6 | 304 | `0.3001` | `0.3586` | `-0.0585` | `0.3216` | `0.3355` | `-0.0139` |
| Bin 7 | 304 | `0.3461` | `0.3651` | `-0.0190` | `0.3719` | `0.3783` | `-0.0063` |
| Bin 8 | 304 | `0.4052` | `0.4507` | `-0.0455` | `0.4391` | `0.4342` | `+0.0049` |
| Bin 9 | 304 | `0.4896` | `0.5230` | `-0.0335` | `0.5324` | `0.5164` | `+0.0159` |
| Bin 10 | 304 | `0.6249` | `0.6645` | `-0.0396` | `0.6804` | `0.7237` | `-0.0433` |

- **Exploratory Away-Favourite Observation:** In Bin 9 ($n=304$), the headline ensemble predicts mean $P(A) = 0.4896$ vs observed away-win frequency `0.5230` (signed gap `Pred - Obs` = `-0.0335`); in Bin 10 ($n=304$), it predicts `0.6249` vs observed `0.6645` (signed gap `-0.0396`). **Hypothesis:** Because equal-weight averaging combines shrinkage-heavy statistical ratings (`Dixon-Coles`, `Elo`) and regularised tree/linear models, extreme away-favourite probabilities are moderately compressed toward the prior mean.

### 6.2 Exploratory Benchmark Comparison: Pinnacle vs Bet365 & Closing/Market-Average Odds
- **Pinnacle vs Bet365 (Full Covered Intersection of `2,870 / 3,040` Matches):** Pinnacle mean RPS = **`0.1955`**, Bet365 mean RPS = **`0.1956`** (`Bet365 minus Pinnacle` = `+0.00010`, 95% CI `[-0.00010, +0.00030]`), Headline Ensemble mean RPS on same matches = **`0.2005`** (`Ensemble minus Pinnacle` = `+0.00493`, 95% CI `[+0.00329, +0.00659]`).
- **Pinnacle Complete Seasons (`2018/19`–`2024/25`, `2,660` Matches):** Pinnacle mean RPS = **`0.1952`**, Bet365 mean RPS = **`0.1953`** (`Bet365 minus Pinnacle` = `+0.00009`, 95% CI `[-0.00013, +0.00030]`), Headline Ensemble mean RPS on same matches = **`0.2005`** (`Ensemble minus Pinnacle` = `+0.00524`, 95% CI `[+0.00345, +0.00703]`).
- **Pinnacle Partial Season Intersection (`2025/26`, `210 / 380` Covered Matches):** Pinnacle mean RPS = **`0.1991`**, Bet365 mean RPS on same `210` matches = **`0.1994`** (`Bet365 minus Pinnacle` = `+0.00028`, 95% CI `[-0.00037, +0.00087]`), Headline Ensemble mean RPS on same `210` matches = **`0.2002`** (`Ensemble minus Pinnacle` = `+0.00109`, 95% CI `[-0.00443, +0.00683]`).

| Season | Total Matches | Pinnacle Covered Matches | Headline Ensemble RPS (Same Covered Matches) | Bet365 RPS (Same Covered Matches) | Pinnacle RPS (Covered Matches) |
|---|---|---|---|---|---|
| `2018/19` | 380 | 380 / 380 | `0.1911` | `0.1857` | **`0.1855`** |
| `2019/20` | 380 | 380 / 380 | `0.1982` | `0.1988` | **`0.1986`** |
| `2020/21` | 380 | 380 / 380 | `0.2197` | `0.2137` | **`0.2136`** |
| `2021/22` | 380 | 380 / 380 | `0.1957` | `0.1890` | **`0.1889`** |
| `2022/23` | 380 | 380 / 380 | `0.2029` | `0.1990` | **`0.1993`** |
| `2023/24` | 380 | 380 / 380 | `0.1890` | `0.1839` | **`0.1836`** |
| `2024/25` | 380 | 380 / 380 | `0.2068` | `0.1972` | **`0.1973`** |
| `2025/26` | 380 | 210 / 380 | `0.2002` | `0.1994` | **`0.1991`** |

| Extra Reference Bookmaker | Covered Matches ($N$) | Seasons Covered | Bookmaker RPS | Bookmaker Log Loss | Headline Ensemble RPS (Same Matches) | `Ensemble minus Bookmaker` RPS [95% CI] |
|---|---|---|---|---|---|---|
| **`Market_Avg`** | 2,660 / 2,660 | `2019/20`–`2025/26` | **`0.1981`** | `0.9677` | `0.2029` | `+0.00486` (`[+0.00321, +0.00653]`) |
| **`Market_Avg_Closing`** | 2,660 / 2,660 | `2019/20`–`2025/26` | **`0.1968`** | `0.9639` | `0.2029` | `+0.00616` (`[+0.00429, +0.00795]`) |
| **`Bet365_Closing`** | 2,660 / 2,660 | `2019/20`–`2025/26` | **`0.1968`** | `0.9640` | `0.2029` | `+0.00615` (`[+0.00427, +0.00797]`) |
| **`Betbrain_Avg`** | 380 / 380 | `2018/19`–`2018/19` | **`0.1858`** | `0.8936` | `0.1911` | `+0.00534` (`[+0.00114, +0.00968]`) |

### 6.3 Exploratory Drift-Stress Season Breakdown (`2019/20` & `2020/21` / Seasonal Outcome Rates)
| Season | Matches | Observed Home Win % | Observed Draw % | Observed Away Win % | Headline Ensemble RPS | Elo RPS | Dixon-Coles (`exp_h1`) RPS | Bet365 RPS |
|---|---|---|---|---|---|---|---|---|
| `2018/19` | 380 | 47.63% | 18.68% | 33.68% | **0.1911** | 0.1911 | 0.1898 | 0.1857 |
| `2019/20` *(COVID / No-Crowd Drift Stress)* | 380 | 45.26% | 24.21% | 30.53% | **0.1982** | 0.1998 | 0.1996 | 0.1988 |
| `2020/21` *(COVID / No-Crowd Drift Stress)* | 380 | 37.89% | 21.84% | 40.26% | **0.2197** | 0.2256 | 0.2243 | 0.2137 |
| `2021/22` | 380 | 42.89% | 23.16% | 33.95% | **0.1957** | 0.1975 | 0.1973 | 0.1890 |
| `2022/23` | 380 | 48.42% | 22.89% | 28.68% | **0.2029** | 0.2045 | 0.2199 | 0.1990 |
| `2023/24` | 380 | 46.05% | 21.58% | 32.37% | **0.1890** | 0.1904 | 0.1922 | 0.1839 |
| `2024/25` | 380 | 40.79% | 24.47% | 34.74% | **0.2068** | 0.2101 | 0.2154 | 0.1972 |
| `2025/26` | 380 | 42.63% | 27.37% | 30.00% | **0.2081** | 0.2076 | 0.2115 | 0.2057 |

---

## 7. Deviations from Protocol
- The report generator (`src/experiments/report_final.py`) originally stopped on partial Pinnacle coverage (`get_bookmaker_benchmark` raised `ValueError` on missing Pinnacle odds rows, covering `2,870 / 3,040` evaluated matches); it was fixed after the final predictions were produced so that partial benchmarks are evaluated on the intersection of covered matches while Bet365 pre-match remains strict and zero or negative odds in any present row remain an error for every benchmark.
- The dry run (`2013/14`–`2017/18`) did not cover partial benchmark coverage because Pinnacle has 100% coverage (`380 / 380` matches per season) across all five development seasons.
- The SHA-256 hashes of `final_base.parquet`, `final_ladder.parquet`, `final_calibrated.parquet`, and `final_decay.parquet` are read from `reports/final_prediction_hashes.txt` and recomputed at report time. Verification status: the recorded and recomputed SHA-256 hashes across `4 / 4` final prediction files are **IDENTICAL** (`all_identical = True`).

| Prediction Artifact | Recorded SHA-256 (`reports/final_prediction_hashes.txt`) | Recomputed SHA-256 at Report Time | Identical? |
|---|---|---|---|
| `data/predictions/final_base.parquet` | `8037aca5b5efb4ae2c4272c85c1fba3b986eb970f8038b43f5d8c79232f6f03c` | `8037aca5b5efb4ae2c4272c85c1fba3b986eb970f8038b43f5d8c79232f6f03c` | **Yes (Identical)** |
| `data/predictions/final_ladder.parquet` | `404cd084d58d41825e6c643fd74d42f0414ad686f17436f577194801d2abb904` | `404cd084d58d41825e6c643fd74d42f0414ad686f17436f577194801d2abb904` | **Yes (Identical)** |
| `data/predictions/final_calibrated.parquet` | `4f476875b30e69ca5d0c465d37f2fd19298764ffa4f8bd7d58f46a561a1a7bc5` | `4f476875b30e69ca5d0c465d37f2fd19298764ffa4f8bd7d58f46a561a1a7bc5` | **Yes (Identical)** |
| `data/predictions/final_decay.parquet` | `2dc01c85c300a134bb5de209f506694c51cc4c8a1658bad22e4091e7aac71c0e` | `2dc01c85c300a134bb5de209f506694c51cc4c8a1658bad22e4091e7aac71c0e` | **Yes (Identical)** |

| Season | Total Matches | Pinnacle Covered Matches | Headline Ensemble RPS (Covered Intersection) | Bet365 RPS (Covered Intersection) | Pinnacle RPS (Covered Intersection) |
|---|---|---|---|---|---|
| `2018/19` | 380 | 380 / 380 | `0.1911` | `0.1857` | **`0.1855`** |
| `2019/20` | 380 | 380 / 380 | `0.1982` | `0.1988` | **`0.1986`** |
| `2020/21` | 380 | 380 / 380 | `0.2197` | `0.2137` | **`0.2136`** |
| `2021/22` | 380 | 380 / 380 | `0.1957` | `0.1890` | **`0.1889`** |
| `2022/23` | 380 | 380 / 380 | `0.2029` | `0.1990` | **`0.1993`** |
| `2023/24` | 380 | 380 / 380 | `0.1890` | `0.1839` | **`0.1836`** |
| `2024/25` | 380 | 380 / 380 | `0.2068` | `0.1972` | **`0.1973`** |
| `2025/26` | 380 | 210 / 380 | `0.2002` | `0.1994` | **`0.1991`** |