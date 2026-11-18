# Feature Engineering Report

## Executive Summary
- **Total Features:** 97 features engineered across rolling form, venue-specific splits, exponential decay weighting, rest schedule, cold-start indicator, promotion status, and matchweek progression.
- **Temporal Rule:** Strict pre-match availability ($Date < D$) enforced with zero leakage.
- **Overall Predictive Signal:** The primary form feature (`diff_roll_pts_10`) achieves an overall Pearson correlation of **+0.3528** with match goal difference ($FTHG - FTAG$) across 9524 completed fixtures.

---

## 1. Feature Catalog & Names
Total count: **97 features**.

### Feature Groups
1. **Rolling Averages (All Venues, L5 & L10):** 42 features (`home_roll_*`, `away_roll_*`, `diff_roll_*` across 7 metrics: `pts`, `gf`, `ga`, `shots`, `shots_against`, `sot`, `sot_against`).
2. **Venue-Restricted Rolling Averages (L5 Home / Away):** 21 features (`home_venue_roll_*_5`, `away_venue_roll_*_5`, `diff_venue_roll_*_5` across 7 metrics).
3. **Exponentially Weighted Form (Half-Life 5 & 10):** 18 features (`home_ewm_*`, `away_ewm_*`, `diff_ewm_*` across 3 metrics: `pts`, `gf`, `ga`).
4. **Rest Schedule & Congestion:** 6 features (`home_rest_days`, `away_rest_days`, `diff_rest_days` capped at 14; plus flags `*_gt_14`).
5. **Cold-Start Counter:** 3 features (`home_n_prior_matches`, `away_n_prior_matches`, `diff_n_prior_matches`).
6. **Promotion Indicator:** 3 features (`home_is_promoted`, `away_is_promoted`, `diff_is_promoted`).
7. **Matchweek Progression:** 4 features (`home_matchweek`, `away_matchweek`, `diff_matchweek`, `matchweek`).

### Complete Ordered Feature List
| # | Feature Name | Category | Window / Half-life |
|---|---|---|---|
| 1 | `home_roll_pts_5` | Overall Rolling | 5 matches |
| 2 | `away_roll_pts_5` | Overall Rolling | 5 matches |
| 3 | `diff_roll_pts_5` | Overall Rolling | 5 matches |
| 4 | `home_roll_gf_5` | Overall Rolling | 5 matches |
| 5 | `away_roll_gf_5` | Overall Rolling | 5 matches |
| 6 | `diff_roll_gf_5` | Overall Rolling | 5 matches |
| 7 | `home_roll_ga_5` | Overall Rolling | 5 matches |
| 8 | `away_roll_ga_5` | Overall Rolling | 5 matches |
| 9 | `diff_roll_ga_5` | Overall Rolling | 5 matches |
| 10 | `home_roll_shots_5` | Overall Rolling | 5 matches |
| 11 | `away_roll_shots_5` | Overall Rolling | 5 matches |
| 12 | `diff_roll_shots_5` | Overall Rolling | 5 matches |
| 13 | `home_roll_shots_against_5` | Overall Rolling | 5 matches |
| 14 | `away_roll_shots_against_5` | Overall Rolling | 5 matches |
| 15 | `diff_roll_shots_against_5` | Overall Rolling | 5 matches |
| 16 | `home_roll_sot_5` | Overall Rolling | 5 matches |
| 17 | `away_roll_sot_5` | Overall Rolling | 5 matches |
| 18 | `diff_roll_sot_5` | Overall Rolling | 5 matches |
| 19 | `home_roll_sot_against_5` | Overall Rolling | 5 matches |
| 20 | `away_roll_sot_against_5` | Overall Rolling | 5 matches |
| 21 | `diff_roll_sot_against_5` | Overall Rolling | 5 matches |
| 22 | `home_roll_pts_10` | Overall Rolling | 10 matches |
| 23 | `away_roll_pts_10` | Overall Rolling | 10 matches |
| 24 | `diff_roll_pts_10` | Overall Rolling | 10 matches |
| 25 | `home_roll_gf_10` | Overall Rolling | 10 matches |
| 26 | `away_roll_gf_10` | Overall Rolling | 10 matches |
| 27 | `diff_roll_gf_10` | Overall Rolling | 10 matches |
| 28 | `home_roll_ga_10` | Overall Rolling | 10 matches |
| 29 | `away_roll_ga_10` | Overall Rolling | 10 matches |
| 30 | `diff_roll_ga_10` | Overall Rolling | 10 matches |
| 31 | `home_roll_shots_10` | Overall Rolling | 10 matches |
| 32 | `away_roll_shots_10` | Overall Rolling | 10 matches |
| 33 | `diff_roll_shots_10` | Overall Rolling | 10 matches |
| 34 | `home_roll_shots_against_10` | Overall Rolling | 10 matches |
| 35 | `away_roll_shots_against_10` | Overall Rolling | 10 matches |
| 36 | `diff_roll_shots_against_10` | Overall Rolling | 10 matches |
| 37 | `home_roll_sot_10` | Overall Rolling | 10 matches |
| 38 | `away_roll_sot_10` | Overall Rolling | 10 matches |
| 39 | `diff_roll_sot_10` | Overall Rolling | 10 matches |
| 40 | `home_roll_sot_against_10` | Overall Rolling | 10 matches |
| 41 | `away_roll_sot_against_10` | Overall Rolling | 10 matches |
| 42 | `diff_roll_sot_against_10` | Overall Rolling | 10 matches |
| 43 | `home_venue_roll_pts_5` | Venue Rolling | 5 (Home/Away venue) |
| 44 | `away_venue_roll_pts_5` | Venue Rolling | 5 (Home/Away venue) |
| 45 | `diff_venue_roll_pts_5` | Venue Rolling | 5 (Home/Away venue) |
| 46 | `home_venue_roll_gf_5` | Venue Rolling | 5 (Home/Away venue) |
| 47 | `away_venue_roll_gf_5` | Venue Rolling | 5 (Home/Away venue) |
| 48 | `diff_venue_roll_gf_5` | Venue Rolling | 5 (Home/Away venue) |
| 49 | `home_venue_roll_ga_5` | Venue Rolling | 5 (Home/Away venue) |
| 50 | `away_venue_roll_ga_5` | Venue Rolling | 5 (Home/Away venue) |
| 51 | `diff_venue_roll_ga_5` | Venue Rolling | 5 (Home/Away venue) |
| 52 | `home_venue_roll_shots_5` | Venue Rolling | 5 (Home/Away venue) |
| 53 | `away_venue_roll_shots_5` | Venue Rolling | 5 (Home/Away venue) |
| 54 | `diff_venue_roll_shots_5` | Venue Rolling | 5 (Home/Away venue) |
| 55 | `home_venue_roll_shots_against_5` | Venue Rolling | 5 (Home/Away venue) |
| 56 | `away_venue_roll_shots_against_5` | Venue Rolling | 5 (Home/Away venue) |
| 57 | `diff_venue_roll_shots_against_5` | Venue Rolling | 5 (Home/Away venue) |
| 58 | `home_venue_roll_sot_5` | Venue Rolling | 5 (Home/Away venue) |
| 59 | `away_venue_roll_sot_5` | Venue Rolling | 5 (Home/Away venue) |
| 60 | `diff_venue_roll_sot_5` | Venue Rolling | 5 (Home/Away venue) |
| 61 | `home_venue_roll_sot_against_5` | Venue Rolling | 5 (Home/Away venue) |
| 62 | `away_venue_roll_sot_against_5` | Venue Rolling | 5 (Home/Away venue) |
| 63 | `diff_venue_roll_sot_against_5` | Venue Rolling | 5 (Home/Away venue) |
| 64 | `home_ewm_pts_5` | Exponential Weighted | Half-life 5 |
| 65 | `away_ewm_pts_5` | Exponential Weighted | Half-life 5 |
| 66 | `diff_ewm_pts_5` | Exponential Weighted | Half-life 5 |
| 67 | `home_ewm_gf_5` | Exponential Weighted | Half-life 5 |
| 68 | `away_ewm_gf_5` | Exponential Weighted | Half-life 5 |
| 69 | `diff_ewm_gf_5` | Exponential Weighted | Half-life 5 |
| 70 | `home_ewm_ga_5` | Exponential Weighted | Half-life 5 |
| 71 | `away_ewm_ga_5` | Exponential Weighted | Half-life 5 |
| 72 | `diff_ewm_ga_5` | Exponential Weighted | Half-life 5 |
| 73 | `home_ewm_pts_10` | Exponential Weighted | Half-life 10 |
| 74 | `away_ewm_pts_10` | Exponential Weighted | Half-life 10 |
| 75 | `diff_ewm_pts_10` | Exponential Weighted | Half-life 10 |
| 76 | `home_ewm_gf_10` | Exponential Weighted | Half-life 10 |
| 77 | `away_ewm_gf_10` | Exponential Weighted | Half-life 10 |
| 78 | `diff_ewm_gf_10` | Exponential Weighted | Half-life 10 |
| 79 | `home_ewm_ga_10` | Exponential Weighted | Half-life 10 |
| 80 | `away_ewm_ga_10` | Exponential Weighted | Half-life 10 |
| 81 | `diff_ewm_ga_10` | Exponential Weighted | Half-life 10 |
| 82 | `home_rest_days` | Rest Schedule | Days / Flag (>14d) |
| 83 | `away_rest_days` | Rest Schedule | Days / Flag (>14d) |
| 84 | `diff_rest_days` | Rest Schedule | Days / Flag (>14d) |
| 85 | `home_rest_days_gt_14` | Rest Schedule | Days / Flag (>14d) |
| 86 | `away_rest_days_gt_14` | Rest Schedule | Days / Flag (>14d) |
| 87 | `diff_rest_days_gt_14` | Rest Schedule | Days / Flag (>14d) |
| 88 | `home_n_prior_matches` | Cold Start | Cumulative prior matches |
| 89 | `away_n_prior_matches` | Cold Start | Cumulative prior matches |
| 90 | `diff_n_prior_matches` | Cold Start | Cumulative prior matches |
| 91 | `home_is_promoted` | Promotion Status | Previous season presence |
| 92 | `away_is_promoted` | Promotion Status | Previous season presence |
| 93 | `diff_is_promoted` | Promotion Status | Previous season presence |
| 94 | `home_matchweek` | Matchweek | In-season match count |
| 95 | `away_matchweek` | Matchweek | In-season match count |
| 96 | `diff_matchweek` | Matchweek | In-season match count |
| 97 | `matchweek` | Matchweek | In-season match count |

---

## 2. Correlation Analysis: 10-Match Rolling Points vs Match Goal Difference
Correlation between `diff_roll_pts_10` (Home minus Away rolling points per game over the last 10 matches) and actual match outcome goal difference ($FTHG - FTAG$):

- **Overall Correlation (All Seasons):** **+0.3528** ($N = 9524$ matches)

| Season | Correlation with (FTHG - FTAG) | Valid Matches (N) |
|---|---|---|
| 2000/01 | 0.2874 | 279 |
| 2001/02 | 0.3041 | 351 |
| 2002/03 | 0.3415 | 361 |
| 2003/04 | 0.2582 | 361 |
| 2004/05 | 0.3159 | 361 |
| 2005/06 | 0.3499 | 370 |
| 2006/07 | 0.3052 | 351 |
| 2007/08 | 0.4250 | 380 |
| 2008/09 | 0.3618 | 360 |
| 2009/10 | 0.4832 | 370 |
| 2010/11 | 0.2740 | 370 |
| 2011/12 | 0.3823 | 360 |
| 2012/13 | 0.3063 | 380 |
| 2013/14 | 0.3840 | 370 |
| 2014/15 | 0.3264 | 380 |
| 2015/16 | 0.2519 | 370 |
| 2016/17 | 0.3996 | 380 |
| 2017/18 | 0.4185 | 360 |
| 2018/19 | 0.4616 | 380 |
| 2019/20 | 0.3498 | 380 |
| 2020/21 | 0.3238 | 380 |
| 2021/22 | 0.4242 | 370 |
| 2022/23 | 0.3149 | 370 |
| 2023/24 | 0.3938 | 370 |
| 2024/25 | 0.3533 | 380 |
| 2025/26 | 0.2630 | 380 |

---

## 3. Stored Feature Sample: First 5 Matches of Season 2013/14
Inspection of stored pre-match feature vectors for opening fixtures of 2013/14:

| Feature | EPL_1314_20130817_Arsenal_AstonVilla | EPL_1314_20130817_Liverpool_Stoke | EPL_1314_20130817_Norwich_Everton | EPL_1314_20130817_Sunderland_Fulham | EPL_1314_20130817_Swansea_ManUnited |
|---|---|---|---|---|---|
| `HomeTeam` | Arsenal | Liverpool | Norwich | Sunderland | Swansea |
| `AwayTeam` | Aston Villa | Stoke | Everton | Fulham | Man United |
| `home_roll_pts_10` | 2.60 | 1.90 | 1.20 | 0.90 | 0.60 |
| `away_roll_pts_10` | 1.70 | 0.90 | 1.80 | 1 | 1.80 |
| `diff_roll_pts_10` | 0.90 | 1.00 | -0.60 | -0.10 | -1.20 |
| `home_roll_gf_10` | 1.90 | 1.80 | 1.40 | 1 | 0.80 |
| `away_roll_gf_10` | 2.10 | 0.80 | 1.10 | 1.10 | 1.80 |
| `home_venue_roll_pts_5` | 2.20 | 1.80 | 1.60 | 1.20 | 0.40 |
| `away_venue_roll_pts_5` | 2 | 1 | 0.60 | 1.40 | 1.80 |
| `home_ewm_pts_10` | 2.17 | 1.78 | 1.22 | 0.98 | 1.05 |
| `away_ewm_pts_10` | 1.22 | 1.01 | 1.63 | 1.09 | 2.16 |
| `home_rest_days` | 14 | 14 | 14 | 14 | 14 |
| `away_rest_days` | 14 | 14 | 14 | 14 | 14 |
| `home_n_prior_matches` | 494 | 494 | 114 | 380 | 76 |
| `away_n_prior_matches` | 494 | 190 | 494 | 456 | 494 |
| `home_is_promoted` | 0 | 0 | 0 | 0 | 0 |
| `away_is_promoted` | 0 | 0 | 0 | 0 | 0 |
| `matchweek` | 1 | 1 | 1 | 1 | 1 |

---

## 4. Missingness & Cold-Start Analysis (NaN % per Feature Group per Season)
Missingness is left explicit without imputation to prevent cross-split leakage before model fitting.

| Season | L5 Form NaN % | L10 Form NaN % | Venue L5 NaN % | Rest Days NaN % | Promoted NaN % |
|---|---|---|---|---|---|
| 2000/01 | 13.24% | 26.41% | 26.41% | 2.63% | 100.00% |
| 2001/02 | 2.63% | 5.17% | 5.18% | 0.53% | 0.00% |
| 2002/03 | 1.75% | 3.42% | 3.51% | 0.35% | 0.00% |
| 2003/04 | 1.67% | 3.42% | 3.42% | 0.35% | 0.00% |
| 2004/05 | 1.67% | 3.42% | 3.42% | 0.26% | 0.00% |
| 2005/06 | 0.88% | 1.75% | 1.76% | 0.17% | 0.00% |
| 2006/07 | 2.54% | 5.18% | 5.18% | 0.53% | 0.00% |
| 2007/08 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 2008/09 | 1.76% | 3.51% | 3.51% | 0.35% | 0.00% |
| 2009/10 | 0.88% | 1.76% | 1.76% | 0.17% | 0.00% |
| 2010/11 | 0.88% | 1.75% | 1.76% | 0.17% | 0.00% |
| 2011/12 | 1.76% | 3.51% | 3.51% | 0.35% | 0.00% |
| 2012/13 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 2013/14 | 0.88% | 1.76% | 1.76% | 0.17% | 0.00% |
| 2014/15 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 2015/16 | 0.88% | 1.76% | 1.76% | 0.17% | 0.00% |
| 2016/17 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 2017/18 | 1.76% | 3.51% | 3.51% | 0.35% | 0.00% |
| 2018/19 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 2019/20 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 2020/21 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 2021/22 | 0.88% | 1.76% | 1.76% | 0.17% | 0.00% |
| 2022/23 | 0.88% | 1.76% | 1.76% | 0.17% | 0.00% |
| 2023/24 | 0.88% | 1.75% | 1.76% | 0.17% | 0.00% |
| 2024/25 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 2025/26 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

### Key Missingness Findings
- **2000/01 (Inaugural Season):** All rolling windows start cold (NaN) until matches 5 and 10 are reached. `is_promoted` is 100% NaN because no prior season exists in the dataset.
- **Promoted Teams in Subsequent Seasons:** Teams entering the EPL for the first time in dataset history (e.g., Cardiff 2013/14, Reading 2006/07) start with `n_prior_matches = 0` and display NaNs in rolling metrics for their first 5-10 fixtures.
- **Established Teams:** Across-season rolling carries forward historical form, ensuring zero NaNs for returning clubs.