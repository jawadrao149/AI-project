# Feature Engineering Report

## Executive Summary
- **Total Features:** 100 features engineered across rolling form, venue-specific splits, exponential decay weighting, rest schedule, cold-start indicators, stale-history resets, promotion status, and matchweek progression.
- **Temporal Rule:** Strict pre-match availability ($Date < D$) enforced with zero leakage.
- **Stale History Reset Rule (200-day gap):** Discards historical matches prior to any >200-day gap from form calculations. Form metrics remain NaN until sufficient post-gap matches exist.
- **Overall Predictive Signal:** The primary form feature (`diff_roll_pts_10`) achieves an overall Pearson correlation of **+0.3468** with match goal difference ($FTHG - FTAG$) across 9068 completed fixtures.

---

## 1. Feature Catalog & Names
Total count: **100 features**.

### Feature Groups
1. **Rolling Averages (All Venues, L5 & L10):** 42 features (`home_roll_*`, `away_roll_*`, `diff_roll_*` across 7 metrics: `pts`, `gf`, `ga`, `shots`, `shots_against`, `sot`, `sot_against`).
2. **Venue-Restricted Rolling Averages (L5 Home / Away):** 21 features (`home_venue_roll_*_5`, `away_venue_roll_*_5`, `diff_venue_roll_*_5` across 7 metrics).
3. **Exponentially Weighted Form (Half-Life 5 & 10):** 18 features (`home_ewm_*`, `away_ewm_*`, `diff_ewm_*` across 3 metrics: `pts`, `gf`, `ga`).
4. **Rest Schedule & Congestion:** 6 features (`home_rest_days`, `away_rest_days`, `diff_rest_days` capped at 14; plus flags `*_gt_14`).
5. **Cold-Start & Reset Counters:** 6 features (`home_n_prior_matches`, `away_n_prior_matches`, `diff_n_prior_matches`, `home_matches_since_reset`, `away_matches_since_reset`, `diff_matches_since_reset`).
6. **Promotion Indicator:** 3 features (`home_is_promoted`, `away_is_promoted`, `diff_is_promoted`).
7. **Matchweek Progression:** 4 features (`home_matchweek`, `away_matchweek`, `diff_matchweek`, `matchweek`).

### Complete Ordered Feature List
| # | Feature Name | Category | Window / Half-life |
|---|---|---|---|
| 1 | `home_roll_pts_5` | Overall Rolling | 5 matches (post-gap) |
| 2 | `away_roll_pts_5` | Overall Rolling | 5 matches (post-gap) |
| 3 | `diff_roll_pts_5` | Overall Rolling | 5 matches (post-gap) |
| 4 | `home_roll_gf_5` | Overall Rolling | 5 matches (post-gap) |
| 5 | `away_roll_gf_5` | Overall Rolling | 5 matches (post-gap) |
| 6 | `diff_roll_gf_5` | Overall Rolling | 5 matches (post-gap) |
| 7 | `home_roll_ga_5` | Overall Rolling | 5 matches (post-gap) |
| 8 | `away_roll_ga_5` | Overall Rolling | 5 matches (post-gap) |
| 9 | `diff_roll_ga_5` | Overall Rolling | 5 matches (post-gap) |
| 10 | `home_roll_shots_5` | Overall Rolling | 5 matches (post-gap) |
| 11 | `away_roll_shots_5` | Overall Rolling | 5 matches (post-gap) |
| 12 | `diff_roll_shots_5` | Overall Rolling | 5 matches (post-gap) |
| 13 | `home_roll_shots_against_5` | Overall Rolling | 5 matches (post-gap) |
| 14 | `away_roll_shots_against_5` | Overall Rolling | 5 matches (post-gap) |
| 15 | `diff_roll_shots_against_5` | Overall Rolling | 5 matches (post-gap) |
| 16 | `home_roll_sot_5` | Overall Rolling | 5 matches (post-gap) |
| 17 | `away_roll_sot_5` | Overall Rolling | 5 matches (post-gap) |
| 18 | `diff_roll_sot_5` | Overall Rolling | 5 matches (post-gap) |
| 19 | `home_roll_sot_against_5` | Overall Rolling | 5 matches (post-gap) |
| 20 | `away_roll_sot_against_5` | Overall Rolling | 5 matches (post-gap) |
| 21 | `diff_roll_sot_against_5` | Overall Rolling | 5 matches (post-gap) |
| 22 | `home_roll_pts_10` | Overall Rolling | 10 matches (post-gap) |
| 23 | `away_roll_pts_10` | Overall Rolling | 10 matches (post-gap) |
| 24 | `diff_roll_pts_10` | Overall Rolling | 10 matches (post-gap) |
| 25 | `home_roll_gf_10` | Overall Rolling | 10 matches (post-gap) |
| 26 | `away_roll_gf_10` | Overall Rolling | 10 matches (post-gap) |
| 27 | `diff_roll_gf_10` | Overall Rolling | 10 matches (post-gap) |
| 28 | `home_roll_ga_10` | Overall Rolling | 10 matches (post-gap) |
| 29 | `away_roll_ga_10` | Overall Rolling | 10 matches (post-gap) |
| 30 | `diff_roll_ga_10` | Overall Rolling | 10 matches (post-gap) |
| 31 | `home_roll_shots_10` | Overall Rolling | 10 matches (post-gap) |
| 32 | `away_roll_shots_10` | Overall Rolling | 10 matches (post-gap) |
| 33 | `diff_roll_shots_10` | Overall Rolling | 10 matches (post-gap) |
| 34 | `home_roll_shots_against_10` | Overall Rolling | 10 matches (post-gap) |
| 35 | `away_roll_shots_against_10` | Overall Rolling | 10 matches (post-gap) |
| 36 | `diff_roll_shots_against_10` | Overall Rolling | 10 matches (post-gap) |
| 37 | `home_roll_sot_10` | Overall Rolling | 10 matches (post-gap) |
| 38 | `away_roll_sot_10` | Overall Rolling | 10 matches (post-gap) |
| 39 | `diff_roll_sot_10` | Overall Rolling | 10 matches (post-gap) |
| 40 | `home_roll_sot_against_10` | Overall Rolling | 10 matches (post-gap) |
| 41 | `away_roll_sot_against_10` | Overall Rolling | 10 matches (post-gap) |
| 42 | `diff_roll_sot_against_10` | Overall Rolling | 10 matches (post-gap) |
| 43 | `home_venue_roll_pts_5` | Venue Rolling | 5 (Home/Away venue, post-gap only) |
| 44 | `away_venue_roll_pts_5` | Venue Rolling | 5 (Home/Away venue, post-gap only) |
| 45 | `diff_venue_roll_pts_5` | Venue Rolling | 5 (Home/Away venue, post-gap only) |
| 46 | `home_venue_roll_gf_5` | Venue Rolling | 5 (Home/Away venue, post-gap only) |
| 47 | `away_venue_roll_gf_5` | Venue Rolling | 5 (Home/Away venue, post-gap only) |
| 48 | `diff_venue_roll_gf_5` | Venue Rolling | 5 (Home/Away venue, post-gap only) |
| 49 | `home_venue_roll_ga_5` | Venue Rolling | 5 (Home/Away venue, post-gap only) |
| 50 | `away_venue_roll_ga_5` | Venue Rolling | 5 (Home/Away venue, post-gap only) |
| 51 | `diff_venue_roll_ga_5` | Venue Rolling | 5 (Home/Away venue, post-gap only) |
| 52 | `home_venue_roll_shots_5` | Venue Rolling | 5 (Home/Away venue, post-gap only) |
| 53 | `away_venue_roll_shots_5` | Venue Rolling | 5 (Home/Away venue, post-gap only) |
| 54 | `diff_venue_roll_shots_5` | Venue Rolling | 5 (Home/Away venue, post-gap only) |
| 55 | `home_venue_roll_shots_against_5` | Venue Rolling | 5 (Home/Away venue, post-gap only) |
| 56 | `away_venue_roll_shots_against_5` | Venue Rolling | 5 (Home/Away venue, post-gap only) |
| 57 | `diff_venue_roll_shots_against_5` | Venue Rolling | 5 (Home/Away venue, post-gap only) |
| 58 | `home_venue_roll_sot_5` | Venue Rolling | 5 (Home/Away venue, post-gap only) |
| 59 | `away_venue_roll_sot_5` | Venue Rolling | 5 (Home/Away venue, post-gap only) |
| 60 | `diff_venue_roll_sot_5` | Venue Rolling | 5 (Home/Away venue, post-gap only) |
| 61 | `home_venue_roll_sot_against_5` | Venue Rolling | 5 (Home/Away venue, post-gap only) |
| 62 | `away_venue_roll_sot_against_5` | Venue Rolling | 5 (Home/Away venue, post-gap only) |
| 63 | `diff_venue_roll_sot_against_5` | Venue Rolling | 5 (Home/Away venue, post-gap only) |
| 64 | `home_ewm_pts_5` | Exponential Weighted | Half-life 5 (post-gap) |
| 65 | `away_ewm_pts_5` | Exponential Weighted | Half-life 5 (post-gap) |
| 66 | `diff_ewm_pts_5` | Exponential Weighted | Half-life 5 (post-gap) |
| 67 | `home_ewm_gf_5` | Exponential Weighted | Half-life 5 (post-gap) |
| 68 | `away_ewm_gf_5` | Exponential Weighted | Half-life 5 (post-gap) |
| 69 | `diff_ewm_gf_5` | Exponential Weighted | Half-life 5 (post-gap) |
| 70 | `home_ewm_ga_5` | Exponential Weighted | Half-life 5 (post-gap) |
| 71 | `away_ewm_ga_5` | Exponential Weighted | Half-life 5 (post-gap) |
| 72 | `diff_ewm_ga_5` | Exponential Weighted | Half-life 5 (post-gap) |
| 73 | `home_ewm_pts_10` | Exponential Weighted | Half-life 10 (post-gap) |
| 74 | `away_ewm_pts_10` | Exponential Weighted | Half-life 10 (post-gap) |
| 75 | `diff_ewm_pts_10` | Exponential Weighted | Half-life 10 (post-gap) |
| 76 | `home_ewm_gf_10` | Exponential Weighted | Half-life 10 (post-gap) |
| 77 | `away_ewm_gf_10` | Exponential Weighted | Half-life 10 (post-gap) |
| 78 | `diff_ewm_gf_10` | Exponential Weighted | Half-life 10 (post-gap) |
| 79 | `home_ewm_ga_10` | Exponential Weighted | Half-life 10 (post-gap) |
| 80 | `away_ewm_ga_10` | Exponential Weighted | Half-life 10 (post-gap) |
| 81 | `diff_ewm_ga_10` | Exponential Weighted | Half-life 10 (post-gap) |
| 82 | `home_rest_days` | Rest Schedule | Days / Flag (>14d) |
| 83 | `away_rest_days` | Rest Schedule | Days / Flag (>14d) |
| 84 | `diff_rest_days` | Rest Schedule | Days / Flag (>14d) |
| 85 | `home_rest_days_gt_14` | Rest Schedule | Days / Flag (>14d) |
| 86 | `away_rest_days_gt_14` | Rest Schedule | Days / Flag (>14d) |
| 87 | `diff_rest_days_gt_14` | Rest Schedule | Days / Flag (>14d) |
| 88 | `home_n_prior_matches` | Cold Start | Cumulative prior matches in dataset |
| 89 | `away_n_prior_matches` | Cold Start | Cumulative prior matches in dataset |
| 90 | `diff_n_prior_matches` | Cold Start | Cumulative prior matches in dataset |
| 91 | `home_matches_since_reset` | Post-Gap Reset Counter | Matches since last >200d gap |
| 92 | `away_matches_since_reset` | Post-Gap Reset Counter | Matches since last >200d gap |
| 93 | `diff_matches_since_reset` | Post-Gap Reset Counter | Matches since last >200d gap |
| 94 | `home_is_promoted` | Promotion Status | Previous season presence |
| 95 | `away_is_promoted` | Promotion Status | Previous season presence |
| 96 | `diff_is_promoted` | Promotion Status | Previous season presence |
| 97 | `home_matchweek` | Matchweek | In-season match count |
| 98 | `away_matchweek` | Matchweek | In-season match count |
| 99 | `diff_matchweek` | Matchweek | In-season match count |
| 100 | `matchweek` | Matchweek | In-season match count |

---

## 2. Stale History Reset Analysis (200-Day Rule)
When a club re-enters the Premier League after a hiatus (>200 days since previous match in dataset), all pre-hiatus match records are discarded for rolling and exponentially weighted form features. Total post-gap return instances across dataset: **49**.

| Season | Returning Teams (Gap in Days) | Post-Gap Return Fixtures | Team-Matches Operating with Truncated History |
|---|---|---|---|
| 2000/01 | None | 0 | 0 |
| 2001/02 | None | 0 | 0 |
| 2002/03 | Man City (455d) | 1 | 38 |
| 2003/04 | Leicester (462d) | 1 | 76 |
| 2004/05 | West Brom (461d) | 1 | 76 |
| 2005/06 | Sunderland (825d), West Ham (825d) | 2 | 152 |
| 2006/07 | None | 0 | 76 |
| 2007/08 | Derby (1918d), Sunderland (461d), Birmingham (462d) | 3 | 190 |
| 2008/09 | West Brom (832d) | 1 | 152 |
| 2009/10 | Wolves (1918d), Birmingham (462d) | 2 | 190 |
| 2010/11 | West Brom (447d), Newcastle (449d) | 2 | 266 |
| 2011/12 | Norwich (2281d) | 1 | 228 |
| 2012/13 | Reading (1560d), West Ham (454d), Southampton (2653d) | 3 | 304 |
| 2013/14 | Hull (1197d), Crystal Palace (3017d) | 2 | 342 |
| 2014/15 | Leicester (3745d), QPR (454d), Burnley (1562d) | 3 | 418 |
| 2015/16 | Watford (3009d), Norwich (454d) | 2 | 380 |
| 2016/17 | Burnley (447d), Hull (447d), Middlesbrough (2638d) | 3 | 418 |
| 2017/18 | Newcastle (455d) | 1 | 342 |
| 2018/19 | Cardiff (1553d), Fulham (1553d), Wolves (2281d) | 3 | 418 |
| 2019/20 | Norwich (1181d), Sheffield United (4472d), Aston Villa (1182d) | 3 | 456 |
| 2020/21 | Fulham (489d), Leeds (5964d), West Brom (854d) | 3 | 494 |
| 2021/22 | Norwich (384d), Watford (384d) | 2 | 456 |
| 2022/23 | Bournemouth (741d), Fulham (440d) | 2 | 418 |
| 2023/24 | Burnley (446d), Sheffield United (811d) | 2 | 380 |
| 2024/25 | Ipswich (8134d), Southampton (447d), Leicester (449d) | 3 | 418 |
| 2025/26 | Sunderland (3009d), Burnley (454d), Leeds (813d) | 3 | 418 |
| **Total** | **49 returning clubs** | **49** | **7106** |

---

## 3. Correlation Analysis: 10-Match Rolling Points vs Match Goal Difference
Correlation between `diff_roll_pts_10` (Home minus Away rolling points per game over the last 10 matches) and actual match outcome goal difference ($FTHG - FTAG$):

- **Overall Correlation (All Seasons):** **+0.3468** ($N = 9068$ matches)

| Season | Correlation with (FTHG - FTAG) | Valid Matches (N) |
|---|---|---|
| 2000/01 | 0.2874 | 279 |
| 2001/02 | 0.3041 | 351 |
| 2002/03 | 0.3328 | 351 |
| 2003/04 | 0.2555 | 352 |
| 2004/05 | 0.3161 | 353 |
| 2005/06 | 0.3463 | 352 |
| 2006/07 | 0.3052 | 351 |
| 2007/08 | 0.4029 | 352 |
| 2008/09 | 0.3654 | 351 |
| 2009/10 | 0.4987 | 351 |
| 2010/11 | 0.2821 | 352 |
| 2011/12 | 0.3809 | 351 |
| 2012/13 | 0.2901 | 351 |
| 2013/14 | 0.3732 | 351 |
| 2014/15 | 0.3140 | 351 |
| 2015/16 | 0.2517 | 352 |
| 2016/17 | 0.4143 | 351 |
| 2017/18 | 0.4170 | 352 |
| 2018/19 | 0.4373 | 351 |
| 2019/20 | 0.3635 | 351 |
| 2020/21 | 0.3313 | 352 |
| 2021/22 | 0.3941 | 351 |
| 2022/23 | 0.3071 | 353 |
| 2023/24 | 0.3703 | 351 |
| 2024/25 | 0.3284 | 353 |
| 2025/26 | 0.2536 | 352 |

---

## 4. Stored Feature Sample: First 5 Matches of Season 2013/14
Inspection of stored pre-match feature vectors for opening fixtures of 2013/14:

| Feature | EPL_1314_20130817_Arsenal_AstonVilla | EPL_1314_20130817_Liverpool_Stoke | EPL_1314_20130817_Norwich_Everton | EPL_1314_20130817_Sunderland_Fulham | EPL_1314_20130817_Swansea_ManUnited |
|---|---|---|---|---|---|
| `HomeTeam` | Arsenal | Liverpool | Norwich | Sunderland | Swansea |
| `AwayTeam` | Aston Villa | Stoke | Everton | Fulham | Man United |
| `home_roll_pts_10` | 2.60 | 1.90 | 1.20 | 0.90 | 0.60 |
| `away_roll_pts_10` | 1.70 | 0.90 | 1.80 | 1 | 1.80 |
| `diff_roll_pts_10` | 0.90 | 1.00 | -0.60 | -0.10 | -1.20 |
| `home_venue_roll_pts_5` | 2.20 | 1.80 | 1.60 | 1.20 | 0.40 |
| `away_venue_roll_pts_5` | 2 | 1 | 0.60 | 1.40 | 1.80 |
| `home_ewm_pts_10` | 2.17 | 1.78 | 1.22 | 0.98 | 1.05 |
| `away_ewm_pts_10` | 1.22 | 1.01 | 1.63 | 1.09 | 2.16 |
| `home_rest_days` | 14 | 14 | 14 | 14 | 14 |
| `away_rest_days` | 14 | 14 | 14 | 14 | 14 |
| `home_n_prior_matches` | 494 | 494 | 114 | 380 | 76 |
| `away_n_prior_matches` | 494 | 190 | 494 | 456 | 494 |
| `home_matches_since_reset` | 494 | 494 | 76 | 228 | 76 |
| `away_matches_since_reset` | 494 | 190 | 494 | 456 | 494 |
| `home_is_promoted` | 0 | 0 | 0 | 0 | 0 |
| `away_is_promoted` | 0 | 0 | 0 | 0 | 0 |
| `matchweek` | 1 | 1 | 1 | 1 | 1 |

---

## 5. Missingness & Cold-Start Analysis (NaN % per Feature Group per Season)
Missingness is left explicit without imputation to prevent cross-split leakage before model fitting.

| Season | L5 Form NaN % | L10 Form NaN % | Venue L5 NaN % | Rest Days NaN % | Promoted NaN % |
|---|---|---|---|---|---|
| 2000/01 | 13.24% | 26.41% | 26.41% | 2.63% | 100.00% |
| 2001/02 | 2.63% | 5.17% | 5.18% | 0.53% | 0.00% |
| 2002/03 | 2.63% | 5.17% | 5.26% | 0.35% | 0.00% |
| 2003/04 | 2.54% | 5.09% | 5.09% | 0.35% | 0.00% |
| 2004/05 | 2.54% | 5.00% | 5.00% | 0.26% | 0.00% |
| 2005/06 | 2.54% | 5.09% | 5.09% | 0.17% | 0.00% |
| 2006/07 | 2.54% | 5.18% | 5.18% | 0.53% | 0.00% |
| 2007/08 | 2.46% | 5.09% | 5.09% | 0.00% | 0.00% |
| 2008/09 | 2.63% | 5.18% | 5.18% | 0.35% | 0.00% |
| 2009/10 | 2.63% | 5.18% | 5.18% | 0.17% | 0.00% |
| 2010/11 | 2.54% | 5.09% | 5.09% | 0.17% | 0.00% |
| 2011/12 | 2.63% | 5.18% | 5.18% | 0.35% | 0.00% |
| 2012/13 | 2.63% | 5.17% | 5.18% | 0.00% | 0.00% |
| 2013/14 | 2.54% | 5.18% | 5.18% | 0.17% | 0.00% |
| 2014/15 | 2.63% | 5.18% | 5.18% | 0.00% | 0.00% |
| 2015/16 | 2.54% | 5.09% | 5.09% | 0.17% | 0.00% |
| 2016/17 | 2.54% | 5.17% | 5.18% | 0.00% | 0.00% |
| 2017/18 | 2.54% | 5.09% | 5.09% | 0.35% | 0.00% |
| 2018/19 | 2.63% | 5.18% | 5.18% | 0.00% | 0.00% |
| 2019/20 | 2.63% | 5.18% | 5.18% | 0.00% | 0.00% |
| 2020/21 | 2.54% | 5.09% | 5.09% | 0.00% | 0.00% |
| 2021/22 | 2.54% | 5.18% | 5.18% | 0.17% | 0.00% |
| 2022/23 | 2.63% | 5.00% | 5.00% | 0.17% | 0.00% |
| 2023/24 | 2.63% | 5.17% | 5.18% | 0.17% | 0.00% |
| 2024/25 | 2.54% | 5.00% | 5.00% | 0.00% | 0.00% |
| 2025/26 | 2.54% | 5.09% | 5.09% | 0.00% | 0.00% |

### Key Missingness & Reset Findings
- **2000/01 (Inaugural Season):** All rolling windows start cold (NaN) until matches 5 and 10 are reached. `is_promoted` is 100% NaN because no prior season exists in the dataset.
- **Hiatus Resets:** Returning teams (e.g. Hull in 2013/14 returning after 2009/10, Crystal Palace in 2013/14 returning after 2004/05) have their pre-hiatus matches discarded; their `matches_since_reset = 0` and rolling form is NaN in opening fixtures.
- **Active History Isolation:** A team absent for multiple seasons begins its form metrics fresh, preventing stale historical performance from contaminating modern predictive features.