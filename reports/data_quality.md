# Data Quality & Ingestion Report: English Premier League (2000/01 – 2025/26)

**Project:** English Premier League Match Outcome Prediction (Win / Draw / Loss)  
**Deliverable:** Phase 1 Pipeline Quality & Data Source Verification  
**Source Data:** `football-data.co.uk` (League Code: `E0`)  
**Processed Dataset:** `data/interim/matches.parquet`  

---

## 1. Executive Summary

This report documents the ingestion, data cleaning, and validation of 26 complete English Premier League seasons from **2000/01** through **2025/26** inclusive. In accordance with requirements, the current incomplete season (2026/27) is excluded.

* **Total Matches Ingested:** 9,880
* **Total Seasons Ingested:** 26 (exactly 380 matches per season)
* **Total Columns in Interim Table:** 195 (12 core metadata/match statistics + 183 bookmaker odds/market columns)
* **All Core Match Fields Null Count:** 0 (100% complete across all 9,880 rows)
* **Validation Tests:** 8/8 pytest checks passed (`test_total_matches_and_seasons`, `test_each_season_has_380_matches`, `test_no_duplicate_fixtures`, `test_ftr_agrees_with_goals`, `test_every_team_plays_38_matches_per_season`, `test_no_team_appears_under_two_different_names`, `test_core_columns_non_null`, `test_sorting_order`).

---

## 2. Match Counts per Season

Every Premier League season comprises 20 clubs playing each other twice (home and away), producing exactly $\frac{20 \times 19}{2} \times 2 = 380$ matches. All 26 ingested seasons satisfy this constraint:

| Season Code | Season Label | Raw Filename | Ingested Matches | Target Matches | Empty Rows Dropped | Status |
|:-----------:|:------------:|:------------:|:----------------:|:--------------:|:------------------:|:------:|
| `0001` | 2000/01 | `0001.csv` | 380 | 380 | 0 | Complete |
| `0102` | 2001/02 | `0102.csv` | 380 | 380 | 0 | Complete |
| `0203` | 2002/03 | `0203.csv` | 380 | 380 | 0 | Complete |
| `0304` | 2003/04 | `0304.csv` | 380 | 380 | 0 | Complete |
| `0405` | 2004/05 | `0405.csv` | 380 | 380 | 0 | Complete |
| `0506` | 2005/06 | `0506.csv` | 380 | 380 | 0 | Complete |
| `0607` | 2006/07 | `0607.csv` | 380 | 380 | 0 | Complete |
| `0708` | 2007/08 | `0708.csv` | 380 | 380 | 0 | Complete |
| `0809` | 2008/09 | `0809.csv` | 380 | 380 | 0 | Complete |
| `0910` | 2009/10 | `0910.csv` | 380 | 380 | 0 | Complete |
| `1011` | 2010/11 | `1011.csv` | 380 | 380 | 0 | Complete |
| `1112` | 2011/12 | `1112.csv` | 380 | 380 | 0 | Complete |
| `1213` | 2012/13 | `1213.csv` | 380 | 380 | 0 | Complete |
| `1314` | 2013/14 | `1314.csv` | 380 | 380 | 0 | Complete |
| `1415` | 2014/15 | `1415.csv` | 380 | 380 | 1 | Complete |
| `1516` | 2015/16 | `1516.csv` | 380 | 380 | 0 | Complete |
| `1617` | 2016/17 | `1617.csv` | 380 | 380 | 0 | Complete |
| `1718` | 2017/18 | `1718.csv` | 380 | 380 | 0 | Complete |
| `1819` | 2018/19 | `1819.csv` | 380 | 380 | 0 | Complete |
| `1920` | 2019/20 | `1920.csv` | 380 | 380 | 0 | Complete |
| `2021` | 2020/21 | `2021.csv` | 380 | 380 | 0 | Complete |
| `2122` | 2021/22 | `2122.csv` | 380 | 380 | 0 | Complete |
| `2223` | 2022/23 | `2223.csv` | 380 | 380 | 0 | Complete |
| `2324` | 2023/24 | `2324.csv` | 380 | 380 | 0 | Complete |
| `2425` | 2024/25 | `2425.csv` | 380 | 380 | 0 | Complete |
| `2526` | 2025/26 | `2526.csv` | 380 | 380 | 0 | Complete |
| **Total** | **26 Seasons** | — | **9,880** | **9,880** | **1** | **All Passed** |

---

## 3. Core Columns Null Counts

The required core columns across all 9,880 matches exhibit **zero nulls**:

| Column Name | Inferred Dtype | Expected Non-Null | Actual Non-Null | Total Null Count | Null % |
|:------------|:--------------:|:-----------------:|:---------------:|:----------------:|:------:|
| `match_id`  | `string` | 9,880 | 9,880 | 0 | 0.00% |
| `season`    | `string` | 9,880 | 9,880 | 0 | 0.00% |
| `Date`      | `datetime64[ns]` | 9,880 | 9,880 | 0 | 0.00% |
| `HomeTeam`  | `string` | 9,880 | 9,880 | 0 | 0.00% |
| `AwayTeam`  | `string` | 9,880 | 9,880 | 0 | 0.00% |
| `FTHG`      | `int64`  | 9,880 | 9,880 | 0 | 0.00% |
| `FTAG`      | `int64`  | 9,880 | 9,880 | 0 | 0.00% |
| `FTR`       | `string` | 9,880 | 9,880 | 0 | 0.00% |
| `HS`        | `float64`| 9,880 | 9,880 | 0 | 0.00% |
| `AS`        | `float64`| 9,880 | 9,880 | 0 | 0.00% |
| `HST`       | `float64`| 9,880 | 9,880 | 0 | 0.00% |
| `AST`       | `float64`| 9,880 | 9,880 | 0 | 0.00% |

All shot counts (`HS`, `AS`, `HST`, `AST`) and goal tallies (`FTHG`, `FTAG`) are 100% present without gaps from 2000/01 through 2025/26.

---

## 4. Bookmaker Odds Population Across Seasons

Bookmaker data collection has evolved over the 26-year span:

### 4.1 Key Bookmaker Coverage Summary

1. **Bet365 (`B365H`, `B365D`, `B365A`):**
   * **Populated:** 2002/03 through 2025/26 (24 seasons, 9,120 matches, 100% coverage).
   * **Missing:** 2000/01 and 2001/02 (not tracked by football-data in those two early seasons).
   * **Over/Under 2.5 (`B365>2.5`, `B365<2.5`) & Asian Handicap (`B365AHH`, `B365AHA`):** Available starting in 2003/04 (23 seasons).
   * **Closing Odds (`B365CH`, `B365CD`, `B365CA`):** Introduced in 2019/20 (7 seasons, 100% coverage).

2. **Pinnacle (`PSH`, `PSD`, `PSA`):**
   * **Populated:** 2012/13 through 2025/26 (14 seasons).
   * **Completeness:** 100% populated (380/380) for seasons 2012/13 through 2024/25.
   * **Coverage Gap in 2025/26:** 210 of 380 matches populated (170 matches missing Pinnacle opening & closing odds).
   * **Pinnacle Closing Odds (`PSCH`, `PSCD`, `PSCA`):** Tracks the same availability as opening odds (14 seasons, 2012/13–2025/26).

3. **Betbrain Market Summary (`BbMxH`, `BbAvH`, etc.):**
   * **Populated:** 2005/06 through 2018/19 (14 seasons, 5,320 matches, 100% coverage).
   * Included market average (`BbAvH`, `BbAvD`, `BbAvA`), market maximum (`BbMxH`, `BbMxD`, `BbMxA`), totals, and handicap lines.
   * Discontinued by data source after the 2018/19 season.

4. **Market Consensus Max & Average (`MaxH`, `AvgH`, `MaxCH`, `AvgCH`):**
   * **Populated:** 2019/20 through 2025/26 (7 seasons, 2,660 matches, 100% coverage).
   * Direct replacement for Betbrain. Covers opening and closing market maximums and averages across all 380 matches in each of the last 7 seasons.

5. **Early-Era Bookmakers (2000/01 – 2004/05):**
   * Pre-Bet365 / pre-Pinnacle odds are captured through William Hill (`WHH`, `WHD`, `WHA`), Ladbrokes (`LBH`, `LBD`, `LBA`), Interwetten (`IWH`, `IWD`, `IWA`), Gamebookers (`GBH`, `GBD`, `GBA`), and Sportingbet (`SBH`, `SBD`, `SBA`).

### 4.2 Season-by-Season Odds Coverage Matrix

| Season | Total Matches | Bet365 (`B365H`) | Pinnacle (`PSH`) | Betbrain Avg (`BbAvH`) | Market Avg (`AvgH`) | Market Avg Close (`AvgCH`) | Primary Historical Benchmark |
|:------:|:-------------:|:----------------:|:----------------:|:----------------------:|:-------------------:|:--------------------------:|:-----------------------------|
| 2000/01 | 380 | 0 | 0 | 0 | 0 | 0 | William Hill, Ladbrokes, Interwetten |
| 2001/02 | 380 | 0 | 0 | 0 | 0 | 0 | William Hill, Ladbrokes, Interwetten |
| 2002/03 | 380 | 380 (100%) | 0 | 0 | 0 | 0 | Bet365 |
| 2003/04 | 380 | 380 (100%) | 0 | 0 | 0 | 0 | Bet365 |
| 2004/05 | 380 | 380 (100%) | 0 | 0 | 0 | 0 | Bet365 |
| 2005/06 | 380 | 380 (100%) | 0 | 380 (100%) | 0 | 0 | Betbrain Avg / Bet365 |
| 2006/07 | 380 | 380 (100%) | 0 | 380 (100%) | 0 | 0 | Betbrain Avg / Bet365 |
| 2007/08 | 380 | 380 (100%) | 0 | 380 (100%) | 0 | 0 | Betbrain Avg / Bet365 |
| 2008/09 | 380 | 380 (100%) | 0 | 380 (100%) | 0 | 0 | Betbrain Avg / Bet365 |
| 2009/10 | 380 | 380 (100%) | 0 | 380 (100%) | 0 | 0 | Betbrain Avg / Bet365 |
| 2010/11 | 380 | 380 (100%) | 0 | 380 (100%) | 0 | 0 | Betbrain Avg / Bet365 |
| 2011/12 | 380 | 380 (100%) | 0 | 380 (100%) | 0 | 0 | Betbrain Avg / Bet365 |
| 2012/13 | 380 | 380 (100%) | 380 (100%) | 380 (100%) | 0 | 0 | Pinnacle / Betbrain Avg |
| 2013/14 | 380 | 380 (100%) | 380 (100%) | 380 (100%) | 0 | 0 | Pinnacle / Betbrain Avg |
| 2014/15 | 380 | 380 (100%) | 380 (100%) | 380 (100%) | 0 | 0 | Pinnacle / Betbrain Avg |
| 2015/16 | 380 | 380 (100%) | 380 (100%) | 380 (100%) | 0 | 0 | Pinnacle / Betbrain Avg |
| 2016/17 | 380 | 380 (100%) | 380 (100%) | 380 (100%) | 0 | 0 | Pinnacle / Betbrain Avg |
| 2017/18 | 380 | 380 (100%) | 380 (100%) | 380 (100%) | 0 | 0 | Pinnacle / Betbrain Avg |
| 2018/19 | 380 | 380 (100%) | 380 (100%) | 380 (100%) | 0 | 0 | Pinnacle / Betbrain Avg |
| 2019/20 | 380 | 380 (100%) | 380 (100%) | 0 | 380 (100%) | 380 (100%) | Pinnacle / Market Avg |
| 2020/21 | 380 | 380 (100%) | 380 (100%) | 0 | 380 (100%) | 380 (100%) | Pinnacle / Market Avg |
| 2021/22 | 380 | 380 (100%) | 380 (100%) | 0 | 380 (100%) | 380 (100%) | Pinnacle / Market Avg |
| 2022/23 | 380 | 380 (100%) | 380 (100%) | 0 | 380 (100%) | 380 (100%) | Pinnacle / Market Avg |
| 2023/24 | 380 | 380 (100%) | 380 (100%) | 0 | 380 (100%) | 380 (100%) | Pinnacle / Market Avg |
| 2024/25 | 380 | 380 (100%) | 380 (100%) | 0 | 380 (100%) | 380 (100%) | Pinnacle / Market Avg |
| 2025/26 | 380 | 380 (100%) | 210 (55.3%)| 0 | 380 (100%) | 380 (100%) | Market Avg / Bet365 |

---

## 5. Team Name Normalization & Season Appearance Analysis

Team names are normalized through `configs/team_names.yaml`. Across 26 seasons, exactly **46 distinct clubs** participated in the Premier League.

### 5.1 Clubs Appearing in ALL 26 Seasons (6 Clubs)
* `Arsenal`
* `Chelsea`
* `Everton`
* `Liverpool`
* `Manchester United` (`Man United` in raw data)
* `Tottenham Hotspur` (`Tottenham` in raw data)

### 5.2 Clubs Appearing in Only SOME Seasons (40 Clubs)
These 40 clubs fluctuated due to promotion and relegation across the 26 seasons:

1. **Manchester City (`Man City`):** 25 seasons (missed 2001/02)
2. **Newcastle United (`Newcastle`):** 24 seasons (missed 2009/10, 2016/17)
3. **Aston Villa:** 23 seasons (missed 2016/17, 2017/18, 2018/19)
4. **West Ham United (`West Ham`):** 23 seasons (missed 2003/04, 2004/05, 2011/12)
5. **Fulham:** 19 seasons (`01/02`–`13/14`, `18/19`, `20/21`, `22/23`–`25/26`)
6. **Southampton:** 17 seasons (`00/01`–`04/05`, `12/13`–`22/23`, `24/25`)
7. **Sunderland:** 15 seasons (`00/01`–`02/03`, `05/06`, `07/08`–`16/17`, `25/26`)
8. **Crystal Palace:** 14 seasons (`04/05`, `13/14`–`25/26`)
9. **Leicester City (`Leicester`):** 13 seasons (`00/01`–`01/02`, `03/04`, `14/15`–`22/23`, `24/25`)
10. **West Bromwich Albion (`West Brom`):** 13 seasons (`02/03`, `04/05`–`05/06`, `08/09`, `10/11`–`17/18`, `20/21`)
11. **Wolverhampton Wanderers (`Wolves`):** 12 seasons (`03/04`, `09/10`–`11/12`, `18/19`–`25/26`)
12. **Blackburn Rovers (`Blackburn`):** 11 seasons (`01/02`–`11/12`)
13. **Bolton Wanderers (`Bolton`):** 11 seasons (`01/02`–`11/12`)
14. **Burnley:** 10 seasons (`09/10`, `14/15`, `16/17`–`21/22`, `23/24`, `25/26`)
15. **Middlesbrough:** 10 seasons (`00/01`–`08/09`, `16/17`)
16. **Stoke City (`Stoke`):** 10 seasons (`08/09`–`17/18`)
17. **Bournemouth:** 9 seasons (`15/16`–`19/20`, `22/23`–`25/26`)
18. **Brighton & Hove Albion (`Brighton`):** 9 seasons (`17/18`–`25/26`)
19. **Leeds United (`Leeds`):** 8 seasons (`00/01`–`03/04`, `20/21`–`22/23`, `25/26`)
20. **Wigan Athletic (`Wigan`):** 8 seasons (`05/06`–`12/13`)
21. **Birmingham City (`Birmingham`):** 7 seasons (`02/03`–`05/06`, `07/08`, `09/10`–`10/11`)
22. **Charlton Athletic (`Charlton`):** 7 seasons (`00/01`–`06/07`)
23. **Norwich City (`Norwich`):** 7 seasons (`04/05`, `11/12`–`13/14`, `15/16`, `19/20`, `21/22`)
24. **Portsmouth:** 7 seasons (`03/04`–`09/10`)
25. **Swansea City (`Swansea`):** 7 seasons (`11/12`–`17/18`)
26. **Watford:** 7 seasons (`06/07`, `15/16`–`19/20`, `21/22`)
27. **Brentford:** 5 seasons (`21/22`–`25/26`)
28. **Hull City (`Hull`):** 5 seasons (`08/09`–`09/10`, `13/14`–`14/15`, `16/17`)
29. **Nottingham Forest (`Nott'm Forest`):** 4 seasons (`22/23`–`25/26`)
30. **Sheffield United:** 4 seasons (`06/07`, `19/20`–`20/21`, `23/24`)
31. **Derby County (`Derby`):** 3 seasons (`00/01`–`01/02`, `07/08`)
32. **Ipswich Town (`Ipswich`):** 3 seasons (`00/01`–`01/02`, `24/25`)
33. **Queens Park Rangers (`QPR`):** 3 seasons (`11/12`–`12/13`, `14/15`)
34. **Reading:** 3 seasons (`06/07`–`07/08`, `12/13`)
35. **Cardiff City (`Cardiff`):** 2 seasons (`13/14`, `18/19`)
36. **Huddersfield Town (`Huddersfield`):** 2 seasons (`17/18`–`18/19`)
37. **Blackpool:** 1 season (`10/11`)
38. **Bradford City (`Bradford`):** 1 season (`00/01`)
39. **Coventry City (`Coventry`):** 1 season (`00/01`)
40. **Luton Town (`Luton`):** 1 season (`23/24`)

---

## 6. Anomalies & Engineering Resolutions

During ingestion, five specific raw data quirks were diagnosed and resolved:

1. **Non-Standard File Encoding (`0405.csv`):**
   * While 25 seasons use UTF-8 (some with UTF-8 BOM `\ufeff`), `0405.csv` contains a non-breaking space character byte (`0xA0`) in referee string `\xa0U Rennie`.
   * *Resolution:* Automatic fallback decoding to `latin-1` (`ISO-8859-1`) handles `0405.csv` without modifying the raw file.

2. **Malformed Trailing Commas (`0304.csv` and `0405.csv`):**
   * In `0304.csv`, starting at row 305 (03/04/2004, Tottenham vs Chelsea), the row length jumps from 57 to 72 fields (15 trailing commas).
   * In `0405.csv`, starting at row 337 (23/04/2005, Aston Villa vs Bolton), the row length jumps from 57 to 62 fields (5 trailing commas).
   * *Resolution:* The ingestion parser detects extra trailing empty cells beyond the header length and cleanly strips them, ensuring strict alignment.

3. **Trailing Empty Row (`1415.csv`):**
   * `1415.csv` includes an empty newline after the 380th match.
   * *Resolution:* Detected and logged: `Season 1415 (2014/15): dropped 1 fully empty row(s)`. Exactly 380 matches are retained.

4. **Heterogeneous Date Formats:**
   * Seasons 2000/01 through 2014/15 and 2016/17 use two-digit years (`%d/%m/%y`, e.g. `19/08/00`).
   * Seasons 2002/03, 2015/16, and modern seasons use four-digit years (`%d/%m/%Y`, e.g. `17/08/2002`).
   * *Resolution:* Two-stage parsing (`%d/%m/%Y` then `%d/%m/%y`) accurately parsed all 9,880 dates into standard `datetime64[ns]` with zero errors.

5. **Pinnacle Coverage Anomaly in 2025/26:**
   * For the 2025/26 season, 170 matches do not contain Pinnacle odds (`PSH`/`PSD`/`PSA`), while Bet365 and Market Max/Avg maintain 100% (380/380) coverage.
   * *Resolution:* Stored as `NaN` values per specification. For future modeling, Bet365 and Market Average/Max odds provide unbroken continuous signals.
