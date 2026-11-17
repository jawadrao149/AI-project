# Complete Schema: data/interim/matches.parquet

- **Total Rows:** 9,880
- **Total Columns:** 195
- **Core Columns:** 12
- **Bookmaker Odds Columns:** 183

## Core Match Columns (12 columns, 0 nulls)

| Column Name | Dtype | Description |
|:---|:---:|:---|
| `match_id` | `string` | Deterministic unique fixture identifier (EPL_{season_code}_{YYYYMMDD}_{Home}_{Away}) |
| `season` | `string` | Season label (2000/01 to 2025/26) |
| `Date` | `datetime64[ns]` | Match kickoff date |
| `HomeTeam` | `string` | Normalized canonical home team name |
| `AwayTeam` | `string` | Normalized canonical away team name |
| `FTHG` | `int64` | Full-time home team goals |
| `FTAG` | `int64` | Full-time away team goals |
| `FTR` | `string` | Full-time match outcome (H = Home win, D = Draw, A = Away win) |
| `HS` | `float64` | Home team total shots |
| `AS` | `float64` | Away team total shots |
| `HST` | `float64` | Home team shots on target |
| `AST` | `float64` | Away team shots on target |

## Bookmaker Odds Columns (183 columns, float64)

All 183 non-core columns are assigned to exactly one bookmaker / market consensus family by prefix rules:

### 1xBet (6 columns)
`1XBA`, `1XBCA`, `1XBCD`, `1XBCH`, `1XBD`, `1XBH`

### Bet365 (15 columns)
`B365<2.5`, `B365>2.5`, `B365A`, `B365AH`, `B365AHA`, `B365AHH`, `B365C<2.5`, `B365C>2.5`, `B365CA`, `B365CAHA`, `B365CAHH`, `B365CD`, `B365CH`, `B365D`, `B365H`

### BetMGM (6 columns)
`BMGMA`, `BMGMCA`, `BMGMCD`, `BMGMCH`, `BMGMD`, `BMGMH`

### Betbrain (18 columns)
`Bb1X2`, `BbAH`, `BbAHh`, `BbAv<2.5`, `BbAv>2.5`, `BbAvA`, `BbAvAHA`, `BbAvAHH`, `BbAvD`, `BbAvH`, `BbMx<2.5`, `BbMx>2.5`, `BbMxA`, `BbMxAHA`, `BbMxAHH`, `BbMxD`, `BbMxH`, `BbOU`

### Betfair (26 columns)
`BFA`, `BFCA`, `BFCD`, `BFCH`, `BFD`, `BFDA`, `BFDCA`, `BFDCD`, `BFDCH`, `BFDD`, `BFDH`, `BFE<2.5`, `BFE>2.5`, `BFEA`, `BFEAHA`, `BFEAHH`, `BFEC<2.5`, `BFEC>2.5`, `BFECA`, `BFECAHA`, `BFECAHH`, `BFECD`, `BFECH`, `BFED`, `BFEH`, `BFH`

### Blue Square (3 columns)
`BSA`, `BSD`, `BSH`

### Bwin (6 columns)
`BWA`, `BWCA`, `BWCD`, `BWCH`, `BWD`, `BWH`

### Colossus (6 columns)
`CLA`, `CLCA`, `CLCD`, `CLCH`, `CLD`, `CLH`

### Gamebookers (8 columns)
`GB<2.5`, `GB>2.5`, `GBA`, `GBAH`, `GBAHA`, `GBAHH`, `GBD`, `GBH`

### Interwetten (6 columns)
`IWA`, `IWCA`, `IWCD`, `IWCH`, `IWD`, `IWH`

### Ladbrokes (9 columns)
`LBA`, `LBAH`, `LBAHA`, `LBAHH`, `LBCA`, `LBCD`, `LBCH`, `LBD`, `LBH`

### Market Max & Average (30 columns)
`AHCh`, `AHh`, `Avg<2.5`, `Avg>2.5`, `AvgA`, `AvgAHA`, `AvgAHH`, `AvgC<2.5`, `AvgC>2.5`, `AvgCA`, `AvgCAHA`, `AvgCAHH`, `AvgCD`, `AvgCH`, `AvgD`, `AvgH`, `Max<2.5`, `Max>2.5`, `MaxA`, `MaxAHA`, `MaxAHH`, `MaxC<2.5`, `MaxC>2.5`, `MaxCA`, `MaxCAHA`, `MaxCAHH`, `MaxCD`, `MaxCH`, `MaxD`, `MaxH`

### Pinnacle (14 columns)
`P<2.5`, `P>2.5`, `PAHA`, `PAHH`, `PC<2.5`, `PC>2.5`, `PCAHA`, `PCAHH`, `PSA`, `PSCA`, `PSCD`, `PSCH`, `PSD`, `PSH`

### Sportingbet / Sporting Odds (6 columns)
`SBA`, `SBD`, `SBH`, `SOA`, `SOD`, `SOH`

### Stan James (3 columns)
`SJA`, `SJD`, `SJH`

### Stanleybet (3 columns)
`SYA`, `SYD`, `SYH`

### VC Bet / BetVictor (12 columns)
`BVA`, `BVCA`, `BVCD`, `BVCH`, `BVD`, `BVH`, `VCA`, `VCCA`, `VCCD`, `VCCH`, `VCD`, `VCH`

### William Hill (6 columns)
`WHA`, `WHCA`, `WHCD`, `WHCH`, `WHD`, `WHH`
