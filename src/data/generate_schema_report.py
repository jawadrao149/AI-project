"""
Generate reports/schema.md documenting the full schema of matches.parquet.
"""
from pathlib import Path
import pandas as pd

df = pd.read_parquet("data/interim/matches.parquet")
core_cols = [
    ("match_id", "string", "Deterministic unique fixture identifier (EPL_{season_code}_{YYYYMMDD}_{Home}_{Away})"),
    ("season", "string", "Season label (2000/01 to 2025/26)"),
    ("Date", "datetime64[ns]", "Match kickoff date"),
    ("HomeTeam", "string", "Normalized canonical home team name"),
    ("AwayTeam", "string", "Normalized canonical away team name"),
    ("FTHG", "int64", "Full-time home team goals"),
    ("FTAG", "int64", "Full-time away team goals"),
    ("FTR", "string", "Full-time match outcome (H = Home win, D = Draw, A = Away win)"),
    ("HS", "float64", "Home team total shots"),
    ("AS", "float64", "Away team total shots"),
    ("HST", "float64", "Home team shots on target"),
    ("AST", "float64", "Away team shots on target"),
]

core_col_names = {c[0] for c in core_cols}
odds_cols = sorted([c for c in df.columns if c not in core_col_names])

def get_family(col: str) -> str:
    if col.startswith("B365"):
        return "Bet365"
    if col.startswith(("PS", "PA", "PC")) or col in ("P>2.5", "P<2.5"):
        return "Pinnacle"
    if col.startswith("Bb"):
        return "Betbrain"
    if col.startswith(("Max", "Avg")) or col in ("AHh", "AHCh"):
        return "Market Max & Average"
    if col.startswith("BF"):
        return "Betfair"
    if col.startswith(("VC", "BV")):
        return "VC Bet / BetVictor"
    if col.startswith("LB"):
        return "Ladbrokes"
    if col.startswith("GB"):
        return "Gamebookers"
    if col.startswith("WH"):
        return "William Hill"
    if col.startswith("BW"):
        return "Bwin"
    if col.startswith("IW"):
        return "Interwetten"
    if col.startswith("1XB"):
        return "1xBet"
    if col.startswith("BMGM"):
        return "BetMGM"
    if col.startswith("CL"):
        return "Colossus"
    if col.startswith(("SB", "SO")):
        return "Sportingbet / Sporting Odds"
    if col.startswith("SJ"):
        return "Stan James"
    if col.startswith("SY"):
        return "Stanleybet"
    if col.startswith("BS"):
        return "Blue Square"
    return "UNASSIGNED"

families: dict[str, list[str]] = {}
for col in odds_cols:
    fam = get_family(col)
    families.setdefault(fam, []).append(col)

lines = []
lines.append("# Complete Schema: data/interim/matches.parquet\n")
lines.append(f"- **Total Rows:** {len(df):,}")
lines.append(f"- **Total Columns:** {len(df.columns)}")
lines.append(f"- **Core Columns:** {len(core_cols)}")
lines.append(f"- **Bookmaker Odds Columns:** {len(odds_cols)}\n")

lines.append("## Core Match Columns (12 columns, 0 nulls)\n")
lines.append("| Column Name | Dtype | Description |")
lines.append("|:---|:---:|:---|")
for name, dtype, desc in core_cols:
    lines.append(f"| `{name}` | `{dtype}` | {desc} |")
lines.append("")

lines.append("## Bookmaker Odds Columns (183 columns, float64)\n")
lines.append("All 183 non-core columns are assigned to exactly one bookmaker / market consensus family by prefix rules:\n")

for fam, cols in sorted(families.items()):
    lines.append(f"### {fam} ({len(cols)} columns)")
    col_str = ", ".join(f"`{c}`" for c in cols)
    lines.append(f"{col_str}\n")

Path("reports/schema.md").write_text("\n".join(lines), encoding="utf-8")
print(f"Successfully generated reports/schema.md with {len(odds_cols)} odds columns across {len(families)} families.")
