"""
Tests for odds column family partition, schema integrity, and document path existence.
"""
from pathlib import Path
import pandas as pd
import pytest

PARQUET_PATH = Path("data/interim/matches.parquet")

PREFIX_RULES = [
    ("Bet365", lambda c: c.startswith("B365")),
    ("Pinnacle", lambda c: c.startswith(("PS", "PA", "PC")) or c in ("P>2.5", "P<2.5")),
    ("Betbrain", lambda c: c.startswith("Bb")),
    ("Market Max & Average", lambda c: c.startswith(("Max", "Avg")) or c in ("AHh", "AHCh")),
    ("Betfair", lambda c: c.startswith("BF")),
    ("VC Bet / BetVictor", lambda c: c.startswith(("VC", "BV"))),
    ("Ladbrokes", lambda c: c.startswith("LB")),
    ("Gamebookers", lambda c: c.startswith("GB")),
    ("William Hill", lambda c: c.startswith("WH")),
    ("Bwin", lambda c: c.startswith("BW")),
    ("Interwetten", lambda c: c.startswith("IW")),
    ("1xBet", lambda c: c.startswith("1XB")),
    ("BetMGM", lambda c: c.startswith("BMGM")),
    ("Colossus", lambda c: c.startswith("CL")),
    ("Sportingbet / Sporting Odds", lambda c: c.startswith(("SB", "SO"))),
    ("Stan James", lambda c: c.startswith("SJ")),
    ("Stanleybet", lambda c: c.startswith("SY")),
    ("Blue Square", lambda c: c.startswith("BS")),
]


def classify_column(col: str) -> str:
    for fam, rule in PREFIX_RULES:
        if rule(col):
            return fam
    return "UNASSIGNED"


@pytest.fixture(scope="session")
def odds_columns() -> list[str]:
    assert PARQUET_PATH.exists(), f"{PARQUET_PATH} not found"
    df = pd.read_parquet(PARQUET_PATH)
    core = {
        "match_id",
        "season",
        "Date",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG",
        "FTR",
        "HS",
        "AS",
        "HST",
        "AST",
    }
    return sorted([c for c in df.columns if c not in core])


def test_odds_family_counts_sum_to_183(odds_columns: list[str]):
    """Verify that all non-core columns sum to exactly 183 and 0 are unassigned."""
    assert len(odds_columns) == 183, f"Expected 183 odds columns, got {len(odds_columns)}"

    family_counts: dict[str, int] = {}
    unassigned = []
    for c in odds_columns:
        fam = classify_column(c)
        if fam == "UNASSIGNED":
            unassigned.append(c)
        family_counts[fam] = family_counts.get(fam, 0) + 1

    assert len(unassigned) == 0, f"Unassigned odds columns found: {unassigned}"
    assert sum(family_counts.values()) == 183, (
        f"Sum of family counts {sum(family_counts.values())} != 183"
    )
    assert len(family_counts) == 18, f"Expected 18 families, got {len(family_counts)}"


def test_schema_report_exists_and_covers_all_columns(odds_columns: list[str]):
    """Verify reports/schema.md exists and documents all 183 odds columns."""
    schema_file = Path("reports/schema.md")
    assert schema_file.exists(), "reports/schema.md does not exist"
    content = schema_file.read_text(encoding="utf-8")

    for col in odds_columns:
        assert f"`{col}`" in content, f"Column `{col}` not found in reports/schema.md"


def test_documented_paths_exist():
    """Verify that every path referenced in documentation exists on disk."""
    documented_paths = [
        "data/interim/matches.parquet",
        "configs/team_names.yaml",
        "src/__init__.py",
        "src/config/__init__.py",
        "src/config/splits.py",
        "src/data/__init__.py",
        "src/data/download.py",
        "src/data/ingest.py",
        "src/data/validate.py",
        "src/data/generate_schema_report.py",
        "AGENTS.md",
        "docs/PROJECT_STATE.md",
        "reports/data_quality.md",
        "reports/schema.md",
        "pyproject.toml",
        "requirements.txt",
        "tests/test_data_quality.py",
        "tests/test_splits.py",
        "tests/test_schema.py",
    ]
    for p in documented_paths:
        assert Path(p).exists(), f"Documented path does not exist: {p}"
