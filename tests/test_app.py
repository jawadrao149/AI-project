"""
Phase 9 tests for the dashboard exporter (`src/live/export_app_data.py`),
evidence numbers provenance (`app/evidence_numbers.json`), and headless
Streamlit app (`app/streamlit_app.py`).
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.live.export_app_data import (
    APP_DATA_DIR,
    FINAL_LADDER_PATH,
    UPCOMING_CSV_COLUMNS,
    export_app_data,
)
from src.live.fetch import OUTCOME_FORBIDDEN_COLUMNS, RESULTS_2026_27_PARQUET
from src.live.predict import BATCH_CSV_COLUMNS, FORWARD_PREDICTIONS_DIR

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_FILE = REPO_ROOT / "app" / "streamlit_app.py"
EVIDENCE_JSON = REPO_ROOT / "app" / "evidence_numbers.json"
FINAL_REPORT_MD = REPO_ROOT / "reports" / "final_report.md"


def _init_temp_git_repo(repo_dir: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=str(repo_dir), check=True, capture_output=True)


def _commit_file_with_date(repo_dir: Path, rel_path: str, iso_date: str, message: str) -> None:
    env = os.environ.copy()
    env["GIT_AUTHOR_DATE"] = iso_date
    env["GIT_COMMITTER_DATE"] = iso_date
    subprocess.run(["git", "add", rel_path], cwd=str(repo_dir), env=env, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", message], cwd=str(repo_dir), env=env, check=True, capture_output=True)


def _make_batch_row(
    batch_id: str,
    match_id: str,
    date_str: str,
    time_str: str,
    home: str,
    away: str,
    generated_at: str = "2026-11-20T12:00:00Z",
    commit_hash: str = "abcdef1234567890abcdef1234567890abcdef12",
) -> dict[str, Any]:
    return {
        "batch_id": batch_id,
        "generated_at_utc": generated_at,
        "commit_hash": commit_hash,
        "results_sha256": "0" * 64,
        "fixtures_sha256": "1" * 64,
        "match_id": match_id,
        "season": "2026/27",
        "date": date_str,
        "time": time_str,
        "home_team": home,
        "away_team": away,
        "pH": 0.50,
        "pD": 0.25,
        "pA": 0.25,
        "dixon_coles_pH": 0.52,
        "dixon_coles_pD": 0.24,
        "dixon_coles_pA": 0.24,
        "elo_pH": 0.51,
        "elo_pD": 0.25,
        "elo_pA": 0.24,
        "logistic_regression_pH": 0.49,
        "logistic_regression_pD": 0.26,
        "logistic_regression_pA": 0.25,
        "random_forest_pH": 0.48,
        "random_forest_pD": 0.25,
        "random_forest_pA": 0.27,
        "lightgbm_pH": 0.50,
        "lightgbm_pD": 0.25,
        "lightgbm_pA": 0.25,
        "max_prob": 0.50,
        "disagreement": 0.015,
        "B365H": 1.90,
        "B365D": 3.60,
        "B365A": 4.00,
    }


def _collect_leaf_strings_with_digits(obj: Any, skip_keys: set[str] | None = None) -> list[str]:
    skip = skip_keys or set()
    results: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in skip:
                continue
            results.extend(_collect_leaf_strings_with_digits(v, skip))
    elif isinstance(obj, list):
        for item in obj:
            results.extend(_collect_leaf_strings_with_digits(item, skip))
    elif isinstance(obj, (str, int, float)):
        s = str(obj)
        if re.search(r"\d", s):
            results.append(s)
    return results


def test_export_schema_and_content_on_existing_files(tmp_path: Path) -> None:
    """Export runs cleanly on existing live batch/results and produces valid schemas."""
    pred_dir = REPO_ROOT / FORWARD_PREDICTIONS_DIR
    batch_files = sorted(pred_dir.glob("batch_*.csv"))
    assert len(batch_files) >= 1
    latest_batch_df = pd.read_csv(batch_files[-1])
    expected_latest_id = str(latest_batch_df["batch_id"].iloc[0])

    out_dir = tmp_path / "app_data"
    res = export_app_data(
        predictions_dir=pred_dir,
        results_parquet_path=REPO_ROOT / RESULTS_2026_27_PARQUET,
        core_path=REPO_ROOT / "data" / "interim" / "matches_core.parquet",
        final_ladder_path=REPO_ROOT / FINAL_LADDER_PATH,
        output_dir=out_dir,
        repo_root=REPO_ROOT,
        seed_path=REPO_ROOT / "configs" / "seed.yaml",
    )

    upcoming_path = out_dir / "upcoming.csv"
    scores_path = out_dir / "forward_scores.json"
    meta_path = out_dir / "meta.json"
    assert upcoming_path.exists()
    assert scores_path.exists()
    assert meta_path.exists()

    # Check upcoming.csv schema & values against latest batch
    up_df = pd.read_csv(upcoming_path)
    assert list(up_df.columns) == UPCOMING_CSV_COLUMNS
    assert len(up_df) == len(latest_batch_df)
    assert (up_df["batch_id"].astype(str) == expected_latest_id).all()
    assert up_df["kickoff_uk"].astype(str).str.contains("UK time").all()
    assert up_df["most_likely"].isin(["H", "D", "A"]).all()
    assert up_df["confidence_label"].isin(["Low", "Medium", "High"]).all()
    prob_sums = (up_df["pH"] + up_df["pD"] + up_df["pA"]).to_numpy(dtype=float)
    assert np.allclose(prob_sums, 1.0, atol=1e-9)
    has_b365 = up_df[["b365_pH", "b365_pD", "b365_pA"]].notna().all(axis=1)
    if has_b365.any():
        b365_sums = (
            up_df.loc[has_b365, "b365_pH"]
            + up_df.loc[has_b365, "b365_pD"]
            + up_df.loc[has_b365, "b365_pA"]
        ).to_numpy(dtype=float)
        assert np.allclose(b365_sums, 1.0, atol=1e-9)
    for col in OUTCOME_FORBIDDEN_COLUMNS:
        assert col not in up_df.columns

    # Check strict JSON validity (no NaN tokens)
    scores_raw = scores_path.read_text(encoding="utf-8")
    meta_raw = meta_path.read_text(encoding="utf-8")
    assert "NaN" not in scores_raw
    assert "NaN" not in meta_raw
    scores = json.loads(scores_raw)
    meta = json.loads(meta_raw)

    assert meta["latest_batch_id"] == expected_latest_id
    assert meta["generated_at"] == str(latest_batch_df["generated_at_utc"].iloc[0])
    assert meta["commit_hash"] == str(latest_batch_df["commit_hash"].iloc[0])
    assert meta["latest_batch_status"] in ("verified", "unverified")
    assert meta["latest_batch_verified"] is (meta["latest_batch_status"] == "verified")
    assert meta["as_of_utc"].endswith("Z")
    terciles = meta["confidence_terciles"]
    assert 0.33 < terciles["low_upper"] < terciles["high_lower"] < 1.0
    assert terciles["n_matches"] == 3040
    assert len(meta["batches"]) == len(batch_files)

    # Historical pipeline-test batch_20261123 must always remain unverified
    by_id = {b["batch_id"]: b for b in meta["batches"]}
    assert "batch_20261123" in by_id
    assert by_id["batch_20261123"]["verified"] is False

    assert scores["n_verified_batches"] + scores["n_unverified_batches"] == len(batch_files)
    assert scores["n_verified_batches"] == len(scores["verified_batches"])
    assert scores["n_unverified_batches"] == len(scores["unverified_batches"])
    unverified_ids = {b["batch_id"] for b in scores["unverified_batches"]}
    assert "batch_20261123" in unverified_ids
    assert all(b["verified"] is False for b in scores["unverified_batches"])
    assert all(b["verified"] is True for b in scores["verified_batches"])
    assert scores["n_verified_matches_scored"] == scores["cumulative_metrics"]["headline"]["n_matches"]
    b365_boot = scores["bet365_comparison"]["bootstrap_headline_minus_bet365_rps"]
    if b365_boot["n_paired_matches"] < 30:
        assert b365_boot["message"] == "sample too small for an interval"
    assert res["meta"]["latest_batch_id"] == expected_latest_id

    # Also verify the checked-in app/data snapshot exists and is strict valid JSON
    for fname in ("upcoming.csv", "forward_scores.json", "meta.json"):
        assert (REPO_ROOT / APP_DATA_DIR / fname).exists()


def test_streamlit_app_headless_smoke() -> None:
    """Headless AppTest runs app/streamlit_app.py on the real snapshot without exceptions."""
    meta = json.loads((REPO_ROOT / APP_DATA_DIR / "meta.json").read_text(encoding="utf-8"))
    scores = json.loads((REPO_ROOT / APP_DATA_DIR / "forward_scores.json").read_text(encoding="utf-8"))
    up_df = pd.read_csv(REPO_ROOT / APP_DATA_DIR / "upcoming.csv")

    at = AppTest.from_file(str(APP_FILE))
    at.run(timeout=30)

    assert not at.exception, f"App raised exceptions: {at.exception}"

    warning_texts = [w.value for w in at.warning]
    assert "Exploratory research project. Not betting advice." in warning_texts
    assert any("small sample cannot show accuracy" in t.lower() for t in warning_texts)
    assert len(at.tabs) == 4

    # Tab 0: Upcoming Predictions
    up_tab = at.tabs[0]
    up_text = "\n".join(
        [m.value for m in up_tab.markdown]
        + [c.value for c in up_tab.caption]
        + [i.value for i in up_tab.info]
    )
    first_fixture = f"{up_df.loc[0, 'home_team']} vs {up_df.loc[0, 'away_team']}"
    expected_status = "Verified" if meta["latest_batch_verified"] else "Unverified"
    assert first_fixture in up_text
    assert "UK time" in up_text
    assert str(meta["latest_batch_id"]) in up_text
    assert expected_status in up_text
    assert len(up_tab.expander) == len(up_df)
    assert "Five base learners" in up_tab.expander[0].label

    # Tab 1: Track Record
    tr_tab = at.tabs[1]
    expected_scored = str(scores["n_verified_matches_scored"])
    assert any(m.label == "Verified Matches Scored" and m.value == expected_scored for m in tr_tab.metric)

    # Tab 2: Evidence
    ev_tab = at.tabs[2]
    assert len(ev_tab.dataframe) == 1
    assert len(ev_tab.dataframe[0].value) == 8

    # Tab 3: How It Works, Limits & Ethics
    about_text = "\n".join(m.value for m in at.tabs[3].markdown).lower()
    assert "behind the bookmakers" in about_text
    assert "not a betting tool" in about_text
    assert "results and team-level shots only" in about_text
    assert "exploratory" in about_text


def test_streamlit_app_empty_upcoming_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When no batches exist, the Upcoming page states so plainly with zero exceptions."""
    empty_pred_dir = tmp_path / "empty_preds"
    empty_pred_dir.mkdir()
    out_dir = tmp_path / "app_data_empty"

    export_app_data(
        predictions_dir=empty_pred_dir,
        results_parquet_path=REPO_ROOT / RESULTS_2026_27_PARQUET,
        core_path=REPO_ROOT / "data" / "interim" / "matches_core.parquet",
        final_ladder_path=REPO_ROOT / FINAL_LADDER_PATH,
        output_dir=out_dir,
        repo_root=tmp_path,
        seed_path=REPO_ROOT / "configs" / "seed.yaml",
    )

    monkeypatch.setenv("EPL_APP_DATA_DIR", str(out_dir))
    at = AppTest.from_file(str(APP_FILE))
    at.run(timeout=30)

    assert not at.exception, f"App raised exceptions on empty snapshot: {at.exception}"
    info_texts = [i.value.lower() for i in at.tabs[0].info]
    assert any("no upcoming prediction batch" in t for t in info_texts)


def test_streamlit_app_with_verified_scored_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pre-kickoff committed batch with played results renders as Verified with metrics."""
    _init_temp_git_repo(tmp_path)
    pred_dir = tmp_path / "data" / "live" / "forward_predictions"
    pred_dir.mkdir(parents=True)

    match_id = "EPL_2627_20261128_Arsenal_Chelsea"
    batch_df = pd.DataFrame(
        [_make_batch_row("batch_20261128", match_id, "2026-11-28", "15:00", "Arsenal", "Chelsea")]
    )[BATCH_CSV_COLUMNS]
    batch_file = pred_dir / "batch_20261128.csv"
    batch_df.to_csv(batch_file, index=False)
    _commit_file_with_date(
        tmp_path,
        "data/live/forward_predictions/batch_20261128.csv",
        "2026-11-27T12:00:00Z",
        "Commit verified pre-kickoff test batch",
    )

    results_df = pd.DataFrame([{
        "match_id": match_id,
        "season": "2026/27",
        "Date": pd.Timestamp("2026-11-28"),
        "HomeTeam": "Arsenal",
        "AwayTeam": "Chelsea",
        "FTHG": 2,
        "FTAG": 1,
        "FTR": "H",
        "HS": 15,
        "AS": 8,
        "HST": 6,
        "AST": 3,
    }])
    results_path = tmp_path / "results.parquet"
    results_df.to_parquet(results_path, index=False)

    out_dir = tmp_path / "app_data_verified"
    res = export_app_data(
        predictions_dir=pred_dir,
        results_parquet_path=results_path,
        core_path=REPO_ROOT / "data" / "interim" / "matches_core.parquet",
        final_ladder_path=REPO_ROOT / FINAL_LADDER_PATH,
        output_dir=out_dir,
        repo_root=tmp_path,
        seed_path=REPO_ROOT / "configs" / "seed.yaml",
    )

    assert res["meta"]["latest_batch_verified"] is True
    assert res["forward_scores"]["n_verified_batches"] == 1
    assert res["forward_scores"]["n_verified_matches_scored"] == 1
    head_m = res["forward_scores"]["cumulative_metrics"]["headline"]
    assert head_m["n_matches"] == 1
    assert head_m["accuracy"] == 1.0
    assert head_m["rps"] is not None and np.isfinite(head_m["rps"])
    assert head_m["wilson_low"] is not None and head_m["wilson_high"] is not None

    monkeypatch.setenv("EPL_APP_DATA_DIR", str(out_dir))
    at = AppTest.from_file(str(APP_FILE))
    at.run(timeout=30)

    assert not at.exception
    assert any(m.label == "Verification Status" and m.value == "Verified" for m in at.tabs[0].metric)
    assert any(m.label == "Verified Matches Scored" and m.value == "1" for m in at.tabs[1].metric)


def test_evidence_numbers_all_appear_in_final_report() -> None:
    """Every number in app/evidence_numbers.json must appear verbatim in reports/final_report.md."""
    evidence = json.loads(EVIDENCE_JSON.read_text(encoding="utf-8"))
    report_text = FINAL_REPORT_MD.read_text(encoding="utf-8")

    table = evidence["final_test_table"]
    assert len(table) == 8
    roles = {row["role"] for row in table}
    assert {"Headline", "Base Learner", "Primary Benchmark", "Naive Baseline"}.issubset(roles)
    for row in table:
        for field in ("rps", "log_loss", "accuracy"):
            assert field in row and row[field] in report_text

    # Check every leaf value containing digits across the entire JSON (excluding source_report path)
    digit_leaves = _collect_leaf_strings_with_digits(
        evidence,
        skip_keys={"source_report", "method", "kernel", "role"},
    )
    assert len(digit_leaves) >= 40, "Expected comprehensive numeric entries in evidence_numbers.json"
    for val in digit_leaves:
        assert val in report_text, f"Evidence value '{val}' not found verbatim in reports/final_report.md"


def test_export_never_reads_outcomes_of_unplayed_fixtures(tmp_path: Path) -> None:
    """Export must never score unplayed fixtures or include outcome columns in upcoming.csv."""
    _init_temp_git_repo(tmp_path)
    pred_dir = tmp_path / "data" / "live" / "forward_predictions"
    pred_dir.mkdir(parents=True)

    rows = [
        _make_batch_row(
            "batch_20261205",
            "EPL_2627_20261205_Liverpool_Fulham",
            "2026-12-05",
            "15:00",
            "Liverpool",
            "Fulham",
        ),
        _make_batch_row(
            "batch_20261205",
            "EPL_2627_20261206_Man_City_Wolves",
            "2026-12-06",
            "16:30",
            "Man City",
            "Wolves",
        ),
    ]
    batch_df = pd.DataFrame(rows)[BATCH_CSV_COLUMNS]
    batch_df.to_csv(pred_dir / "batch_20261205.csv", index=False)
    _commit_file_with_date(
        tmp_path,
        "data/live/forward_predictions/batch_20261205.csv",
        "2026-12-04T10:00:00Z",
        "Commit verified pre-kickoff upcoming batch",
    )

    # Results table contains an unrelated earlier match plus one unplayed row with missing FTR
    results_df = pd.DataFrame([
        {
            "match_id": "EPL_2627_20261101_Arsenal_Brighton",
            "season": "2026/27",
            "Date": pd.Timestamp("2026-11-01"),
            "HomeTeam": "Arsenal",
            "AwayTeam": "Brighton",
            "FTHG": 1,
            "FTAG": 0,
            "FTR": "H",
            "HS": 12,
            "AS": 7,
            "HST": 4,
            "AST": 2,
        },
        {
            "match_id": "EPL_2627_20261206_Man_City_Wolves",
            "season": "2026/27",
            "Date": pd.Timestamp("2026-12-06"),
            "HomeTeam": "Man City",
            "AwayTeam": "Wolves",
            "FTHG": np.nan,
            "FTAG": np.nan,
            "FTR": "",
            "HS": np.nan,
            "AS": np.nan,
            "HST": np.nan,
            "AST": np.nan,
        },
    ])
    results_path = tmp_path / "results.parquet"
    results_df.to_parquet(results_path, index=False)

    out_dir = tmp_path / "app_data_unplayed"
    res = export_app_data(
        predictions_dir=pred_dir,
        results_parquet_path=results_path,
        core_path=REPO_ROOT / "data" / "interim" / "matches_core.parquet",
        final_ladder_path=REPO_ROOT / FINAL_LADDER_PATH,
        output_dir=out_dir,
        repo_root=tmp_path,
        seed_path=REPO_ROOT / "configs" / "seed.yaml",
    )

    up_df = pd.read_csv(out_dir / "upcoming.csv")
    assert len(up_df) == 2
    for col in OUTCOME_FORBIDDEN_COLUMNS:
        assert col not in up_df.columns

    assert res["meta"]["latest_batch_verified"] is True
    assert res["meta"]["latest_batch_n_played"] == 0
    assert res["meta"]["latest_batch_n_unplayed"] == 2
    assert res["forward_scores"]["n_verified_matches_scored"] == 0
    assert res["forward_scores"]["verified_batches"][0]["n_played"] == 0
    assert res["forward_scores"]["verified_batches"][0]["metrics"] == {}
    assert res["forward_scores"]["cumulative_metrics"]["headline"]["rps"] is None


def test_unverified_predictions_never_mislabelled_verified_or_leak_outcomes(tmp_path: Path) -> None:
    """Unverified batches (post-kickoff commit or uncommitted) are never mislabelled verified or scored."""
    _init_temp_git_repo(tmp_path)
    pred_dir = tmp_path / "data" / "live" / "forward_predictions"
    pred_dir.mkdir(parents=True)

    m_late = "EPL_2627_20261121_Chelsea_Fulham"
    m_uncommitted = "EPL_2627_20261122_Arsenal_Wolves"

    # Batch 1: committed strictly AFTER kickoff
    b_late = pd.DataFrame(
        [_make_batch_row("batch_20261121", m_late, "2026-11-21", "15:00", "Chelsea", "Fulham")]
    )[BATCH_CSV_COLUMNS]
    b_late.to_csv(pred_dir / "batch_20261121.csv", index=False)
    _commit_file_with_date(
        tmp_path,
        "data/live/forward_predictions/batch_20261121.csv",
        "2026-11-21T18:00:00Z",
        "Late commit after kickoff",
    )

    # Batch 2: never committed to git
    b_uncom = pd.DataFrame(
        [_make_batch_row("batch_20261122", m_uncommitted, "2026-11-22", "14:00", "Arsenal", "Wolves")]
    )[BATCH_CSV_COLUMNS]
    b_uncom.to_csv(pred_dir / "batch_20261122.csv", index=False)

    # Both fixtures already have played outcomes in results_2026_27.parquet
    results_df = pd.DataFrame([
        {
            "match_id": m_late,
            "season": "2026/27",
            "Date": pd.Timestamp("2026-11-21"),
            "HomeTeam": "Chelsea",
            "AwayTeam": "Fulham",
            "FTHG": 3,
            "FTAG": 0,
            "FTR": "H",
            "HS": 18,
            "AS": 5,
            "HST": 7,
            "AST": 1,
        },
        {
            "match_id": m_uncommitted,
            "season": "2026/27",
            "Date": pd.Timestamp("2026-11-22"),
            "HomeTeam": "Arsenal",
            "AwayTeam": "Wolves",
            "FTHG": 2,
            "FTAG": 2,
            "FTR": "D",
            "HS": 16,
            "AS": 10,
            "HST": 5,
            "AST": 4,
        },
    ])
    results_path = tmp_path / "results.parquet"
    results_df.to_parquet(results_path, index=False)

    out_dir = tmp_path / "app_data_unverified"
    res = export_app_data(
        predictions_dir=pred_dir,
        results_parquet_path=results_path,
        core_path=REPO_ROOT / "data" / "interim" / "matches_core.parquet",
        final_ladder_path=REPO_ROOT / FINAL_LADDER_PATH,
        output_dir=out_dir,
        repo_root=tmp_path,
        seed_path=REPO_ROOT / "configs" / "seed.yaml",
    )

    scores = res["forward_scores"]
    meta = res["meta"]

    assert scores["n_verified_batches"] == 0
    assert scores["verified_batches"] == []
    assert scores["n_verified_matches_scored"] == 0
    assert scores["cumulative_metrics"]["headline"]["n_matches"] == 0
    assert scores["cumulative_metrics"]["headline"]["rps"] is None
    assert scores["n_unverified_batches"] == 2

    for ub in scores["unverified_batches"]:
        assert ub["verified"] is False
        assert ub["status"] == "unverified"
        assert "metrics" not in ub
        for forbidden_k in ("FTR", "FTHG", "FTAG", "rps", "log_loss", "accuracy"):
            assert forbidden_k not in ub

    assert meta["latest_batch_verified"] is False
    assert meta["latest_batch_status"] == "unverified"
    assert all(b["verified"] is False for b in meta["batches"])

    up_df = pd.read_csv(out_dir / "upcoming.csv")
    for col in OUTCOME_FORBIDDEN_COLUMNS:
        assert col not in up_df.columns


def test_dashboard_runtime_has_no_git_or_model_imports() -> None:
    """Dashboard code must never import git/subprocess or model-fitting libraries at runtime."""
    tree = ast.parse(APP_FILE.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])

    forbidden = {"subprocess", "git", "sklearn", "lightgbm", "scipy", "src"}
    assert imported_roots.isdisjoint(forbidden), (
        f"app/streamlit_app.py must not import runtime git/model modules: "
        f"{imported_roots.intersection(forbidden)}"
    )
