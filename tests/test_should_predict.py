"""
Unit and CLI tests for `src/live/should_predict.py` and the daily schedule /
pre-prediction gate in `.github/workflows/forward.yml`.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from src.live.fetch import UPCOMING_FIXTURE_COLUMNS
from src.live.should_predict import (
    evaluate_should_predict,
    main,
    parse_fixture_kickoff_utc,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FORWARD_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "forward.yml"


def _write_fixtures(path: Path, rows: list[dict[str, Any]]) -> Path:
    if not rows:
        df = pd.DataFrame(columns=UPCOMING_FIXTURE_COLUMNS)
    else:
        full_rows = []
        for idx, r in enumerate(rows):
            full_rows.append({
                "match_id": r.get("match_id", f"EPL_2627_FIX_{idx}"),
                "season": r.get("season", "2026/27"),
                "Date": pd.Timestamp(r["Date"]),
                "Time": r.get("Time", ""),
                "HomeTeam": r.get("HomeTeam", "Arsenal"),
                "AwayTeam": r.get("AwayTeam", "Chelsea"),
                "B365H": r.get("B365H", 2.0),
                "B365D": r.get("B365D", 3.5),
                "B365A": r.get("B365A", 3.6),
            })
        df = pd.DataFrame(full_rows)[UPCOMING_FIXTURE_COLUMNS]
    df.to_parquet(path, index=False)
    return path


def test_before_60_minute_boundary_allows_predict(tmp_path: Path) -> None:
    """More than 60 minutes before earliest kickoff (e.g. 61 min) allows prediction."""
    fix_path = _write_fixtures(
        tmp_path / "fixtures_upcoming.parquet",
        [{"Date": "2026-12-05", "Time": "15:00"}],
    )
    preds_dir = tmp_path / "forward_predictions"
    preds_dir.mkdir()

    # 13:59 UTC is 61 minutes before 15:00 GMT (UTC+0)
    res = evaluate_should_predict(
        fixtures_parquet_path=fix_path,
        predictions_dir=preds_dir,
        now_utc=datetime(2026, 12, 5, 13, 59, 0, tzinfo=timezone.utc),
    )
    assert res["should_predict"] is True
    assert res["batch_date"] == "2026-12-05"
    assert res["batch_id"] == "batch_20261205"
    assert res["earliest_kickoff_utc"] == "2026-12-05T15:00:00Z"
    assert pytest.approx(res["lead_minutes"], abs=1e-6) == 61.0


def test_at_exact_60_minute_boundary_allows_predict(tmp_path: Path) -> None:
    """Exactly 60 minutes before earliest kickoff is NOT less than 60 min, so allows prediction."""
    fix_path = _write_fixtures(
        tmp_path / "fixtures_upcoming.parquet",
        [{"Date": "2026-12-05", "Time": "15:00"}],
    )
    preds_dir = tmp_path / "forward_predictions"
    preds_dir.mkdir()

    # 14:00:00 UTC is exactly 60 minutes before 15:00:00 GMT (UTC+0)
    res = evaluate_should_predict(
        fixtures_parquet_path=fix_path,
        predictions_dir=preds_dir,
        now_utc=datetime(2026, 12, 5, 14, 0, 0, tzinfo=timezone.utc),
    )
    assert res["should_predict"] is True
    assert pytest.approx(res["lead_minutes"], abs=1e-6) == 60.0


def test_after_60_minute_boundary_and_past_refuses_predict(tmp_path: Path) -> None:
    """Less than 60 minutes before kickoff (59m59s, 30m) or already in the past refuses."""
    fix_path = _write_fixtures(
        tmp_path / "fixtures_upcoming.parquet",
        [{"Date": "2026-12-05", "Time": "15:00"}],
    )
    preds_dir = tmp_path / "forward_predictions"
    preds_dir.mkdir()

    # 59 min 59 sec before kickoff (1 second past the 60-minute cutoff)
    res_just_after = evaluate_should_predict(
        fixtures_parquet_path=fix_path,
        predictions_dir=preds_dir,
        now_utc=datetime(2026, 12, 5, 14, 0, 1, tzinfo=timezone.utc),
    )
    assert res_just_after["should_predict"] is False
    assert "less than" in res_just_after["reason"].lower() or "< 60" in res_just_after["reason"]

    # 30 minutes before kickoff
    res_30m = evaluate_should_predict(
        fixtures_parquet_path=fix_path,
        predictions_dir=preds_dir,
        now_utc=datetime(2026, 12, 5, 14, 30, 0, tzinfo=timezone.utc),
    )
    assert res_30m["should_predict"] is False

    # Already in the past (15 minutes after kickoff)
    res_past = evaluate_should_predict(
        fixtures_parquet_path=fix_path,
        predictions_dir=preds_dir,
        now_utc=datetime(2026, 12, 5, 15, 15, 0, tzinfo=timezone.utc),
    )
    assert res_past["should_predict"] is False
    assert "past" in res_past["reason"].lower()

    # Ensure no batch file was written
    assert list(preds_dir.glob("batch_*.csv")) == []


def test_missing_time_treated_as_0000_utc(tmp_path: Path) -> None:
    """Missing/empty/NaN Time is treated as 00:00:00 UTC (even on a summer BST date)."""
    # Summer date with missing Time must still be 00:00:00 UTC (NOT 23:00 previous day UTC)
    assert parse_fixture_kickoff_utc("2026-08-15", "") == datetime(2026, 8, 15, 0, 0, 0, tzinfo=timezone.utc)
    assert parse_fixture_kickoff_utc("2026-08-15", None) == datetime(2026, 8, 15, 0, 0, 0, tzinfo=timezone.utc)
    assert parse_fixture_kickoff_utc("2026-12-05", float("nan")) == datetime(2026, 12, 5, 0, 0, 0, tzinfo=timezone.utc)

    fix_path = _write_fixtures(
        tmp_path / "fixtures_upcoming.parquet",
        [{"Date": "2026-08-15", "Time": ""}],
    )
    preds_dir = tmp_path / "forward_predictions"
    preds_dir.mkdir()

    # 23:00 UTC on 2026-08-14 is exactly 60 minutes before 2026-08-15T00:00:00Z -> allow
    res_allow = evaluate_should_predict(
        fixtures_parquet_path=fix_path,
        predictions_dir=preds_dir,
        now_utc=datetime(2026, 8, 14, 23, 0, 0, tzinfo=timezone.utc),
    )
    assert res_allow["should_predict"] is True
    assert res_allow["earliest_kickoff_utc"] == "2026-08-15T00:00:00Z"

    # 23:01 UTC on 2026-08-14 is 59 minutes before 2026-08-15T00:00:00Z -> refuse
    res_refuse = evaluate_should_predict(
        fixtures_parquet_path=fix_path,
        predictions_dir=preds_dir,
        now_utc=datetime(2026, 8, 14, 23, 1, 0, tzinfo=timezone.utc),
    )
    assert res_refuse["should_predict"] is False


def test_summer_date_bst_conversion(tmp_path: Path) -> None:
    """Summer UK fixture time (BST = UTC+1) converts to UTC 1 hour earlier."""
    # 2026-08-15 is in British Summer Time (UTC+1): 15:00 UK -> 14:00 UTC
    kickoff_utc = parse_fixture_kickoff_utc("2026-08-15", "15:00")
    assert kickoff_utc == datetime(2026, 8, 15, 14, 0, 0, tzinfo=timezone.utc)

    fix_path = _write_fixtures(
        tmp_path / "fixtures_upcoming.parquet",
        [{"Date": "2026-08-15", "Time": "15:00"}],
    )
    preds_dir = tmp_path / "forward_predictions"
    preds_dir.mkdir()

    # 13:00 UTC is 60 minutes before 14:00 UTC -> allow
    res_allow = evaluate_should_predict(
        fixtures_parquet_path=fix_path,
        predictions_dir=preds_dir,
        now_utc=datetime(2026, 8, 15, 13, 0, 0, tzinfo=timezone.utc),
    )
    assert res_allow["should_predict"] is True
    assert res_allow["earliest_kickoff_utc"] == "2026-08-15T14:00:00Z"

    # 13:01 UTC is 59 minutes before 14:00 UTC -> refuse (would wrongly pass if BST were ignored!)
    res_refuse = evaluate_should_predict(
        fixtures_parquet_path=fix_path,
        predictions_dir=preds_dir,
        now_utc=datetime(2026, 8, 15, 13, 1, 0, tzinfo=timezone.utc),
    )
    assert res_refuse["should_predict"] is False


def test_winter_date_gmt_conversion(tmp_path: Path) -> None:
    """Winter UK fixture time (GMT = UTC+0) converts directly to the same UTC clock time."""
    # 2026-12-19 is in Greenwich Mean Time (UTC+0): 12:30 UK -> 12:30 UTC
    kickoff_utc = parse_fixture_kickoff_utc("2026-12-19", "12:30")
    assert kickoff_utc == datetime(2026, 12, 19, 12, 30, 0, tzinfo=timezone.utc)

    fix_path = _write_fixtures(
        tmp_path / "fixtures_upcoming.parquet",
        [{"Date": "2026-12-19", "Time": "12:30"}],
    )
    preds_dir = tmp_path / "forward_predictions"
    preds_dir.mkdir()

    # 11:30 UTC is 60 minutes before 12:30 UTC -> allow
    res_allow = evaluate_should_predict(
        fixtures_parquet_path=fix_path,
        predictions_dir=preds_dir,
        now_utc=datetime(2026, 12, 19, 11, 30, 0, tzinfo=timezone.utc),
    )
    assert res_allow["should_predict"] is True
    assert res_allow["earliest_kickoff_utc"] == "2026-12-19T12:30:00Z"

    # 11:31 UTC is 59 minutes before 12:30 UTC -> refuse
    res_refuse = evaluate_should_predict(
        fixtures_parquet_path=fix_path,
        predictions_dir=preds_dir,
        now_utc=datetime(2026, 12, 19, 11, 31, 0, tzinfo=timezone.utc),
    )
    assert res_refuse["should_predict"] is False


def test_no_fixtures_refuses_and_exits_zero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Empty or missing fixtures_upcoming.parquet refuses cleanly and exits 0."""
    preds_dir = tmp_path / "forward_predictions"
    preds_dir.mkdir()

    # Case 1: Empty parquet
    empty_path = _write_fixtures(tmp_path / "empty.parquet", [])
    gh_out = tmp_path / "gh_out_empty.txt"
    rc_empty = main([
        "--fixtures-path", str(empty_path),
        "--predictions-dir", str(preds_dir),
        "--now-utc", "2026-12-04T09:00:00Z",
        "--github-output", str(gh_out),
    ])
    assert rc_empty == 0
    captured = capsys.readouterr().out
    assert "decision=SKIP" in captured
    assert "should_predict=false" in gh_out.read_text(encoding="utf-8")

    # Case 2: Missing parquet file
    rc_missing = main([
        "--fixtures-path", str(tmp_path / "does_not_exist.parquet"),
        "--predictions-dir", str(preds_dir),
        "--now-utc", "2026-12-04T09:00:00Z",
    ])
    assert rc_missing == 0
    assert "decision=SKIP" in capsys.readouterr().out


def test_existing_batch_refuses_and_exits_zero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """If batch_YYYYMMDD.csv already exists, refuse cleanly (exit 0) and leave file untouched."""
    fix_path = _write_fixtures(
        tmp_path / "fixtures_upcoming.parquet",
        [{"Date": "2026-12-05", "Time": "15:00"}],
    )
    preds_dir = tmp_path / "forward_predictions"
    preds_dir.mkdir()
    existing_batch = preds_dir / "batch_20261205.csv"
    original_content = "existing-sentinel-content\n"
    existing_batch.write_text(original_content, encoding="utf-8")

    gh_out = tmp_path / "gh_out_existing.txt"
    rc = main([
        "--fixtures-path", str(fix_path),
        "--predictions-dir", str(preds_dir),
        "--now-utc", "2026-12-04T09:00:00Z",
        "--github-output", str(gh_out),
    ])
    assert rc == 0
    out_text = capsys.readouterr().out
    assert "decision=SKIP" in out_text
    assert "already exists" in out_text
    assert "should_predict=false" in gh_out.read_text(encoding="utf-8")
    assert existing_batch.read_text(encoding="utf-8") == original_content


def test_cli_allows_predict_writes_github_output_and_workflow_daily_schedule(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI outputs PREDICT + batch metadata, and forward.yml uses daily 09:00/15:00 UTC + should_predict."""
    fix_path = _write_fixtures(
        tmp_path / "fixtures_upcoming.parquet",
        [
            {"Date": "2026-12-06", "Time": "16:30", "HomeTeam": "Liverpool", "AwayTeam": "Everton"},
            {"Date": "2026-12-05", "Time": "12:30", "HomeTeam": "Arsenal", "AwayTeam": "Chelsea"},
        ],
    )
    preds_dir = tmp_path / "forward_predictions"
    preds_dir.mkdir()
    gh_out = tmp_path / "gh_out_ok.txt"

    rc = main([
        "--fixtures-path", str(fix_path),
        "--predictions-dir", str(preds_dir),
        "--now-utc", "2026-12-05T09:00:00Z",
        "--github-output", str(gh_out),
    ])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "decision=PREDICT" in stdout
    assert "batch_date=2026-12-05" in stdout
    gh_text = gh_out.read_text(encoding="utf-8")
    assert "should_predict=true" in gh_text
    assert "batch_date=2026-12-05" in gh_text
    assert "batch_id=batch_20261205" in gh_text

    # Verify .github/workflows/forward.yml schedules daily 09:00 & 15:00 UTC and calls src.live.should_predict
    wf_raw = FORWARD_WORKFLOW.read_text(encoding="utf-8")
    wf = yaml.safe_load(wf_raw)
    on_block = wf.get("on", wf.get(True, {}))
    crons = [item["cron"] for item in on_block["schedule"]]
    assert "0 9 * * *" in crons
    assert "0 15 * * *" in crons
    assert "0 9 * * 5" not in crons
    assert "0 15 * * 5" not in crons
    assert "python -m src.live.should_predict" in wf_raw
