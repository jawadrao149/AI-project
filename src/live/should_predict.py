"""
Pre-prediction gate for the automated live forward-test workflow
(`python -m src.live.should_predict`).

Reads `data/live/fixtures_upcoming.parquet` and decides, based on the earliest
upcoming kickoff, whether the workflow should run `src.live.predict`:
- Refuses (exit 0 with a clear log line, no batch written) if:
  1. `fixtures_upcoming.parquet` does not exist or contains no fixtures.
  2. `data/live/forward_predictions/batch_YYYYMMDD.csv` for the earliest upcoming
     fixture date already exists (append-only; never overwritten).
  3. The earliest upcoming kickoff is already in the past or less than 60 minutes
     after the current UTC time.
- Kickoff times in `fixtures_upcoming.parquet` are UK local time (`Europe/London`)
  and are converted to UTC accounting for GMT/BST daylight saving transitions.
- A missing/empty `Time` value is treated as `00:00:00 UTC` of that fixture's date.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence
from zoneinfo import ZoneInfo

import pandas as pd

from src.live.fetch import FIXTURES_UPCOMING_PARQUET
from src.live.predict import FORWARD_PREDICTIONS_DIR

UK_TZ = ZoneInfo("Europe/London")
DEFAULT_MIN_LEAD_MINUTES = 60


def parse_fixture_kickoff_utc(date_val: Any, time_val: Any = "") -> datetime:
    """
    Convert a fixture row's `(Date, Time)` to a timezone-aware UTC `datetime`.

    - If `time_val` is present (`HH:MM` or `HH:MM:SS`), interpret it as UK local time
      (`Europe/London`, handling GMT and BST daylight saving) and convert to UTC.
    - If `time_val` is missing, NaN, empty, or not a valid clock time, treat it as
      `00:00:00 UTC` of that date.
    """
    dt_day = pd.to_datetime(date_val)
    year, month, day = int(dt_day.year), int(dt_day.month), int(dt_day.day)

    t_str = "" if time_val is None or pd.isna(time_val) else str(time_val).strip()
    if t_str:
        parts = t_str.split(":")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            hour = int(parts[0])
            minute = int(parts[1])
            second = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 0
            local_uk = datetime(year, month, day, hour, minute, second, tzinfo=UK_TZ)
            return local_uk.astimezone(timezone.utc)

    return datetime(year, month, day, 0, 0, 0, tzinfo=timezone.utc)


def evaluate_should_predict(
    fixtures_parquet_path: str | Path = FIXTURES_UPCOMING_PARQUET,
    predictions_dir: str | Path = FORWARD_PREDICTIONS_DIR,
    now_utc: datetime | None = None,
    min_lead_minutes: int = DEFAULT_MIN_LEAD_MINUTES,
) -> dict[str, Any]:
    """
    Evaluate whether a new pre-kickoff forward-prediction batch should be generated.

    Returns a dictionary containing:
      - `should_predict`: bool
      - `batch_date`: str | None (`YYYY-MM-DD`)
      - `batch_id`: str | None (`batch_YYYYMMDD`)
      - `earliest_kickoff_utc`: str | None (ISO-8601 UTC)
      - `now_utc`: str (ISO-8601 UTC)
      - `lead_minutes`: float | None
      - `reason`: str
    """
    if now_utc is None:
        now_dt = datetime.now(timezone.utc)
    elif now_utc.tzinfo is None:
        now_dt = now_utc.replace(tzinfo=timezone.utc)
    else:
        now_dt = now_utc.astimezone(timezone.utc)
    now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    fix_path = Path(fixtures_parquet_path)
    if not fix_path.exists():
        return {
            "should_predict": False,
            "batch_date": None,
            "batch_id": None,
            "earliest_kickoff_utc": None,
            "now_utc": now_iso,
            "lead_minutes": None,
            "reason": f"Fixtures file {fix_path} does not exist; skipping prediction.",
        }

    df = pd.read_parquet(fix_path)
    if df.empty:
        return {
            "should_predict": False,
            "batch_date": None,
            "batch_id": None,
            "earliest_kickoff_utc": None,
            "now_utc": now_iso,
            "lead_minutes": None,
            "reason": f"No upcoming fixtures in {fix_path}; skipping prediction.",
        }

    earliest_date_str = pd.to_datetime(df["Date"]).min().strftime("%Y-%m-%d")
    batch_id = f"batch_{earliest_date_str.replace('-', '')}"
    batch_file = Path(predictions_dir) / f"{batch_id}.csv"

    kickoffs_utc = [
        parse_fixture_kickoff_utc(row["Date"], row.get("Time", ""))
        for _, row in df.iterrows()
    ]
    earliest_kickoff = min(kickoffs_utc)
    earliest_kickoff_iso = earliest_kickoff.strftime("%Y-%m-%dT%H:%M:%SZ")
    lead_delta = earliest_kickoff - now_dt
    lead_minutes = lead_delta.total_seconds() / 60.0

    if batch_file.exists():
        return {
            "should_predict": False,
            "batch_date": earliest_date_str,
            "batch_id": batch_id,
            "earliest_kickoff_utc": earliest_kickoff_iso,
            "now_utc": now_iso,
            "lead_minutes": lead_minutes,
            "reason": (
                f"Batch file {batch_file} already exists (append-only, never overwritten); "
                "skipping prediction."
            ),
        }

    if lead_delta <= timedelta(0):
        return {
            "should_predict": False,
            "batch_date": earliest_date_str,
            "batch_id": batch_id,
            "earliest_kickoff_utc": earliest_kickoff_iso,
            "now_utc": now_iso,
            "lead_minutes": lead_minutes,
            "reason": (
                f"Refusing to predict: earliest kickoff ({earliest_kickoff_iso}) is already "
                f"in the past or underway (now UTC: {now_iso})."
            ),
        }

    min_lead_delta = timedelta(minutes=min_lead_minutes)
    if lead_delta < min_lead_delta:
        return {
            "should_predict": False,
            "batch_date": earliest_date_str,
            "batch_id": batch_id,
            "earliest_kickoff_utc": earliest_kickoff_iso,
            "now_utc": now_iso,
            "lead_minutes": lead_minutes,
            "reason": (
                f"Refusing to predict: earliest kickoff ({earliest_kickoff_iso}) is only "
                f"{lead_minutes:.1f} minutes away (< {min_lead_minutes} minutes required; "
                f"now UTC: {now_iso})."
            ),
        }

    return {
        "should_predict": True,
        "batch_date": earliest_date_str,
        "batch_id": batch_id,
        "earliest_kickoff_utc": earliest_kickoff_iso,
        "now_utc": now_iso,
        "lead_minutes": lead_minutes,
        "reason": (
            f"Proceeding to predict {batch_id} ({len(df)} upcoming fixture(s)); "
            f"earliest kickoff ({earliest_kickoff_iso}) is {lead_minutes:.1f} minutes away "
            f"(>= {min_lead_minutes} minutes; now UTC: {now_iso})."
        ),
    }


def _parse_iso_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _write_github_output(gh_output_path: str | Path, decision: dict[str, Any]) -> None:
    lines = [
        f"should_predict={'true' if decision['should_predict'] else 'false'}",
    ]
    if decision.get("batch_date"):
        lines.append(f"batch_date={decision['batch_date']}")
    if decision.get("batch_id"):
        lines.append(f"batch_id={decision['batch_id']}")
    if decision.get("earliest_kickoff_utc"):
        lines.append(f"earliest_kickoff_utc={decision['earliest_kickoff_utc']}")
    with open(gh_output_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Decide whether to generate a new forward-prediction batch based on "
            "fixtures_upcoming.parquet, existing batch files, and the 60-minute kickoff buffer."
        )
    )
    parser.add_argument(
        "--fixtures-path",
        type=str,
        default=str(FIXTURES_UPCOMING_PARQUET),
        help="Path to fixtures_upcoming.parquet.",
    )
    parser.add_argument(
        "--predictions-dir",
        type=str,
        default=str(FORWARD_PREDICTIONS_DIR),
        help="Directory containing batch_YYYYMMDD.csv files.",
    )
    parser.add_argument(
        "--min-lead-minutes",
        type=int,
        default=DEFAULT_MIN_LEAD_MINUTES,
        help="Minimum minutes required before earliest kickoff (default: 60).",
    )
    parser.add_argument(
        "--now-utc",
        type=str,
        default=None,
        help="Optional ISO-8601 UTC override for current time (testing/debugging).",
    )
    parser.add_argument(
        "--github-output",
        type=str,
        default=None,
        help="Optional path to GitHub Actions GITHUB_OUTPUT file.",
    )
    args = parser.parse_args(argv)

    now_dt = _parse_iso_utc(args.now_utc) if args.now_utc else None
    decision = evaluate_should_predict(
        fixtures_parquet_path=args.fixtures_path,
        predictions_dir=args.predictions_dir,
        now_utc=now_dt,
        min_lead_minutes=args.min_lead_minutes,
    )

    tag = "PREDICT" if decision["should_predict"] else "SKIP"
    print(
        f"[SHOULD PREDICT] decision={tag} "
        f"batch_date={decision['batch_date']} "
        f"batch_id={decision['batch_id']} "
        f"earliest_kickoff_utc={decision['earliest_kickoff_utc']} "
        f"reason={decision['reason']}"
    )

    if args.github_output:
        _write_github_output(args.github_output, decision)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
