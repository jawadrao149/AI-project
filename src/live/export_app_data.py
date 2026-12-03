"""
Phase 9 Stage 1: Dashboard Snapshot Exporter (`python -m src.live.export_app_data`).

Reads:
- `data/live/forward_predictions/batch_*.csv`
- `data/live/results_2026_27.parquet`
- `data/interim/matches_core.parquet`
- `data/predictions/final_ladder.parquet` (read-only, to compute headline `max_prob` terciles)
- Scorer logic imported directly from `src/live/score.py` (never duplicated)

Writes small static snapshot files to `app/data/`:
- `app/data/upcoming.csv`: latest prediction batch (pre-kickoff fields + derived display
  columns only; never contains match outcome columns such as `FTR`, `FTHG`, `FTAG`).
- `app/data/forward_scores.json`: verified and unverified batches, per-batch and cumulative
  RPS, log loss, Brier score, accuracy with 95% Wilson interval, Bet365 comparison from
  captured pre-match odds, and match counts.
- `app/data/meta.json`: `generated_at`, commit hash of the batch, per-batch verified /
  unverified status computed at export time via `src.live.score`, confidence terciles,
  and an `as_of_utc` timestamp.

The Streamlit dashboard reads ONLY `app/data/` and `app/evidence_numbers.json` and never
requires git history, model fitting, or raw odds as model inputs at runtime.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.evaluation.benchmarks import compute_implied_probabilities
from src.experiments.run_final import CORE_PATH
from src.live.fetch import OUTCOME_FORBIDDEN_COLUMNS, RESULTS_2026_27_PARQUET
from src.live.predict import BATCH_CSV_COLUMNS, FORWARD_PREDICTIONS_DIR
from src.live.score import (
    parse_kickoff_utc,
    score_forward_predictions,
    verify_batch_commit_before_kickoff,
)

APP_DATA_DIR = Path("app/data")
FINAL_LADDER_PATH = Path("data/predictions/final_ladder.parquet")
UK_TZ = ZoneInfo("Europe/London")

UPCOMING_DERIVED_COLUMNS: list[str] = [
    "kickoff_uk",
    "most_likely",
    "confidence_label",
    "b365_pH",
    "b365_pD",
    "b365_pA",
]
UPCOMING_CSV_COLUMNS: list[str] = list(BATCH_CSV_COLUMNS) + UPCOMING_DERIVED_COLUMNS


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats and numpy scalars into strict RFC 8259 JSON values."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    return obj


def get_first_git_commit_hash(
    batch_file_path: str | Path,
    repo_root: str | Path = ".",
) -> str | None:
    """
    Return the full git commit SHA of the earliest commit adding `batch_file_path`
    (`git log --diff-filter=A --format=%H -- <file>`, last non-empty line), or `None`
    if uncommitted.
    """
    root = Path(repo_root).resolve()
    bp = Path(batch_file_path).resolve()
    try:
        rel_path = bp.relative_to(root).as_posix()
    except ValueError:
        rel_path = str(batch_file_path)

    res = subprocess.run(
        ["git", "log", "--diff-filter=A", "--format=%H", "--", rel_path],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return None
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    if not lines:
        return None
    return lines[-1]


def compute_final_test_confidence_terciles(
    final_ladder_path: str | Path = FINAL_LADDER_PATH,
) -> dict[str, Any]:
    """
    Compute the 1/3 and 2/3 tercile thresholds of `max_prob = max(pH, pD, pA)` from the
    locked final-test headline (`ensemble / simple_average`) in `final_ladder.parquet`.
    """
    p = Path(final_ladder_path)
    if not p.exists():
        raise FileNotFoundError(
            f"Final-test ladder predictions not found at {p}. Cannot compute confidence terciles."
        )
    df = pd.read_parquet(p)
    head = df[(df["model"] == "ensemble") & (df["kernel"] == "simple_average")]
    if head.empty:
        raise ValueError(
            f"No rows for model='ensemble', kernel='simple_average' in {p}."
        )
    max_probs = head[["pH", "pD", "pA"]].to_numpy(dtype=np.float64).max(axis=1)
    q33, q67 = np.quantile(max_probs, [1.0 / 3.0, 2.0 / 3.0])
    return {
        "low_upper": float(q33),
        "high_lower": float(q67),
        "n_matches": int(len(max_probs)),
        "source": f"{p.as_posix()} (ensemble / simple_average)",
    }


def classify_confidence(max_prob: float, low_upper: float, high_lower: float) -> str:
    """Assign 'Low', 'Medium', or 'High' using the final-test `max_prob` terciles."""
    if max_prob < low_upper:
        return "Low"
    if max_prob < high_lower:
        return "Medium"
    return "High"


def format_kickoff_uk(date_val: Any, time_val: Any = "") -> str:
    """
    Format a fixture's UTC kickoff date/time in UK time (`Europe/London`, GMT/BST)
    and explicitly state UK time.
    """
    d_str = pd.to_datetime(date_val).strftime("%Y-%m-%d")
    t_str = "" if time_val is None or pd.isna(time_val) else str(time_val).strip()
    if not t_str:
        return f"{d_str} (time TBA, UK time)"
    kickoff_utc = parse_kickoff_utc(date_val, t_str)
    kickoff_uk = kickoff_utc.astimezone(UK_TZ)
    tz_abbr = kickoff_uk.strftime("%Z") or "UK"
    return f"{kickoff_uk.strftime('%Y-%m-%d %H:%M')} {tz_abbr} (UK time)"


def _most_likely_code(p_h: float, p_d: float, p_a: float) -> str:
    idx = int(np.argmax([p_h, p_d, p_a]))
    return ("H", "D", "A")[idx]


def _build_upcoming_snapshot_df(
    latest_batch_df: pd.DataFrame | None,
    terciles: dict[str, Any],
) -> pd.DataFrame:
    """
    Build the `app/data/upcoming.csv` DataFrame from the latest batch CSV.
    Strictly excludes all match outcome columns (`FTR`, `FTHG`, `FTAG`, shots).
    """
    if latest_batch_df is None or latest_batch_df.empty:
        return pd.DataFrame(columns=UPCOMING_CSV_COLUMNS)

    df = latest_batch_df.copy()
    forbidden_present = [c for c in OUTCOME_FORBIDDEN_COLUMNS if c in df.columns]
    if forbidden_present:
        raise ValueError(
            f"Latest batch CSV unexpectedly contains outcome columns: {forbidden_present}"
        )

    low_upper = float(terciles["low_upper"])
    high_lower = float(terciles["high_lower"])

    kickoff_uk_list: list[str] = []
    most_likely_list: list[str] = []
    confidence_list: list[str] = []
    b365_ph_list: list[float | None] = []
    b365_pd_list: list[float | None] = []
    b365_pa_list: list[float | None] = []

    for _, row in df.iterrows():
        p_h = float(row["pH"])
        p_d = float(row["pD"])
        p_a = float(row["pA"])
        mp = float(row["max_prob"]) if not pd.isna(row.get("max_prob")) else max(p_h, p_d, p_a)

        kickoff_uk_list.append(format_kickoff_uk(row["date"], row.get("time", "")))
        most_likely_list.append(_most_likely_code(p_h, p_d, p_a))
        confidence_list.append(classify_confidence(mp, low_upper, high_lower))

        b_vals = [row.get("B365H"), row.get("B365D"), row.get("B365A")]
        if all(v is not None and not pd.isna(v) and str(v).strip() != "" for v in b_vals):
            odds_arr = np.array([[float(b_vals[0]), float(b_vals[1]), float(b_vals[2])]], dtype=np.float64)
            q_probs, _ = compute_implied_probabilities(odds_arr)
            b365_ph_list.append(float(q_probs[0, 0]))
            b365_pd_list.append(float(q_probs[0, 1]))
            b365_pa_list.append(float(q_probs[0, 2]))
        else:
            b365_ph_list.append(np.nan)
            b365_pd_list.append(np.nan)
            b365_pa_list.append(np.nan)

    df["kickoff_uk"] = kickoff_uk_list
    df["most_likely"] = most_likely_list
    df["confidence_label"] = confidence_list
    df["b365_pH"] = b365_ph_list
    df["b365_pD"] = b365_pd_list
    df["b365_pA"] = b365_pa_list

    return df[UPCOMING_CSV_COLUMNS]


def export_app_data(
    predictions_dir: str | Path = FORWARD_PREDICTIONS_DIR,
    results_parquet_path: str | Path = RESULTS_2026_27_PARQUET,
    core_path: str | Path = CORE_PATH,
    final_ladder_path: str | Path = FINAL_LADDER_PATH,
    output_dir: str | Path = APP_DATA_DIR,
    repo_root: str | Path = ".",
    seed_path: str | Path = "configs/seed.yaml",
    as_of_utc: str | None = None,
) -> dict[str, Any]:
    """
    Export static dashboard snapshot files (`upcoming.csv`, `forward_scores.json`,
    `meta.json`) to `output_dir`, reusing `src/live/score.py` for all batch verification
    and scoring calculations.
    """
    now_iso = as_of_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_dir = Path(predictions_dir)
    batch_files = sorted(pred_dir.glob("batch_*.csv")) if pred_dir.exists() else []

    terciles = compute_final_test_confidence_terciles(final_ladder_path=final_ladder_path)

    # Reuse src.live.score.score_forward_predictions directly via a temporary report file
    # so we do not duplicate scoring/verification logic and do not mutate reports/forward_report.md.
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_report = Path(tmp_dir) / "forward_report_tmp.md"
        score_res = score_forward_predictions(
            predictions_dir=pred_dir,
            results_parquet_path=results_parquet_path,
            core_path=core_path,
            report_path=tmp_report,
            repo_root=repo_root,
            seed_path=seed_path,
        )

    res_p = Path(results_parquet_path)
    if res_p.exists():
        results_df = pd.read_parquet(res_p)
        played_mask = results_df["FTR"].astype(str).isin(["H", "D", "A"]) if "FTR" in results_df.columns else pd.Series(dtype=bool)
        n_total_played_season = int(played_mask.sum()) if len(results_df) > 0 else 0
    else:
        n_total_played_season = 0

    # Collect per-batch provenance metadata from each batch CSV + git commit hash
    batch_csv_meta: dict[str, dict[str, Any]] = {}
    latest_batch_df: pd.DataFrame | None = None
    latest_batch_file: Path | None = None
    latest_batch_id: str | None = None

    for bf in batch_files:
        bdf = pd.read_csv(bf)
        b_id = str(bdf["batch_id"].iloc[0]) if (not bdf.empty and "batch_id" in bdf.columns) else bf.stem
        gen_at = str(bdf["generated_at_utc"].iloc[0]) if (not bdf.empty and "generated_at_utc" in bdf.columns) else None
        c_hash = str(bdf["commit_hash"].iloc[0]) if (not bdf.empty and "commit_hash" in bdf.columns) else None
        first_git_hash = get_first_git_commit_hash(bf, repo_root=repo_root)
        batch_csv_meta[b_id] = {
            "batch_id": b_id,
            "generated_at": gen_at,
            "commit_hash": c_hash,
            "first_git_commit_hash": first_git_hash,
        }
        latest_batch_df = bdf
        latest_batch_file = bf
        latest_batch_id = b_id

    # Build verified and unverified batch lists using the exact outputs of score_forward_predictions
    verified_batches_out: list[dict[str, Any]] = []
    unverified_batches_out: list[dict[str, Any]] = []
    all_batches_status: list[dict[str, Any]] = []

    per_batch_metrics = score_res["per_batch_metrics"]

    for vb in score_res["verified_batches"]:
        b_id = str(vb["batch_id"])
        extra = batch_csv_meta.get(b_id, {})
        b_metrics = per_batch_metrics.get(b_id, {})
        entry = {
            "batch_id": b_id,
            "generated_at": extra.get("generated_at"),
            "commit_hash": extra.get("commit_hash"),
            "first_git_commit_hash": extra.get("first_git_commit_hash"),
            "n_fixtures": int(vb["n_fixtures"]),
            "n_played": int(vb["n_played"]),
            "verified": True,
            "status": "verified",
            "first_commit_utc": vb["first_commit_utc"],
            "earliest_kickoff_utc": vb["earliest_kickoff_utc"],
            "reason": vb["reason"],
            "metrics": b_metrics,
        }
        verified_batches_out.append(entry)
        all_batches_status.append({k: v for k, v in entry.items() if k != "metrics"})

    for ub in score_res["unverified_batches"]:
        b_id = str(ub["batch_id"])
        extra = batch_csv_meta.get(b_id, {})
        # Explicitly exclude any scored metrics / outcome data for unverified batches
        entry = {
            "batch_id": b_id,
            "generated_at": extra.get("generated_at"),
            "commit_hash": extra.get("commit_hash"),
            "first_git_commit_hash": extra.get("first_git_commit_hash"),
            "n_fixtures": int(ub["n_fixtures"]),
            "n_played": int(ub["n_played"]),
            "verified": False,
            "status": "unverified",
            "first_commit_utc": ub["first_commit_utc"],
            "earliest_kickoff_utc": ub["earliest_kickoff_utc"],
            "reason": ub["reason"],
        }
        unverified_batches_out.append(entry)
        all_batches_status.append(dict(entry))

    all_batches_status.sort(key=lambda x: str(x["batch_id"]))

    cumulative_metrics = score_res["cumulative_metrics"]
    bootstrap_b365 = score_res["bootstrap_headline_vs_b365"]
    n_verified_matches_scored = int(cumulative_metrics.get("headline", {}).get("n_matches", 0))

    forward_scores_payload = _sanitize_json({
        "as_of_utc": now_iso,
        "n_total_played_season": n_total_played_season,
        "n_verified_batches": len(verified_batches_out),
        "n_unverified_batches": len(unverified_batches_out),
        "n_verified_matches_scored": n_verified_matches_scored,
        "verified_batches": verified_batches_out,
        "unverified_batches": unverified_batches_out,
        "cumulative_metrics": cumulative_metrics,
        "bet365_comparison": {
            "headline": cumulative_metrics.get("headline", {}),
            "bet365": cumulative_metrics.get("bet365", {}),
            "bootstrap_headline_minus_bet365_rps": bootstrap_b365,
        },
    })

    # Latest batch status for meta.json
    latest_status_by_id = {b["batch_id"]: b for b in all_batches_status}
    if latest_batch_id is not None and latest_batch_id in latest_status_by_id:
        lb = latest_status_by_id[latest_batch_id]
        latest_verified = bool(lb["verified"])
        latest_status = str(lb["status"])
        latest_reason = str(lb["reason"])
        latest_gen_at = lb.get("generated_at")
        latest_commit = lb.get("commit_hash")
        latest_git_commit = lb.get("first_git_commit_hash")
        latest_first_commit_utc = lb.get("first_commit_utc")
        latest_earliest_kickoff_utc = lb.get("earliest_kickoff_utc")
        latest_n_fixtures = int(lb["n_fixtures"])
        latest_n_played = int(lb["n_played"])
        latest_n_unplayed = max(0, latest_n_fixtures - latest_n_played)
    elif latest_batch_file is not None and latest_batch_df is not None:
        v_info = verify_batch_commit_before_kickoff(latest_batch_df, latest_batch_file, repo_root=repo_root)
        latest_verified = bool(v_info["verified"])
        latest_status = "verified" if latest_verified else "unverified"
        latest_reason = str(v_info["reason"])
        latest_gen_at = None
        latest_commit = None
        latest_git_commit = get_first_git_commit_hash(latest_batch_file, repo_root=repo_root)
        latest_first_commit_utc = v_info["first_commit_utc"]
        latest_earliest_kickoff_utc = v_info["earliest_kickoff_utc"]
        latest_n_fixtures = int(len(latest_batch_df))
        latest_n_played = 0
        latest_n_unplayed = latest_n_fixtures
    else:
        latest_verified = None
        latest_status = "none"
        latest_reason = "No forward-prediction batch files found."
        latest_gen_at = None
        latest_commit = None
        latest_git_commit = None
        latest_first_commit_utc = None
        latest_earliest_kickoff_utc = None
        latest_n_fixtures = 0
        latest_n_played = 0
        latest_n_unplayed = 0

    meta_payload = _sanitize_json({
        "as_of_utc": now_iso,
        "latest_batch_id": latest_batch_id,
        "generated_at": latest_gen_at,
        "commit_hash": latest_commit,
        "latest_batch_git_commit_hash": latest_git_commit,
        "latest_batch_first_commit_utc": latest_first_commit_utc,
        "latest_batch_earliest_kickoff_utc": latest_earliest_kickoff_utc,
        "latest_batch_verified": latest_verified,
        "latest_batch_status": latest_status,
        "latest_batch_reason": latest_reason,
        "latest_batch_n_fixtures": latest_n_fixtures,
        "latest_batch_n_played": latest_n_played,
        "latest_batch_n_unplayed": latest_n_unplayed,
        "confidence_terciles": terciles,
        "batches": all_batches_status,
    })

    # Write upcoming.csv (strictly pre-kickoff prediction columns only)
    upcoming_df = _build_upcoming_snapshot_df(latest_batch_df, terciles)
    upcoming_path = out_dir / "upcoming.csv"
    forward_scores_path = out_dir / "forward_scores.json"
    meta_path = out_dir / "meta.json"

    upcoming_df.to_csv(upcoming_path, index=False)
    forward_scores_path.write_text(
        json.dumps(forward_scores_payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    meta_path.write_text(
        json.dumps(meta_payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"[EXPORT APP DATA] Wrote {upcoming_path} ({len(upcoming_df)} row(s)), "
        f"{forward_scores_path} ({len(verified_batches_out)} verified / "
        f"{len(unverified_batches_out)} unverified batch(es), {n_verified_matches_scored} scored match(es)), "
        f"and {meta_path}."
    )

    return {
        "upcoming_path": upcoming_path,
        "forward_scores_path": forward_scores_path,
        "meta_path": meta_path,
        "upcoming_df": upcoming_df,
        "forward_scores": forward_scores_payload,
        "meta": meta_payload,
    }


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Export static dashboard snapshots to app/data/ for the Streamlit app."
    )
    parser.add_argument(
        "--predictions-dir",
        type=str,
        default=str(FORWARD_PREDICTIONS_DIR),
        help="Directory containing batch_YYYYMMDD.csv files.",
    )
    parser.add_argument(
        "--results-path",
        type=str,
        default=str(RESULTS_2026_27_PARQUET),
        help="Path to played 2026/27 results parquet.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(APP_DATA_DIR),
        help="Target directory for app snapshot files (default: app/data).",
    )
    args = parser.parse_args(argv)
    return export_app_data(
        predictions_dir=args.predictions_dir,
        results_parquet_path=args.results_path,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
