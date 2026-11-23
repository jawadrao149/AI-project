"""
Phase 8 Step 3: Exploratory Live Forward-Test Scorer (`python -m src.live.score`).

Responsibilities:
- Does NOT refresh or fetch data itself; reads `data/live/results_2026_27.parquet`
  (after the user re-runs `python -m src.live.fetch`), `data/interim/matches_core.parquet`,
  and all `data/live/forward_predictions/batch_*.csv` files.
- Verifies each batch against git history:
  A batch is "verified" if and only if the earliest git commit containing its file
  (`git log --diff-filter=A --format=%cI -- <file>`, last line) has a UTC timestamp
  strictly earlier than the earliest kickoff timestamp in that batch (using `Time` in
  UTC if available, otherwise `00:00:00 UTC` of the match `date`).
- Reports unverified batches in a separate list and excludes them from the main tables.
- For played matches in verified batches, computes RPS (primary), log loss, Brier score,
  and accuracy (with a 95% Wilson confidence interval) for:
  - Headline (`simple_average`, uncalibrated)
  - Each of the five base learners (`dixon_coles`, `elo`, `logistic_regression`,
    `random_forest`, `lightgbm`)
  - `Bet365` (from the stored captured odds in the batch CSV only, never from later odds)
  - `always_home` (`[1.0, 0.0, 0.0]`)
  - `expanding_class_frequency` (using only strictly earlier matches from
    `matches_core.parquet` + played `results_2026_27.parquet` with `Date < match_date`).
- Reports per-batch and cumulative results, and prints a match-level paired bootstrap
  95% confidence interval (`seed` from `configs/seed.yaml`) of `(headline minus Bet365)`
  RPS only when at least 30 verified matches with captured Bet365 odds are scored,
  otherwise prints `"sample too small for an interval"`.
- Writes `reports/forward_report.md` from computed values only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import subprocess
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.evaluation.baselines import (
    predict_always_home,
    predict_expanding_class_frequency,
)
from src.evaluation.benchmarks import compute_implied_probabilities
from src.evaluation.metrics import (
    accuracy,
    brier_score,
    log_loss,
    ranked_probability_score,
)
from src.evaluation.walkforward import load_seed, paired_bootstrap_ci
from src.experiments.run_final import CORE_PATH
from src.live.fetch import RESULTS_2026_27_PARQUET
from src.live.predict import FORWARD_PREDICTIONS_DIR
from src.models.ensemble import BASE_LEARNER_ORDER

FORWARD_REPORT_PATH = Path("reports/forward_report.md")
FORWARD_PROTOCOL_YAML = Path("configs/live/forward_protocol.yaml")
MIN_MATCHES_FOR_BOOTSTRAP_CI = 30


def wilson_score_interval(
    n_correct: int,
    n_total: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """
    Compute the 95% Wilson score confidence interval `(ci_low, ci_high)` for a binomial
    proportion `p_hat = n_correct / n_total`.
    Returns `(nan, nan)` if `n_total == 0`.
    """
    if n_total <= 0:
        return (float("nan"), float("nan"))
    if n_correct < 0 or n_correct > n_total:
        raise ValueError(f"n_correct ({n_correct}) must lie in [0, n_total ({n_total})].")

    n = float(n_total)
    p_hat = float(n_correct) / n
    z2 = float(z * z)
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half_width = (z * math.sqrt((p_hat * (1.0 - p_hat) / n) + (z2 / (4.0 * n * n)))) / denom
    low = max(0.0, center - half_width)
    high = min(1.0, center + half_width)
    return (float(low), float(high))


def parse_kickoff_utc(date_val: Any, time_val: Any = "") -> datetime:
    """
    Parse a fixture's `(date, time)` into a timezone-aware UTC `datetime`:
    - If `time_val` is a valid `HH:MM` (or `HH:MM:SS`) string, combines `date` and `time`
      in UTC.
    - Otherwise defaults to `00:00:00 UTC` of the match date (so generation and git commit
      must happen at least the day before).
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
            return datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)

    return datetime(year, month, day, 0, 0, 0, tzinfo=timezone.utc)


def get_first_git_commit_utc(
    batch_file_path: str | Path,
    repo_root: str | Path = ".",
) -> datetime | None:
    """
    Query git history for the earliest commit adding `batch_file_path`:
        git log --diff-filter=A --format=%cI -- <file>
    (taking the last non-empty line) and parse it as a timezone-aware UTC `datetime`.
    Returns `None` if the file has not been committed to git.
    """
    root = Path(repo_root).resolve()
    bp = Path(batch_file_path).resolve()
    try:
        rel_path = bp.relative_to(root).as_posix()
    except ValueError:
        rel_path = str(batch_file_path)

    res = subprocess.run(
        ["git", "log", "--diff-filter=A", "--format=%cI", "--", rel_path],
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

    earliest_iso = lines[-1]
    parsed = datetime.fromisoformat(earliest_iso)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def verify_batch_commit_before_kickoff(
    batch_df: pd.DataFrame,
    batch_file_path: str | Path,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    """
    Check whether `batch_file_path` is a verified pre-kickoff batch per
    `configs/live/forward_protocol.yaml`:
    - Computes `earliest_kickoff_utc` across all rows in `batch_df`.
    - Reads `first_commit_utc` from `get_first_git_commit_utc(batch_file_path, repo_root)`.
    - `verified = (first_commit_utc is not None) and (first_commit_utc < earliest_kickoff_utc)`.
    """
    if batch_df.empty:
        return {
            "verified": False,
            "first_commit_utc": None,
            "earliest_kickoff_utc": None,
            "reason": "Batch file is empty.",
        }

    kickoffs = [
        parse_kickoff_utc(row["date"], row.get("time", ""))
        for _, row in batch_df.iterrows()
    ]
    earliest_kickoff = min(kickoffs)
    first_commit = get_first_git_commit_utc(batch_file_path, repo_root=repo_root)

    if first_commit is None:
        return {
            "verified": False,
            "first_commit_utc": None,
            "earliest_kickoff_utc": earliest_kickoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "reason": "Uncommitted: batch file has no git commit history (`git log --diff-filter=A` empty).",
        }

    is_verified = bool(first_commit < earliest_kickoff)
    c_str = first_commit.strftime("%Y-%m-%dT%H:%M:%SZ")
    k_str = earliest_kickoff.strftime("%Y-%m-%dT%H:%M:%SZ")
    if is_verified:
        reason = f"Verified: first git commit ({c_str}) is strictly before earliest kickoff ({k_str})."
    else:
        reason = f"Unverified: first git commit ({c_str}) is NOT strictly before earliest kickoff ({k_str})."

    return {
        "verified": is_verified,
        "first_commit_utc": c_str,
        "earliest_kickoff_utc": k_str,
        "reason": reason,
    }


def _compute_method_metrics(
    probs: np.ndarray,
    y_true: np.ndarray,
) -> dict[str, float]:
    """
    Compute RPS, log loss, Brier score, accuracy, and 95% Wilson accuracy interval
    for a `(N, 3)` probability array against `y_true` (`'H'`, `'D'`, `'A'`).
    """
    n = len(y_true)
    if n == 0:
        return {
            "n_matches": 0,
            "rps": float("nan"),
            "log_loss": float("nan"),
            "brier": float("nan"),
            "accuracy": float("nan"),
            "n_correct": 0,
            "wilson_low": float("nan"),
            "wilson_high": float("nan"),
        }

    rps_val = float(ranked_probability_score(probs, y_true, per_match=False))
    ll_val = float(log_loss(probs, y_true, per_match=False))
    brier_val = float(brier_score(probs, y_true, per_match=False))
    acc_vec = accuracy(probs, y_true, per_match=True)
    n_corr = int(np.round(np.sum(acc_vec)))
    acc_val = float(n_corr) / float(n)
    w_low, w_high = wilson_score_interval(n_corr, n)

    return {
        "n_matches": int(n),
        "rps": rps_val,
        "log_loss": ll_val,
        "brier": brier_val,
        "accuracy": acc_val,
        "n_correct": n_corr,
        "wilson_low": w_low,
        "wilson_high": w_high,
    }


def score_forward_predictions(
    predictions_dir: str | Path = FORWARD_PREDICTIONS_DIR,
    results_parquet_path: str | Path = RESULTS_2026_27_PARQUET,
    core_path: str | Path = CORE_PATH,
    report_path: str | Path = FORWARD_REPORT_PATH,
    repo_root: str | Path = ".",
    seed_path: str | Path = "configs/seed.yaml",
) -> dict[str, Any]:
    """
    Evaluate all saved forward-prediction batches in `predictions_dir` against played
    outcomes in `results_parquet_path` (without refreshing any external data), separating
    verified pre-kickoff batches from unverified batches, and write `reports/forward_report.md`.
    """
    pred_dir = Path(predictions_dir)
    batch_files = sorted(pred_dir.glob("batch_*.csv")) if pred_dir.exists() else []

    matches_core = pd.read_parquet(core_path)
    res_p = Path(results_parquet_path)
    if res_p.exists():
        results_2627 = pd.read_parquet(res_p)
    else:
        results_2627 = pd.DataFrame(columns=matches_core.columns)

    all_played_history = (
        pd.concat([matches_core, results_2627], ignore_index=True)
        if not results_2627.empty
        else matches_core.copy()
    )
    all_played_history["Date"] = pd.to_datetime(all_played_history["Date"])

    ftr_by_match_id: dict[str, str] = {}
    if not results_2627.empty:
        for _, r in results_2627.iterrows():
            if str(r.get("FTR", "")) in ("H", "D", "A"):
                ftr_by_match_id[str(r["match_id"])] = str(r["FTR"])

    verified_batches_meta: list[dict[str, Any]] = []
    unverified_batches_meta: list[dict[str, Any]] = []
    per_batch_metrics: dict[str, dict[str, dict[str, float]]] = {}
    verified_scored_rows: list[pd.DataFrame] = []

    method_keys: list[tuple[str, str]] = [
        ("headline", "Headline Ensemble (`simple_average`, Uncalibrated)"),
        ("dixon_coles", "Base Learner 1: Dixon-Coles (`exp_h1`)"),
        ("elo", "Base Learner 2: Elo + Ordered Logit (`none`)"),
        ("logistic_regression", "Base Learner 3: Logistic Regression (`full_uniform`)"),
        ("random_forest", "Base Learner 4: Random Forest (`full_uniform`)"),
        ("lightgbm", "Base Learner 5: LightGBM (`full_uniform`)"),
        ("bet365", "Benchmark: Bet365 Implied (Captured Pre-Match Odds)"),
        ("always_home", "Baseline: Always Home (`[1, 0, 0]`)"),
        ("expanding_class_frequency", "Baseline: Expanding Class Frequency (`Date < D`)"),
    ]

    for bf in batch_files:
        bdf = pd.read_csv(bf)
        batch_id = str(bdf["batch_id"].iloc[0]) if not bdf.empty and "batch_id" in bdf.columns else bf.stem
        v_info = verify_batch_commit_before_kickoff(bdf, bf, repo_root=repo_root)

        bdf["FTR"] = bdf["match_id"].astype(str).map(ftr_by_match_id)
        played_sub = bdf[bdf["FTR"].isin(["H", "D", "A"])].copy().reset_index(drop=True)

        meta_entry = {
            "batch_id": batch_id,
            "file_path": str(bf),
            "n_fixtures": int(len(bdf)),
            "n_played": int(len(played_sub)),
            "verified": bool(v_info["verified"]),
            "first_commit_utc": v_info["first_commit_utc"],
            "earliest_kickoff_utc": v_info["earliest_kickoff_utc"],
            "reason": v_info["reason"],
        }

        if not v_info["verified"]:
            unverified_batches_meta.append(meta_entry)
            continue

        verified_batches_meta.append(meta_entry)
        if played_sub.empty:
            per_batch_metrics[batch_id] = {}
            continue

        # Attach baseline predictions for played_sub
        target_for_baselines = pd.DataFrame({
            "match_id": played_sub["match_id"].astype(str),
            "season": played_sub["season"].astype(str),
            "Date": pd.to_datetime(played_sub["date"]),
            "HomeTeam": played_sub["home_team"].astype(str),
            "AwayTeam": played_sub["away_team"].astype(str),
        })
        ah_preds = predict_always_home(target_for_baselines)
        ecf_preds = predict_expanding_class_frequency(
            target_for_baselines, history_matches_df=all_played_history
        )
        played_sub["always_home_pH"] = ah_preds["pH"].to_numpy(dtype=np.float64)
        played_sub["always_home_pD"] = ah_preds["pD"].to_numpy(dtype=np.float64)
        played_sub["always_home_pA"] = ah_preds["pA"].to_numpy(dtype=np.float64)
        played_sub["expanding_class_frequency_pH"] = ecf_preds["pH"].to_numpy(dtype=np.float64)
        played_sub["expanding_class_frequency_pD"] = ecf_preds["pD"].to_numpy(dtype=np.float64)
        played_sub["expanding_class_frequency_pA"] = ecf_preds["pA"].to_numpy(dtype=np.float64)

        # Compute Bet365 implied probabilities from captured odds where present
        b365_pH = np.full(len(played_sub), np.nan, dtype=np.float64)
        b365_pD = np.full(len(played_sub), np.nan, dtype=np.float64)
        b365_pA = np.full(len(played_sub), np.nan, dtype=np.float64)
        has_b365 = (
            played_sub[["B365H", "B365D", "B365A"]].notna().all(axis=1)
            & (played_sub["B365H"].astype(str).str.strip() != "")
            & (played_sub["B365D"].astype(str).str.strip() != "")
            & (played_sub["B365A"].astype(str).str.strip() != "")
        )
        if has_b365.any():
            odds_mat = played_sub.loc[has_b365, ["B365H", "B365D", "B365A"]].to_numpy(dtype=np.float64)
            q_mat, _ = compute_implied_probabilities(odds_mat)
            b365_pH[has_b365.to_numpy()] = q_mat[:, 0]
            b365_pD[has_b365.to_numpy()] = q_mat[:, 1]
            b365_pA[has_b365.to_numpy()] = q_mat[:, 2]

        played_sub["bet365_pH"] = b365_pH
        played_sub["bet365_pD"] = b365_pD
        played_sub["bet365_pA"] = b365_pA

        verified_scored_rows.append(played_sub)

        # Score this batch
        batch_m_dict: dict[str, dict[str, float]] = {}
        y_b = played_sub["FTR"].to_numpy(dtype=str)
        for m_key, _ in method_keys:
            if m_key == "headline":
                p_mat = played_sub[["pH", "pD", "pA"]].to_numpy(dtype=np.float64)
                batch_m_dict[m_key] = _compute_method_metrics(p_mat, y_b)
            elif m_key == "bet365":
                valid_b = ~np.isnan(played_sub["bet365_pH"].to_numpy(dtype=np.float64))
                if np.any(valid_b):
                    p_mat = played_sub.loc[valid_b, ["bet365_pH", "bet365_pD", "bet365_pA"]].to_numpy(dtype=np.float64)
                    batch_m_dict[m_key] = _compute_method_metrics(p_mat, y_b[valid_b])
                else:
                    batch_m_dict[m_key] = _compute_method_metrics(np.empty((0, 3)), np.empty(0, dtype=str))
            else:
                p_mat = played_sub[[f"{m_key}_pH", f"{m_key}_pD", f"{m_key}_pA"]].to_numpy(dtype=np.float64)
                batch_m_dict[m_key] = _compute_method_metrics(p_mat, y_b)
        per_batch_metrics[batch_id] = batch_m_dict

    # Cumulative metrics across all verified played matches (deduplicated by match_id keeping earliest batch)
    cumulative_metrics: dict[str, dict[str, float]] = {}
    bootstrap_headline_vs_b365: dict[str, Any] = {
        "n_paired_matches": 0,
        "sufficient_sample": False,
        "message": "sample too small for an interval",
        "mean_diff": None,
        "ci_low": None,
        "ci_high": None,
    }

    if verified_scored_rows:
        cum_df = (
            pd.concat(verified_scored_rows, ignore_index=True)
            .drop_duplicates(subset=["match_id"], keep="first")
            .reset_index(drop=True)
        )
        y_cum = cum_df["FTR"].to_numpy(dtype=str)
        for m_key, _ in method_keys:
            if m_key == "headline":
                p_mat = cum_df[["pH", "pD", "pA"]].to_numpy(dtype=np.float64)
                cumulative_metrics[m_key] = _compute_method_metrics(p_mat, y_cum)
            elif m_key == "bet365":
                valid_b = ~np.isnan(cum_df["bet365_pH"].to_numpy(dtype=np.float64))
                if np.any(valid_b):
                    p_mat = cum_df.loc[valid_b, ["bet365_pH", "bet365_pD", "bet365_pA"]].to_numpy(dtype=np.float64)
                    cumulative_metrics[m_key] = _compute_method_metrics(p_mat, y_cum[valid_b])
                else:
                    cumulative_metrics[m_key] = _compute_method_metrics(np.empty((0, 3)), np.empty(0, dtype=str))
            else:
                p_mat = cum_df[[f"{m_key}_pH", f"{m_key}_pD", f"{m_key}_pA"]].to_numpy(dtype=np.float64)
                cumulative_metrics[m_key] = _compute_method_metrics(p_mat, y_cum)

        valid_b365_mask = ~np.isnan(cum_df["bet365_pH"].to_numpy(dtype=np.float64))
        n_paired = int(np.sum(valid_b365_mask))
        bootstrap_headline_vs_b365["n_paired_matches"] = n_paired
        if n_paired >= MIN_MATCHES_FOR_BOOTSTRAP_CI:
            p_head_sub = cum_df.loc[valid_b365_mask, ["pH", "pD", "pA"]].to_numpy(dtype=np.float64)
            p_b365_sub = cum_df.loc[valid_b365_mask, ["bet365_pH", "bet365_pD", "bet365_pA"]].to_numpy(dtype=np.float64)
            y_sub = y_cum[valid_b365_mask]
            rps_head_vec = ranked_probability_score(p_head_sub, y_sub, per_match=True)
            rps_b365_vec = ranked_probability_score(p_b365_sub, y_sub, per_match=True)
            seed = load_seed(seed_path)
            m_diff, ci_l, ci_u = paired_bootstrap_ci(rps_head_vec, rps_b365_vec, n_boot=2000, seed=seed)
            bootstrap_headline_vs_b365.update({
                "sufficient_sample": True,
                "message": f"{m_diff:+.5f} (95% CI [{ci_l:+.5f}, {ci_u:+.5f}], n={n_paired})",
                "mean_diff": float(m_diff),
                "ci_low": float(ci_l),
                "ci_high": float(ci_u),
            })
    else:
        cum_df = pd.DataFrame()
        for m_key, _ in method_keys:
            cumulative_metrics[m_key] = _compute_method_metrics(np.empty((0, 3)), np.empty(0, dtype=str))

    out_rep = Path(report_path)
    _write_forward_evaluation_report(
        out_rep=out_rep,
        method_keys=method_keys,
        verified_batches_meta=verified_batches_meta,
        unverified_batches_meta=unverified_batches_meta,
        per_batch_metrics=per_batch_metrics,
        cumulative_metrics=cumulative_metrics,
        bootstrap_headline_vs_b365=bootstrap_headline_vs_b365,
        n_total_played_2627=len(results_2627),
    )
    print(f"[LIVE SCORE] Wrote forward evaluation report to {out_rep}")

    return {
        "report_path": out_rep,
        "verified_batches": verified_batches_meta,
        "unverified_batches": unverified_batches_meta,
        "per_batch_metrics": per_batch_metrics,
        "cumulative_metrics": cumulative_metrics,
        "bootstrap_headline_vs_b365": bootstrap_headline_vs_b365,
    }


def _format_metric_row(label: str, m: dict[str, float]) -> str:
    n = int(m.get("n_matches", 0))
    if n == 0:
        return f"| {label} | `0` | — | — | — | — | — |"
    return (
        f"| {label} | `{n}` | **`{m['rps']:.4f}`** | `{m['log_loss']:.4f}` | "
        f"`{m['brier']:.4f}` | `{m['accuracy']*100:.2f}%` (`{int(m['n_correct'])}/{n}`) | "
        f"`[{m['wilson_low']*100:.2f}%, {m['wilson_high']*100:.2f}%]` |"
    )


def _write_forward_evaluation_report(
    out_rep: Path,
    method_keys: list[tuple[str, str]],
    verified_batches_meta: list[dict[str, Any]],
    unverified_batches_meta: list[dict[str, Any]],
    per_batch_metrics: dict[str, dict[str, dict[str, float]]],
    cumulative_metrics: dict[str, dict[str, float]],
    bootstrap_headline_vs_b365: dict[str, Any],
    n_total_played_2627: int,
) -> None:
    n_verified_matches = int(cumulative_metrics.get("headline", {}).get("n_matches", 0))
    n_verified_batches = len(verified_batches_meta)
    n_unverified_batches = len(unverified_batches_meta)

    lines: list[str] = []
    lines.append("# Phase 8 Exploratory Live Forward-Test Evaluation Report (`2026/27`)")
    lines.append("")
    lines.append("## Scope, Small-Sample Warning & Verification Summary")
    lines.append(
        "- **Exploratory Status (`configs/live/forward_protocol.yaml`):** This forward test evaluates the frozen "
        "Phase 7 pipeline on live `2026/27` fixtures predicted and committed prior to kickoff. It is strictly "
        "**exploratory** and outside the pre-registered final test (`2018/19`–`2025/26`)."
    )
    lines.append(
        f"- **Plain Statement on Sample Size:** Only **`{n_verified_matches}` played match(es)** across "
        f"**`{n_verified_batches}` verified pre-kickoff batch(es)** have been scored so far (out of "
        f"`{n_total_played_2627}` total played `2026/27` matches currently in `data/live/results_2026_27.parquet`). "
        f"This sample is very small; single-match outcomes carry large sampling variance and no confirmatory claim is made."
    )
    if bootstrap_headline_vs_b365["sufficient_sample"]:
        lines.append(
            f"- **Paired Bootstrap 95% Interval (`Headline minus Bet365` RPS, $N = {bootstrap_headline_vs_b365['n_paired_matches']} \\ge {MIN_MATCHES_FOR_BOOTSTRAP_CI}$):** "
            f"`{bootstrap_headline_vs_b365['message']}`."
        )
    else:
        lines.append(
            f"- **Paired Bootstrap 95% Interval (`Headline minus Bet365` RPS, $N = {bootstrap_headline_vs_b365['n_paired_matches']} < {MIN_MATCHES_FOR_BOOTSTRAP_CI}$):** "
            f"**`{bootstrap_headline_vs_b365['message']}`** (requires at least `{MIN_MATCHES_FOR_BOOTSTRAP_CI}` scored verified matches with captured Bet365 odds)."
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Verified Pre-Kickoff Batches")
    if not verified_batches_meta:
        lines.append("")
        lines.append("*No verified pre-kickoff batches have been committed and scored yet.*")
    else:
        lines.append("")
        lines.append(
            "| Batch ID | Batch File | Fixtures in Batch | Played & Scored | First Git Commit (UTC) | Earliest Kickoff (UTC) | Verification Status |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for vb in verified_batches_meta:
            lines.append(
                f"| **`{vb['batch_id']}`** | `{vb['file_path']}` | `{vb['n_fixtures']}` | `{vb['n_played']}` | "
                f"`{vb['first_commit_utc']}` | `{vb['earliest_kickoff_utc']}` | **Verified** ({vb['reason']}) |"
            )

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(f"## 2. Cumulative Performance Across Verified Batches ($N = {n_verified_matches}$ Scored Matches)")
    lines.append("")
    lines.append(
        "| Method | Scored Matches ($N$) | RPS (Primary) | Log Loss | Brier Score | Accuracy ($k/N$) | Accuracy 95% Wilson CI |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for m_key, m_label in method_keys:
        lines.append(_format_metric_row(m_label, cumulative_metrics[m_key]))

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 3. Per-Batch Performance Breakdown (Verified Batches Only)")
    if not verified_batches_meta:
        lines.append("")
        lines.append("*No verified batches to display.*")
    else:
        for vb in verified_batches_meta:
            b_id = vb["batch_id"]
            b_metrics = per_batch_metrics.get(b_id, {})
            lines.append("")
            lines.append(
                f"### Batch `{b_id}` (`{vb['n_played']} / {vb['n_fixtures']}` Fixtures Played; "
                f"Committed `{vb['first_commit_utc']}` < Kickoff `{vb['earliest_kickoff_utc']}`)"
            )
            if not b_metrics or vb["n_played"] == 0:
                lines.append("*No fixtures in this verified batch have been played yet.*")
            else:
                lines.append(
                    "| Method | Scored Matches ($N$) | RPS (Primary) | Log Loss | Brier Score | Accuracy ($k/N$) | Accuracy 95% Wilson CI |"
                )
                lines.append("|---|---|---|---|---|---|---|")
                for m_key, m_label in method_keys:
                    lines.append(_format_metric_row(m_label, b_metrics[m_key]))

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(f"## 4. Unverified Batches Excluded from Main Tables ({n_unverified_batches} Batch(es))")
    lines.append(
        "Per `configs/live/forward_protocol.yaml`, any batch file that is uncommitted or whose earliest git commit "
        "timestamp (`git log --diff-filter=A --format=%cI -- <file>`) is not strictly earlier than the earliest "
        "kickoff in that batch is excluded from main tables:"
    )
    if not unverified_batches_meta:
        lines.append("")
        lines.append("*None (0 unverified batches found).*")
    else:
        lines.append("")
        lines.append(
            "| Batch ID | Batch File | Fixtures | Played | First Git Commit (UTC) | Earliest Kickoff (UTC) | Exclusion Reason |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for ub in unverified_batches_meta:
            c_disp = f"`{ub['first_commit_utc']}`" if ub["first_commit_utc"] else "*(uncommitted)*"
            lines.append(
                f"| **`{ub['batch_id']}`** | `{ub['file_path']}` | `{ub['n_fixtures']}` | `{ub['n_played']}` | "
                f"{c_disp} | `{ub['earliest_kickoff_utc']}` | {ub['reason']} |"
            )

    out_rep.parent.mkdir(parents=True, exist_ok=True)
    out_rep.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Score verified pre-kickoff 2026/27 forward-prediction batches."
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
        "--output",
        type=str,
        default=str(FORWARD_REPORT_PATH),
        help="Output markdown report path.",
    )
    args = parser.parse_args(argv)
    return score_forward_predictions(
        predictions_dir=args.predictions_dir,
        results_parquet_path=args.results_path,
        report_path=args.output,
    )


if __name__ == "__main__":
    main()
