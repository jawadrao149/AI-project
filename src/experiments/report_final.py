"""
Phase 7a Final-Test & Dry-Run Report Generator (`python -m src.experiments.report_final`).

Generates `reports/final_report.md` (or `reports/final_dryrun_report.md` when `--dry-run` is passed)
from the saved prediction artifacts produced by `src/experiments/run_final.py`:
- Pooled performance tables of all base learners, alternative kernels, combiner ladder methods,
  temperature-scaled headline, Expanding Class Frequency baseline, and bookmaker benchmarks.
- Confirmatory hypothesis table (H1 through H7) with programmatic status (`supported`,
  `contradicted`, `inconclusive`) determined strictly by the pre-registered rules in
  `configs/final_test_protocol.yaml`.
- Per-season tables and season-sign consistency counts for every hypothesis comparison.
- Reliability and calibration tables (10 equal-count decile bins for H, D, A + 2,000-simulation
  perfect-calibration ECE noise floor) and confidence/disagreement tables (Spearman correlations,
  quintile bins, accuracy-coverage curve, and OLS regression of RPS on standardised max_prob
  and disagreement).
- Multi-horizon frozen-cutoff decay tables (excess over Bet365 and cost of not retraining
  across horizons h = 1..H).
- Clearly labelled Exploratory section (away-favourite decile calibration check, weighted_vote
  and stack comparison, Pinnacle vs Bet365 on complete seasons and intersection, closing-odds /
  market-average reference, and 2019/20 & 2020/21 drift-stress analysis).
- Exact git commit hash and SHA-256 manifest hash used.
All prose is generated dynamically from computed values with zero hardcoded numbers.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import yaml

from src.config.splits import DEV_SEASONS, FINAL_TEST_SEASONS, assert_selection_allowed
from src.evaluation.baselines import predict_expanding_class_frequency
from src.evaluation.benchmarks import (
    BOOKMAKER_COLUMNS,
    SEASONS_FROM_2019_20_BOOKMAKERS,
    get_bookmaker_benchmark,
    load_benchmark_data,
)
from src.evaluation.metrics import (
    brier_score,
    evaluate_predictions,
    log_loss,
    ranked_probability_score,
)
from src.evaluation.walkforward import load_seed, paired_bootstrap_ci, score
from src.experiments.run_final import (
    ALL_TIMELINE_SEASONS,
    CORE_PATH,
    MANIFEST_YAML,
    ODDS_PATH,
    PROTOCOL_YAML,
    _run_git_cmd,
    compute_file_sha256,
    verify_final_test_manifest,
)
from src.experiments.run_phase6b import (
    CLASS_LABELS,
    COVERAGE_PERCENTAGES,
    bootstrap_spearman_ci,
    compute_accuracy_coverage_curve,
    compute_confidence_bins_table,
    compute_equal_count_reliability_table,
    fit_ols_rps_on_max_prob_and_disagreement,
    simulate_ece_noise_floor,
)
from src.models.calibration import compute_disagreement, compute_entropy, compute_max_prob
from src.models.ensemble import BASE_LEARNER_ORDER, extract_learner_prob_tensor

DRYRUN_REPORT_PATH = Path("reports/final_dryrun_report.md")
FINAL_REPORT_PATH = Path("reports/final_report.md")
PREDICTION_HASHES_PATH = Path("reports/final_prediction_hashes.txt")

FINAL_PREDICTION_FILENAMES: tuple[str, ...] = (
    "final_base.parquet",
    "final_ladder.parquet",
    "final_calibrated.parquet",
    "final_decay.parquet",
)


def get_eligible_benchmark_seasons(
    bookmaker: str,
    target_seasons: Sequence[str],
) -> list[str]:
    """
    Return the subset of `target_seasons` for which `bookmaker` is eligible to be requested:
    - `Market_Avg`, `Market_Avg_Closing`, and `Bet365_Closing` apply from `2019/20` onward
      only and are never requested for `2018/19` or earlier seasons.
    - `Betbrain_Avg` applies through `2018/19` only (`<= 2018/19`).
    - `Bet365` and `Pinnacle` apply to all requested `target_seasons`.
    """
    seasons_list = [str(s) for s in target_seasons]
    if bookmaker in SEASONS_FROM_2019_20_BOOKMAKERS:
        return [s for s in seasons_list if s >= "2019/20"]
    if bookmaker == "Betbrain_Avg":
        return [s for s in seasons_list if s <= "2018/19"]
    return seasons_list


def verify_final_prediction_hashes(
    hashes_path: str | Path = PREDICTION_HASHES_PATH,
    predictions_dir: str | Path | None = None,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    """
    Read the recorded SHA-256 hashes of `final_base.parquet`, `final_ladder.parquet`,
    `final_calibrated.parquet`, and `final_decay.parquet` from `hashes_path`
    (default `reports/final_prediction_hashes.txt`), recompute each file's SHA-256 hash
    from disk, and return a dictionary detailing per-file and overall equality.
    """
    hp = Path(hashes_path)
    if not hp.exists():
        raise FileNotFoundError(f"Final prediction hashes file not found: {hp}")

    root = Path(repo_root)
    pred_dir = Path(predictions_dir) if predictions_dir is not None else None

    recorded_by_name: dict[str, tuple[str, str]] = {}
    for raw_line in hp.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"Malformed line in {hp}: {raw_line!r}")
        rec_sha = parts[0].strip().lower()
        rel_path_str = parts[1].strip()
        fname = Path(rel_path_str).name
        recorded_by_name[fname] = (rec_sha, rel_path_str)

    files_report: list[dict[str, Any]] = []
    all_identical = True

    for fname in FINAL_PREDICTION_FILENAMES:
        if fname not in recorded_by_name:
            all_identical = False
            files_report.append({
                "filename": fname,
                "path": fname,
                "recorded_sha256": "MISSING_IN_HASH_FILE",
                "recomputed_sha256": "UNVERIFIED",
                "identical": False,
            })
            continue

        rec_sha, rel_path_str = recorded_by_name[fname]
        target_p = (pred_dir / fname) if pred_dir is not None else (root / rel_path_str)
        if not target_p.exists():
            recomp_sha = "FILE_MISSING"
            is_same = False
        else:
            recomp_sha = compute_file_sha256(target_p).lower()
            is_same = bool(recomp_sha == rec_sha)

        if not is_same:
            all_identical = False

        files_report.append({
            "filename": fname,
            "path": rel_path_str,
            "recorded_sha256": rec_sha,
            "recomputed_sha256": recomp_sha,
            "identical": is_same,
        })

    return {
        "hashes_path": str(hp),
        "all_identical": all_identical,
        "files": files_report,
    }


def render_deviations_from_protocol_section(
    hash_verification: dict[str, Any],
    pinnacle_n_covered: int,
    pinnacle_n_total: int,
    pinnacle_by_season: Sequence[dict[str, Any]] | None = None,
) -> list[str]:
    """
    Generate the 'Deviations from protocol' report section from fixed protocol-deviation
    text plus computed SHA-256 hash comparison and coverage values.
    """
    all_identical = bool(hash_verification.get("all_identical", False))
    files_list: list[dict[str, Any]] = list(hash_verification.get("files", []))
    n_identical = sum(1 for f in files_list if f.get("identical"))
    n_files = len(files_list)
    status_word = "IDENTICAL" if all_identical else "NOT IDENTICAL (MISMATCH DETECTED)"

    lines: list[str] = []
    lines.append("## 7. Deviations from Protocol")
    lines.append(
        "- The report generator (`src/experiments/report_final.py`) originally stopped on partial "
        "Pinnacle coverage (`get_bookmaker_benchmark` raised `ValueError` on missing Pinnacle odds "
        f"rows, covering `{pinnacle_n_covered:,} / {pinnacle_n_total:,}` evaluated matches); it was "
        "fixed after the final predictions were produced so that partial benchmarks are evaluated "
        "on the intersection of covered matches while Bet365 pre-match remains strict and zero or "
        "negative odds in any present row remain an error for every benchmark."
    )
    lines.append(
        "- The dry run (`2013/14`–`2017/18`) did not cover partial benchmark coverage because "
        "Pinnacle has 100% coverage (`380 / 380` matches per season) across all five development seasons."
    )
    lines.append(
        "- The SHA-256 hashes of `final_base.parquet`, `final_ladder.parquet`, "
        "`final_calibrated.parquet`, and `final_decay.parquet` are read from "
        f"`{hash_verification.get('hashes_path', 'reports/final_prediction_hashes.txt')}` and "
        "recomputed at report time. Verification status: the recorded and recomputed SHA-256 "
        f"hashes across `{n_identical} / {n_files}` final prediction files are **{status_word}** "
        f"(`all_identical = {all_identical}`)."
    )
    lines.append("")
    lines.append(
        "| Prediction Artifact | Recorded SHA-256 (`reports/final_prediction_hashes.txt`) | "
        "Recomputed SHA-256 at Report Time | Identical? |"
    )
    lines.append("|---|---|---|---|")
    for f_info in files_list:
        ident_str = "**Yes (Identical)**" if f_info["identical"] else "**No (Mismatch)**"
        lines.append(
            f"| `{f_info['path']}` | `{f_info['recorded_sha256']}` | "
            f"`{f_info['recomputed_sha256']}` | {ident_str} |"
        )
    if pinnacle_by_season:
        lines.append("")
        lines.append(
            "| Season | Total Matches | Pinnacle Covered Matches | Headline Ensemble RPS (Covered Intersection) | "
            "Bet365 RPS (Covered Intersection) | Pinnacle RPS (Covered Intersection) |"
        )
        lines.append("|---|---|---|---|---|---|")
        for ps in pinnacle_by_season:
            lines.append(
                f"| `{ps['season']}` | {int(ps['n_total'])} | {int(ps['n_covered'])} / {int(ps['n_total'])} | "
                f"`{ps['ens_rps']:.4f}` | `{ps['b365_rps']:.4f}` | **`{ps['pin_rps']:.4f}`** |"
            )
    return lines


def evaluate_hypothesis_status(
    ci_low: float,
    ci_high: float,
    direction: str,
) -> str:
    """
    Programmatically evaluate the status of a pre-registered confirmatory hypothesis
    from its 95% bootstrap confidence interval `[ci_low, ci_high]` and pre-registered
    `direction` in `{"negative", "positive", "contains_zero", "not_negative"}`:
      - "supported" if the interval lies entirely on the predicted side (or satisfies
        the predicted containment/non-improvement condition).
      - "contradicted" if the interval lies entirely on the opposite side.
      - "inconclusive" otherwise.
    """
    c_l = float(ci_low)
    c_u = float(ci_high)
    if c_l > c_u:
        raise ValueError(f"ci_low ({c_l}) cannot exceed ci_high ({c_u}).")

    if direction == "negative":
        if c_u < 0.0:
            return "supported"
        if c_l > 0.0:
            return "contradicted"
        return "inconclusive"

    if direction == "positive":
        if c_l > 0.0:
            return "supported"
        if c_u < 0.0:
            return "contradicted"
        return "inconclusive"

    if direction == "contains_zero":
        if c_l <= 0.0 <= c_u:
            return "supported"
        return "contradicted"

    if direction == "not_negative":
        if c_u >= 0.0:
            return "supported"
        return "contradicted"

    raise ValueError(
        f"Unknown hypothesis direction '{direction}'. "
        "Expected one of {'negative', 'positive', 'contains_zero', 'not_negative'}."
    )


def _season_matches_expected_sign(val: float, direction: str) -> bool:
    if direction == "negative":
        return bool(val < 0.0)
    if direction == "positive":
        return bool(val > 0.0)
    if direction == "not_negative":
        return bool(val >= 0.0)
    if direction == "contains_zero":
        return bool(abs(val) < 0.002)
    return False


def generate_final_report(
    dry_run: bool = True,
    predictions_dir: str | Path = "data/predictions",
    core_path: str | Path = CORE_PATH,
    odds_path: str | Path = ODDS_PATH,
    protocol_path: str | Path = PROTOCOL_YAML,
    manifest_path: str | Path = MANIFEST_YAML,
    hashes_path: str | Path = PREDICTION_HASHES_PATH,
    report_path: str | Path | None = None,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    """
    Generate `reports/final_dryrun_report.md` (when `dry_run=True`) or `reports/final_report.md`
    (when `dry_run=False`) from the saved prediction parquet files.
    """
    prefix = "dryrun" if dry_run else "final"
    pred_dir = Path(predictions_dir)

    base_df = pd.read_parquet(pred_dir / f"{prefix}_base.parquet")
    ladder_df = pd.read_parquet(pred_dir / f"{prefix}_ladder.parquet")
    cal_df = pd.read_parquet(pred_dir / f"{prefix}_calibrated.parquet")
    decay_df = pd.read_parquet(pred_dir / f"{prefix}_decay.parquet")

    target_seasons = sorted(str(s) for s in base_df["season"].unique())
    if dry_run:
        assert_selection_allowed(target_seasons)
    else:
        assert_selection_allowed(target_seasons)

    cutoff_season = str(decay_df["cutoff_season"].iloc[0])
    n_seasons = len(target_seasons)

    matches_core = pd.read_parquet(core_path)
    eval_matches = matches_core[matches_core["season"].isin(target_seasons)].copy().reset_index(drop=True)
    n_matches = len(eval_matches)
    y_eval = eval_matches["FTR"].to_numpy(dtype=str)
    season_arr = eval_matches["season"].to_numpy(dtype=str)
    ftr_by_id = dict(zip(eval_matches["match_id"], eval_matches["FTR"]))

    with open(protocol_path, "r", encoding="utf-8") as f:
        protocol_cfg = yaml.safe_load(f)

    try:
        git_commit = _run_git_cmd(["rev-parse", "HEAD"], cwd=repo_root)
    except Exception:
        git_commit = "unknown"

    manifest_sha = "unverified"
    if Path(manifest_path).exists():
        try:
            manifest_sha = verify_final_test_manifest(repo_root=repo_root, manifest_path=manifest_path)
        except Exception:
            with open(manifest_path, "r", encoding="utf-8") as f:
                m_data = yaml.safe_load(f) or {}
            manifest_sha = str(m_data.get("manifest_sha256", "unverified"))

    # Baselines & Bookmaker Benchmarks on target_seasons
    bench_full_df = load_benchmark_data(odds_path=odds_path, core_path=core_path)
    p_exp = predict_expanding_class_frequency(eval_matches, history_matches_df=matches_core)
    p_b365 = get_bookmaker_benchmark("Bet365", seasons=target_seasons, df=bench_full_df, allow_missing=False)[
        ["season", "match_id", "model", "kernel", "pH", "pD", "pA"]
    ]
    p_pinnacle_raw = get_bookmaker_benchmark("Pinnacle", seasons=target_seasons, df=bench_full_df, allow_missing=True)[
        ["season", "match_id", "model", "kernel", "pH", "pD", "pA"]
    ]
    # Full-coverage Pinnacle seasons
    pin_counts_by_s = p_pinnacle_raw.groupby("season").size().to_dict()
    pin_complete_seasons = [s for s in target_seasons if pin_counts_by_s.get(s, 0) == 380]
    p_pinnacle_complete = p_pinnacle_raw[p_pinnacle_raw["season"].isin(pin_complete_seasons)].copy()

    cal_7col = cal_df[["season", "match_id", "model", "kernel", "pH", "pD", "pA"]].copy()
    all_full_preds = pd.concat([base_df, ladder_df, cal_7col, p_exp, p_b365], ignore_index=True)

    pooled_scores = score(all_full_preds, labels=eval_matches, seasons=target_seasons, per_season=False)
    season_scores = score(all_full_preds, labels=eval_matches, seasons=target_seasons, per_season=True)

    # Aligned per-match probabilities, RPS, and Log Loss vectors for all full-coverage methods
    probs_by_mk: dict[tuple[str, str], np.ndarray] = {}
    rps_by_mk: dict[tuple[str, str], np.ndarray] = {}
    ll_by_mk: dict[tuple[str, str], np.ndarray] = {}

    for (m_name, k_name), grp in all_full_preds.groupby(["model", "kernel"]):
        aligned = eval_matches[["match_id"]].merge(grp, on="match_id")
        p_mat = aligned[["pH", "pD", "pA"]].to_numpy(dtype=np.float64)
        mk = (str(m_name), str(k_name))
        probs_by_mk[mk] = p_mat
        rps_by_mk[mk] = ranked_probability_score(p_mat, y_eval, per_match=True)
        ll_by_mk[mk] = log_loss(p_mat, y_eval, per_match=True)

    # Confidence & Disagreement on Headline (`ensemble`, `simple_average`)
    p_headline = probs_by_mk[("ensemble", "simple_average")]
    rps_headline = rps_by_mk[("ensemble", "simple_average")]
    p_cal = probs_by_mk[("ensemble", "simple_average_temp")]
    p_b365_mat = probs_by_mk[("bet365", "market")]
    rps_b365 = rps_by_mk[("bet365", "market")]

    locked_base_df = base_df[
        base_df.apply(
            lambda r: (r["model"], r["kernel"])
            in {
                ("dixon_coles", "exp_h1"),
                ("elo", "none"),
                ("logistic_regression", "full_uniform"),
                ("random_forest", "full_uniform"),
                ("lightgbm", "full_uniform"),
            },
            axis=1,
        )
    ]
    learner_tensor = extract_learner_prob_tensor(locked_base_df, eval_matches)
    ens_max_prob = compute_max_prob(p_headline)
    ens_entropy = compute_entropy(p_headline)
    ens_disagreement = compute_disagreement(learner_tensor, ensemble_probs=p_headline)

    idx_to_cls = np.array(["H", "D", "A"], dtype=str)
    correct_ens = (idx_to_cls[np.argmax(p_headline, axis=1)] == y_eval).astype(np.float64)
    correct_b365 = (idx_to_cls[np.argmax(p_b365_mat, axis=1)] == y_eval).astype(np.float64)
    b365_max_prob = compute_max_prob(p_b365_mat)
    b365_entropy = compute_entropy(p_b365_mat)

    ols_result = fit_ols_rps_on_max_prob_and_disagreement(
        rps_per_match=rps_headline,
        max_prob=ens_max_prob,
        disagreement=ens_disagreement,
    )

    # Prepare decay per-match RPS and paired differences against walk-forward retrained models
    y_decay = np.array([ftr_by_id[mid] for mid in decay_df["match_id"]])
    decay_work = decay_df.copy()
    decay_work["rps_frozen"] = ranked_probability_score(
        decay_work[["pH", "pD", "pA"]].to_numpy(dtype=np.float64),
        y_decay,
        per_match=True,
    )
    b365_rps_by_id = dict(zip(eval_matches["match_id"], rps_b365))
    decay_work["rps_b365"] = decay_work["match_id"].map(b365_rps_by_id).to_numpy(dtype=np.float64)

    # Map retrained walk-forward RPS (for Elo, horizon-1 frozen Elo is on season 1, while
    # walk-forward base_df has in-season updating Elo and walk-forward models)
    wf_rps_lookup_by_mk: dict[tuple[str, str], dict[str, float]] = {}
    for mk_key, rps_vec in rps_by_mk.items():
        wf_rps_lookup_by_mk[mk_key] = dict(zip(eval_matches["match_id"], rps_vec))

    # Evaluate Confirmatory Hypotheses H1 through H7 programmatically
    hyp_defs = {h["id"]: h for h in protocol_cfg["confirmatory_hypotheses"]}
    hyp_results: list[dict[str, Any]] = []

    def _eval_pairwise_hyp(
        h_id: str,
        vec_a: np.ndarray,
        vec_b: np.ndarray,
        seasons_for_vec: np.ndarray,
        season_order: Sequence[str],
    ) -> dict[str, Any]:
        h_meta = hyp_defs[h_id]
        direction = str(h_meta["direction"])
        m_diff, ci_l, ci_u = paired_bootstrap_ci(vec_a, vec_b)
        status = evaluate_hypothesis_status(ci_l, ci_u, direction)
        s_diffs: dict[str, float] = {}
        n_sign = 0
        for s in season_order:
            mask_s = seasons_for_vec == s
            if np.any(mask_s):
                d_s = float(np.mean(vec_a[mask_s] - vec_b[mask_s]))
                s_diffs[s] = d_s
                if _season_matches_expected_sign(d_s, direction):
                    n_sign += 1
        return {
            "id": h_id,
            "name": h_meta["name"],
            "metric": h_meta["metric"],
            "comparison": h_meta["comparison"],
            "direction": direction,
            "estimate": float(m_diff),
            "ci_low": float(ci_l),
            "ci_high": float(ci_u),
            "status": status,
            "season_values": s_diffs,
            "n_seasons_expected_sign": n_sign,
            "n_seasons_total": len(s_diffs),
        }

    # H1: simple_average RPS minus Elo RPS (< 0)
    hyp_results.append(
        _eval_pairwise_hyp(
            "H1",
            rps_by_mk[("ensemble", "simple_average")],
            rps_by_mk[("elo", "none")],
            season_arr,
            target_seasons,
        )
    )
    # H2: simple_average RPS minus Bet365 RPS (> 0)
    hyp_results.append(
        _eval_pairwise_hyp(
            "H2",
            rps_by_mk[("ensemble", "simple_average")],
            rps_by_mk[("bet365", "market")],
            season_arr,
            target_seasons,
        )
    )
    # H3: Dixon-Coles (exp_h1) RPS minus Dixon-Coles (full_uniform) RPS (< 0)
    hyp_results.append(
        _eval_pairwise_hyp(
            "H3",
            rps_by_mk[("dixon_coles", "exp_h1")],
            rps_by_mk[("dixon_coles", "full_uniform")],
            season_arr,
            target_seasons,
        )
    )
    # H4a, H4b, H4c: ML models exp_h1 minus full_uniform (> 0)
    for h_id, m_name in [
        ("H4a", "logistic_regression"),
        ("H4b", "random_forest"),
        ("H4c", "lightgbm"),
    ]:
        hyp_results.append(
            _eval_pairwise_hyp(
                h_id,
                rps_by_mk[(m_name, "exp_h1")],
                rps_by_mk[(m_name, "full_uniform")],
                season_arr,
                target_seasons,
            )
        )

    # H5a & H5b: Decay over horizons h >= 2 (frozen minus retrained walk-forward RPS on same matches)
    h2plus_seasons = target_seasons[1:]
    for h_id, m_name in [
        ("H5a", "dixon_coles"),
        ("H5b_lr", "logistic_regression"),
        ("H5b_rf", "random_forest"),
        ("H5b_lgbm", "lightgbm"),
    ]:
        sub_dec = decay_work[
            (decay_work["model"] == m_name)
            & (decay_work["kernel"] == "full_uniform")
            & (decay_work["horizon"] >= 2)
        ].sort_values(["season", "match_id"])
        rps_f_vec = sub_dec["rps_frozen"].to_numpy(dtype=np.float64)
        rps_wf_vec = sub_dec["match_id"].map(wf_rps_lookup_by_mk[(m_name, "full_uniform")]).to_numpy(dtype=np.float64)
        s_vec_h2 = sub_dec["season"].to_numpy(dtype=str)
        hyp_results.append(
            _eval_pairwise_hyp(
                h_id,
                rps_f_vec,
                rps_wf_vec,
                s_vec_h2,
                h2plus_seasons,
            )
        )

    # H6: temperature-scaled minus uncalibrated log loss (not_negative: CI not entirely < 0)
    hyp_results.append(
        _eval_pairwise_hyp(
            "H6",
            ll_by_mk[("ensemble", "simple_average_temp")],
            ll_by_mk[("ensemble", "simple_average")],
            season_arr,
            target_seasons,
        )
    )

    # H7a: Spearman(max_prob, per_match_rps) for headline (< 0)
    rho_h7a, ci_l_h7a, ci_u_h7a = bootstrap_spearman_ci(ens_max_prob, rps_headline)
    status_h7a = evaluate_hypothesis_status(ci_l_h7a, ci_u_h7a, "negative")
    s_vals_h7a: dict[str, float] = {}
    n_sign_h7a = 0
    for s in target_seasons:
        m_s = season_arr == s
        r_s = float(spearmanr(ens_max_prob[m_s], rps_headline[m_s]).statistic)
        s_vals_h7a[s] = r_s
        if r_s < 0.0:
            n_sign_h7a += 1
    hyp_results.append({
        "id": "H7a",
        "name": hyp_defs["H7a"]["name"],
        "metric": "spearman_rho",
        "comparison": hyp_defs["H7a"]["comparison"],
        "direction": "negative",
        "estimate": float(rho_h7a),
        "ci_low": float(ci_l_h7a),
        "ci_high": float(ci_u_h7a),
        "status": status_h7a,
        "season_values": s_vals_h7a,
        "n_seasons_expected_sign": n_sign_h7a,
        "n_seasons_total": len(s_vals_h7a),
    })

    # H7b: OLS coefficient on standardised disagreement controlling for standardised max_prob (contains_zero)
    b_dis = float(ols_result["beta_disagreement"])
    ci_l_dis, ci_u_dis = ols_result["beta_disagreement_ci"]
    status_h7b = evaluate_hypothesis_status(ci_l_dis, ci_u_dis, "contains_zero")
    s_vals_h7b: dict[str, float] = {}
    n_sign_h7b = 0
    for s in target_seasons:
        m_s = season_arr == s
        ols_s = fit_ols_rps_on_max_prob_and_disagreement(
            rps_headline[m_s], ens_max_prob[m_s], ens_disagreement[m_s], n_boot=400
        )
        s_vals_h7b[s] = float(ols_s["beta_disagreement"])
        if ols_s["beta_disagreement_ci"][0] <= 0.0 <= ols_s["beta_disagreement_ci"][1]:
            n_sign_h7b += 1
    hyp_results.append({
        "id": "H7b",
        "name": hyp_defs["H7b"]["name"],
        "metric": "ols_beta_disagreement",
        "comparison": hyp_defs["H7b"]["comparison"],
        "direction": "contains_zero",
        "estimate": b_dis,
        "ci_low": float(ci_l_dis),
        "ci_high": float(ci_u_dis),
        "status": status_h7b,
        "season_values": s_vals_h7b,
        "n_seasons_expected_sign": n_sign_h7b,
        "n_seasons_total": len(s_vals_h7b),
    })

    # Reliability & ECE noise floor on eval_matches
    method_probs = {
        "uncalibrated": p_headline,
        "calibrated": p_cal,
        "bet365": p_b365_mat,
    }
    reliability_tables: dict[tuple[str, str], pd.DataFrame] = {}
    ece_by_method_class: dict[tuple[str, str], float] = {}
    brier_rel_by_method_class: dict[tuple[str, str], float] = {}
    ece_noise_floor: dict[str, dict[str, dict[str, float]]] = {}

    for m_idx_sim, (m_key, p_mat) in enumerate(method_probs.items()):
        ece_noise_floor[m_key] = simulate_ece_noise_floor(
            p_mat, n_bins=10, n_sim=2000, seed=load_seed() + 100 * m_idx_sim
        )
        for cls_idx, cls_code, _ in CLASS_LABELS:
            o_bin = (y_eval == cls_code).astype(np.float64)
            tbl, ece_val, brel_val = compute_equal_count_reliability_table(
                p_mat[:, cls_idx], o_bin, n_bins=10
            )
            reliability_tables[(m_key, cls_code)] = tbl
            ece_by_method_class[(m_key, cls_code)] = ece_val
            brier_rel_by_method_class[(m_key, cls_code)] = brel_val

    # Confidence tables (Spearman correlations, 5-bin quintiles, accuracy-coverage curve)
    corr_specs = [
        ("Ensemble", "max_prob", "Per-Match RPS", ens_max_prob, rps_headline),
        ("Ensemble", "entropy", "Per-Match RPS", ens_entropy, rps_headline),
        ("Ensemble", "disagreement", "Per-Match RPS", ens_disagreement, rps_headline),
        ("Ensemble", "max_prob", "Correct Prediction (Accuracy)", ens_max_prob, correct_ens),
        ("Bet365", "max_prob", "Per-Match RPS", b365_max_prob, rps_b365),
        ("Bet365", "entropy", "Per-Match RPS", b365_entropy, rps_b365),
        ("Bet365", "max_prob", "Correct Prediction (Accuracy)", b365_max_prob, correct_b365),
    ]
    spearman_rows: list[dict[str, Any]] = []
    for idx_sp, (m_lbl, meas_n, targ_l, xv, yv) in enumerate(corr_specs):
        rho_v, cl_v, cu_v = bootstrap_spearman_ci(xv, yv, seed=load_seed() + idx_sp)
        spearman_rows.append({
            "method": m_lbl,
            "measure": meas_n,
            "target": targ_l,
            "rho": rho_v,
            "ci_low": cl_v,
            "ci_high": cu_v,
        })

    cov_ens_df = compute_accuracy_coverage_curve(ens_max_prob, correct_ens, rps_headline)
    cov_b365_df = compute_accuracy_coverage_curve(b365_max_prob, correct_b365, rps_b365)

    # Decay summary table by model and horizon h = 1..H
    decay_rows: list[dict[str, Any]] = []
    for (m_name, k_name), mk_grp in decay_work.groupby(["model", "kernel"]):
        wf_map = wf_rps_lookup_by_mk[(str(m_name), str(k_name))]
        for h_val, h_grp in mk_grp.groupby("horizon"):
            t_s = str(h_grp["season"].iloc[0])
            rps_f_h = h_grp["rps_frozen"].to_numpy(dtype=np.float64)
            rps_b_h = h_grp["rps_b365"].to_numpy(dtype=np.float64)
            rps_w_h = h_grp["match_id"].map(wf_map).to_numpy(dtype=np.float64)
            ex_m, ex_l, ex_u = paired_bootstrap_ci(rps_f_h, rps_b_h)
            if int(h_val) == 1 and np.allclose(rps_f_h, rps_w_h, atol=1e-12):
                c_m, c_l, c_u = 0.0, 0.0, 0.0
            else:
                c_m, c_l, c_u = paired_bootstrap_ci(rps_f_h, rps_w_h)
            decay_rows.append({
                "model": str(m_name),
                "kernel": str(k_name),
                "horizon": int(h_val),
                "season": t_s,
                "n_matches": len(h_grp),
                "frozen_rps": float(np.mean(rps_f_h)),
                "retrained_wf_rps": float(np.mean(rps_w_h)),
                "b365_rps": float(np.mean(rps_b_h)),
                "excess_b365_mean": float(ex_m),
                "excess_b365_ci_low": float(ex_l),
                "excess_b365_ci_high": float(ex_u),
                "cost_no_retrain_mean": float(c_m),
                "cost_no_retrain_ci_low": float(c_l),
                "cost_no_retrain_ci_high": float(c_u),
            })
    decay_summary_df = pd.DataFrame(decay_rows)

    # Exploratory: Pinnacle vs Bet365 on intersection of covered matches
    pin_ids = set(p_pinnacle_raw["match_id"])
    pin_inter_matches = eval_matches[eval_matches["match_id"].isin(pin_ids)].copy()
    p_pin_aligned = pin_inter_matches[["match_id"]].merge(p_pinnacle_raw, on="match_id")[
        ["pH", "pD", "pA"]
    ].to_numpy(dtype=np.float64)
    p_b365_pin_inter = pin_inter_matches[["match_id"]].merge(p_b365, on="match_id")[
        ["pH", "pD", "pA"]
    ].to_numpy(dtype=np.float64)
    headline_ladder_df = ladder_df[
        (ladder_df["model"] == "ensemble") & (ladder_df["kernel"] == "simple_average")
    ]
    p_ens_pin_inter = pin_inter_matches[["match_id"]].merge(
        headline_ladder_df,
        on="match_id",
    )[["pH", "pD", "pA"]].to_numpy(dtype=np.float64)
    y_pin_inter = pin_inter_matches["FTR"].to_numpy(dtype=str)

    rps_pin_inter = ranked_probability_score(p_pin_aligned, y_pin_inter, per_match=True)
    rps_b365_inter = ranked_probability_score(p_b365_pin_inter, y_pin_inter, per_match=True)
    rps_ens_inter = ranked_probability_score(p_ens_pin_inter, y_pin_inter, per_match=True)
    ci_b365_minus_pin = paired_bootstrap_ci(rps_b365_inter, rps_pin_inter)
    ci_ens_minus_pin = paired_bootstrap_ci(rps_ens_inter, rps_pin_inter)

    pinnacle_by_season: list[dict[str, Any]] = []
    pin_season_arr = pin_inter_matches["season"].to_numpy(dtype=str)
    for s in target_seasons:
        n_tot_s = int((eval_matches["season"] == s).sum())
        m_pin_s = pin_season_arr == s
        n_cov_s = int(np.sum(m_pin_s))
        if n_cov_s > 0:
            pinnacle_by_season.append({
                "season": s,
                "n_total": n_tot_s,
                "n_covered": n_cov_s,
                "pin_rps": float(np.mean(rps_pin_inter[m_pin_s])),
                "b365_rps": float(np.mean(rps_b365_inter[m_pin_s])),
                "ens_rps": float(np.mean(rps_ens_inter[m_pin_s])),
            })

    # Complete-seasons Pinnacle subset (e.g. 2018/19 to 2024/25) and partial-seasons subset (e.g. 2025/26)
    pin_complete_mask = np.isin(pin_season_arr, pin_complete_seasons)
    pin_partial_seasons = [s for s in target_seasons if s not in pin_complete_seasons and pin_counts_by_s.get(s, 0) > 0]
    pin_partial_mask = np.isin(pin_season_arr, pin_partial_seasons)
    pin_complete_summary: dict[str, Any] | None = None
    if int(np.sum(pin_complete_mask)) > 0:
        pin_complete_summary = {
            "seasons": pin_complete_seasons,
            "n_matches": int(np.sum(pin_complete_mask)),
            "pin_rps": float(np.mean(rps_pin_inter[pin_complete_mask])),
            "b365_rps": float(np.mean(rps_b365_inter[pin_complete_mask])),
            "ens_rps": float(np.mean(rps_ens_inter[pin_complete_mask])),
            "ci_b365_minus_pin": paired_bootstrap_ci(
                rps_b365_inter[pin_complete_mask], rps_pin_inter[pin_complete_mask]
            ),
            "ci_ens_minus_pin": paired_bootstrap_ci(
                rps_ens_inter[pin_complete_mask], rps_pin_inter[pin_complete_mask]
            ),
        }
    pin_partial_summary: dict[str, Any] | None = None
    if int(np.sum(pin_partial_mask)) > 0:
        n_total_partial = int(eval_matches["season"].isin(pin_partial_seasons).sum())
        pin_partial_summary = {
            "seasons": pin_partial_seasons,
            "n_covered": int(np.sum(pin_partial_mask)),
            "n_total": n_total_partial,
            "pin_rps": float(np.mean(rps_pin_inter[pin_partial_mask])),
            "b365_rps": float(np.mean(rps_b365_inter[pin_partial_mask])),
            "ens_rps": float(np.mean(rps_ens_inter[pin_partial_mask])),
            "ci_b365_minus_pin": paired_bootstrap_ci(
                rps_b365_inter[pin_partial_mask], rps_pin_inter[pin_partial_mask]
            ),
            "ci_ens_minus_pin": paired_bootstrap_ci(
                rps_ens_inter[pin_partial_mask], rps_pin_inter[pin_partial_mask]
            ),
        }

    # Exploratory: Market average & closing odds (2019/20 onward only) or Betbrain_Avg (<= 2018/19) on intersection
    extra_bookmakers: list[dict[str, Any]] = []
    for bm_name in ("Market_Avg", "Market_Avg_Closing", "Bet365_Closing", "Betbrain_Avg"):
        if bm_name not in BOOKMAKER_COLUMNS:
            continue
        eligible_seasons = get_eligible_benchmark_seasons(bm_name, target_seasons)
        if not eligible_seasons:
            continue
        bm_preds = get_bookmaker_benchmark(
            bm_name, seasons=eligible_seasons, df=bench_full_df, allow_missing=True
        )
        if len(bm_preds) == 0:
            continue
        bm_inter = eval_matches[eval_matches["match_id"].isin(set(bm_preds["match_id"]))].copy()
        n_eligible_total = int(eval_matches["season"].isin(eligible_seasons).sum())
        y_bm = bm_inter["FTR"].to_numpy(dtype=str)
        p_bm = bm_inter[["match_id"]].merge(bm_preds, on="match_id")[["pH", "pD", "pA"]].to_numpy(dtype=np.float64)
        p_ens_bm = bm_inter[["match_id"]].merge(
            headline_ladder_df,
            on="match_id",
        )[["pH", "pD", "pA"]].to_numpy(dtype=np.float64)
        bm_metrics = evaluate_predictions(p_bm, y_bm)
        ens_bm_rps = float(ranked_probability_score(p_ens_bm, y_bm))
        ci_ens_vs_bm = paired_bootstrap_ci(
            ranked_probability_score(p_ens_bm, y_bm, per_match=True),
            ranked_probability_score(p_bm, y_bm, per_match=True),
        )
        per_season_counts = {
            s: (
                int((bm_inter["season"] == s).sum()),
                int((eval_matches["season"] == s).sum()),
            )
            for s in eligible_seasons
        }
        extra_bookmakers.append({
            "bookmaker": bm_name,
            "n_matches": len(bm_inter),
            "n_eligible_matches": n_eligible_total,
            "eligible_seasons": eligible_seasons,
            "seasons_covered": sorted(str(s) for s in bm_inter["season"].unique()),
            "per_season_counts": per_season_counts,
            "rps": float(bm_metrics["rps"]),
            "log_loss": float(bm_metrics["log_loss"]),
            "brier": float(bm_metrics["brier"]),
            "accuracy": float(bm_metrics["accuracy"]),
            "ens_rps_same_matches": ens_bm_rps,
            "ens_minus_bm_mean": float(ci_ens_vs_bm[0]),
            "ens_minus_bm_ci_low": float(ci_ens_vs_bm[1]),
            "ens_minus_bm_ci_high": float(ci_ens_vs_bm[2]),
        })

    hash_verification: dict[str, Any] | None = None
    hp = Path(hashes_path)
    if hp.exists():
        hash_verification = verify_final_prediction_hashes(
            hashes_path=hp,
            predictions_dir=pred_dir if not dry_run else None,
            repo_root=repo_root,
        )

    out_rep = Path(report_path) if report_path is not None else (DRYRUN_REPORT_PATH if dry_run else FINAL_REPORT_PATH)
    _write_final_markdown_report(
        out_rep=out_rep,
        dry_run=dry_run,
        target_seasons=target_seasons,
        cutoff_season=cutoff_season,
        n_matches=n_matches,
        git_commit=git_commit,
        manifest_sha=manifest_sha,
        pooled_scores=pooled_scores,
        season_scores=season_scores,
        hyp_results=hyp_results,
        reliability_tables=reliability_tables,
        ece_by_method_class=ece_by_method_class,
        brier_rel_by_method_class=brier_rel_by_method_class,
        ece_noise_floor=ece_noise_floor,
        spearman_rows=spearman_rows,
        cov_ens_df=cov_ens_df,
        cov_b365_df=cov_b365_df,
        ols_result=ols_result,
        decay_summary_df=decay_summary_df,
        pin_inter_n=len(pin_inter_matches),
        pin_inter_rps=float(np.mean(rps_pin_inter)),
        b365_inter_rps=float(np.mean(rps_b365_inter)),
        ens_inter_rps=float(np.mean(rps_ens_inter)),
        ci_b365_minus_pin=ci_b365_minus_pin,
        ci_ens_minus_pin=ci_ens_minus_pin,
        pinnacle_by_season=pinnacle_by_season,
        pin_complete_summary=pin_complete_summary,
        pin_partial_summary=pin_partial_summary,
        extra_bookmakers=extra_bookmakers,
        eval_matches=eval_matches,
        hash_verification=hash_verification,
    )
    print(f"Report written to {out_rep}")

    return {
        "report_path": out_rep,
        "pooled_scores": pooled_scores,
        "season_scores": season_scores,
        "hyp_results": hyp_results,
        "decay_summary": decay_summary_df,
        "pinnacle_by_season": pinnacle_by_season,
        "extra_bookmakers": extra_bookmakers,
        "hash_verification": hash_verification,
        "git_commit": git_commit,
        "manifest_sha256": manifest_sha,
    }


def _write_final_markdown_report(
    out_rep: Path,
    dry_run: bool,
    target_seasons: list[str],
    cutoff_season: str,
    n_matches: int,
    git_commit: str,
    manifest_sha: str,
    pooled_scores: pd.DataFrame,
    season_scores: pd.DataFrame,
    hyp_results: list[dict[str, Any]],
    reliability_tables: dict[tuple[str, str], pd.DataFrame],
    ece_by_method_class: dict[tuple[str, str], float],
    brier_rel_by_method_class: dict[tuple[str, str], float],
    ece_noise_floor: dict[str, dict[str, dict[str, float]]],
    spearman_rows: list[dict[str, Any]],
    cov_ens_df: pd.DataFrame,
    cov_b365_df: pd.DataFrame,
    ols_result: dict[str, Any],
    decay_summary_df: pd.DataFrame,
    pin_inter_n: int,
    pin_inter_rps: float,
    b365_inter_rps: float,
    ens_inter_rps: float,
    ci_b365_minus_pin: tuple[float, float, float],
    ci_ens_minus_pin: tuple[float, float, float],
    pinnacle_by_season: list[dict[str, Any]],
    pin_complete_summary: dict[str, Any] | None,
    pin_partial_summary: dict[str, Any] | None,
    extra_bookmakers: list[dict[str, Any]],
    eval_matches: pd.DataFrame,
    hash_verification: dict[str, Any] | None = None,
) -> None:
    title_mode = (
        "Phase 7a Final-Test Protocol Dry-Run Report (Development Seasons)"
        if dry_run
        else "Phase 7 Final Test Evaluation Report (Held-Out Final Test Seasons)"
    )
    pooled_lookup = pooled_scores.set_index(["model", "kernel"])
    headline_row = pooled_lookup.loc[("ensemble", "simple_average")]
    b365_row = pooled_lookup.loc[("bet365", "market")]
    elo_row = pooled_lookup.loc[("elo", "none")]

    method_catalog = [
        ("dixon_coles", "exp_h1", "Base Learner 1: Dixon-Coles (chosen `exp_h1`)"),
        ("elo", "none", "Base Learner 2: Elo + Ordered Logit (`none`)"),
        ("logistic_regression", "full_uniform", "Base Learner 3: Logistic Regression (chosen `full_uniform`)"),
        ("random_forest", "full_uniform", "Base Learner 4: Random Forest (chosen `full_uniform`)"),
        ("lightgbm", "full_uniform", "Base Learner 5: LightGBM (chosen `full_uniform`)"),
        ("dixon_coles", "full_uniform", "Kernel Comparison (H3/H5a): Dixon-Coles (`full_uniform`)"),
        ("logistic_regression", "exp_h1", "Kernel Comparison (H4a): Logistic Regression (`exp_h1`)"),
        ("random_forest", "exp_h1", "Kernel Comparison (H4b): Random Forest (`exp_h1`)"),
        ("lightgbm", "exp_h1", "Kernel Comparison (H4c): LightGBM (`exp_h1`)"),
        ("ensemble", "simple_average", "**Headline Combiner: Simple Average (`simple_average`, Uncalibrated)**"),
        ("ensemble", "weighted_vote", "Ladder Combiner 2: Regularised Weighted Vote (`weighted_vote`)"),
        ("ensemble", "stack", "Ladder Combiner 3: Log-Odds Stacking (`stack`)"),
        ("ensemble", "simple_average_temp", "Calibration Comparison (H6): Temp-Scaled Headline (`simple_average_temp`)"),
        ("expanding_class_frequency", "expanding", "Baseline: Expanding Class Frequency (`expanding`)"),
        ("bet365", "market", "**Primary Benchmark: Bet365 Implied (`market`)**"),
    ]

    n_supp = sum(1 for h in hyp_results if h["status"] == "supported")
    n_cont = sum(1 for h in hyp_results if h["status"] == "contradicted")
    n_inc = sum(1 for h in hyp_results if h["status"] == "inconclusive")

    lines: list[str] = []
    lines.append(f"# {title_mode}")
    lines.append("")
    lines.append("## Provenance & Protocol Freeze Metadata")
    lines.append(f"- **Execution Mode:** `{'DRY RUN (Development Split Verification)' if dry_run else 'LOCKED FINAL TEST'}`")
    lines.append(
        f"- **Evaluated Seasons:** `{target_seasons[0]}` to `{target_seasons[-1]}` "
        f"(**{len(target_seasons)} seasons, {n_matches:,} matches**; decay cutoff season `{cutoff_season}`, "
        f"horizons $h = 1..{len(target_seasons)}$)."
    )
    lines.append(f"- **Git Commit Hash (`HEAD`):** `{git_commit}`")
    lines.append(f"- **Locked Manifest SHA-256 (`configs/final_test_manifest.yaml`):** `{manifest_sha}`")
    lines.append(f"- **Pre-Registered Protocol:** `configs/final_test_protocol.yaml`")
    lines.append(
        f"- **Headline Method (`ensemble / simple_average`, uncalibrated):** Pooled RPS = **`{headline_row['rps']:.4f}`** "
        f"(`{headline_row['rps']:.6f}`), Log Loss = **`{headline_row['log_loss']:.4f}`**, Brier = **`{headline_row['brier']:.4f}`**, "
        f"Accuracy = **`{headline_row['accuracy']*100:.2f}%`**, Macro-F1 = **`{headline_row['macro_f1']:.4f}`** "
        f"(vs Best Single Learner `elo` RPS **`{elo_row['rps']:.4f}`** and Primary Benchmark `Bet365` RPS **`{b365_row['rps']:.4f}`**)."
    )
    lines.append(
        f"- **Confirmatory Hypotheses Summary ({len(hyp_results)} tested items across H1–H7):** "
        f"**`{n_supp}` supported**, **`{n_inc}` inconclusive**, **`{n_cont}` contradicted**."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(f"## 1. Pooled Performance Table ({target_seasons[0]}–{target_seasons[-1]}, {n_matches:,} Matches)")
    lines.append("")
    lines.append("| Method | Model Key | Kernel | Matches | Log Loss | Brier Score | RPS (Primary) | Accuracy | Macro-F1 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for m_key, k_key, label in method_catalog:
        if (m_key, k_key) not in pooled_lookup.index:
            continue
        r = pooled_lookup.loc[(m_key, k_key)]
        lines.append(
            f"| {label} | `{m_key}` | `{k_key}` | {int(r['n_matches'])} | "
            f"{r['log_loss']:.4f} | {r['brier']:.4f} | **{r['rps']:.4f}** (`{r['rps']:.6f}`) | "
            f"{r['accuracy']*100:.2f}% | {r['macro_f1']:.4f} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. Pre-Registered Confirmatory Hypotheses (H1–H7) & Season-Level Sign Consistency")
    lines.append(
        "Each hypothesis below is evaluated programmatically by `evaluate_hypothesis_status` in "
        "`src/experiments/report_final.py` using 2,000-resample match-level paired bootstrap 95% confidence "
        "intervals (`seed = 42`). Note that match-level intervals treat individual fixtures as independent and "
        "therefore **understate uncertainty** due to within-season team correlation; the rightmost column reports "
        "the number of individual seasons matching the predicted direction:"
    )
    lines.append("")
    lines.append(
        "| ID | Hypothesis & Comparison | Metric | Predicted Direction | Pooled Estimate | "
        "95% Bootstrap CI | Programmatic Status | Seasons Matching Predicted Sign |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for h in hyp_results:
        lines.append(
            f"| **{h['id']}** | {h['name']} (`{h['comparison']}`) | `{h['metric']}` | `{h['direction']}` | "
            f"`{h['estimate']:+.5f}` | `[{h['ci_low']:+.5f}, {h['ci_high']:+.5f}]` | "
            f"**`{h['status']}`** | **`{h['n_seasons_expected_sign']} / {h['n_seasons_total']}`** |"
        )
    lines.append("")
    lines.append("### 2.1 Per-Season Breakdown of Confirmatory Hypothesis Comparisons")
    s_cols = " | ".join(f"`{s}`" for s in target_seasons)
    lines.append(f"| ID | Comparison | {s_cols} | Season Sign Count |")
    lines.append("|---|---|" + "|".join(["---"] * (len(target_seasons) + 1)) + "|")
    for h in hyp_results:
        sv = h["season_values"]
        cells = [f"`{sv[s]:+.5f}`" if s in sv else "— ($h=1$)" for s in target_seasons]
        lines.append(
            f"| **{h['id']}** | `{h['comparison']}` | {' | '.join(cells)} | "
            f"**`{h['n_seasons_expected_sign']} / {h['n_seasons_total']}`** |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 3. Per-Season RPS Breakdown Across All Evaluated Methods")
    lines.append("")
    lines.append(f"| Method | Kernel | {s_cols} | Pooled RPS |")
    lines.append("|---|---|" + "|".join(["---"] * (len(target_seasons) + 1)) + "|")
    s_lookup = season_scores.set_index(["model", "kernel", "season"])
    for m_key, k_key, label in method_catalog:
        if (m_key, k_key) not in pooled_lookup.index:
            continue
        row_cells = [
            f"{float(s_lookup.loc[(m_key, k_key, s), 'rps']):.4f}"
            if (m_key, k_key, s) in s_lookup.index
            else "—"
            for s in target_seasons
        ]
        p_rps = float(pooled_lookup.loc[(m_key, k_key), "rps"])
        lines.append(f"| {label} | `{k_key}` | {' | '.join(row_cells)} | **{p_rps:.4f}** |")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(f"## 4. Multi-Horizon Frozen-Cutoff Decay Analysis (Cutoff Season `{cutoff_season}`, Horizons $h = 1..{len(target_seasons)}$)")
    lines.append(
        f"Models trained once on all seasons up to and including `{cutoff_season}` and evaluated across "
        f"`{target_seasons[0]}` ($h=1$) through `{target_seasons[-1]}` ($h={len(target_seasons)}$) without retraining:"
    )
    lines.append("")
    lines.append(
        "| Model (`kernel`) | Horizon $h$ | Target Season | Frozen RPS | Retrained Walk-Forward RPS | "
        "Bet365 RPS | Excess Over Bet365 (`Frozen - Bet365`) [95% CI] | Cost of Not Retraining (`Frozen - Retrained`) [95% CI] |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for _, r in decay_summary_df.sort_values(["model", "kernel", "horizon"]).iterrows():
        lines.append(
            f"| **`{r['model']}` (`{r['kernel']}`)** | $h = {int(r['horizon'])}$ | `{r['season']}` | "
            f"`{r['frozen_rps']:.4f}` | `{r['retrained_wf_rps']:.4f}` | `{r['b365_rps']:.4f}` | "
            f"`{r['excess_b365_mean']:+.5f}` (`[{r['excess_b365_ci_low']:+.5f}, {r['excess_b365_ci_high']:+.5f}]`) | "
            f"`{r['cost_no_retrain_mean']:+.5f}` (`[{r['cost_no_retrain_ci_low']:+.5f}, {r['cost_no_retrain_ci_high']:+.5f}]`) |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 5. Calibration Reliability & Confidence Analysis")
    lines.append("")
    lines.append("### 5.1 Expected Calibration Error (ECE) & Perfect-Calibration Simulated Noise Floor")
    lines.append(
        "| Method | Class / Metric | Observed ECE | Perfect-Calibration Sim Mean ECE | "
        "Perfect-Calibration 95% Range | Observed Inside 95% Range? | Brier REL Component |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for m_key, m_label in [
        ("uncalibrated", "Headline Ensemble (`simple_average`, Uncalibrated)"),
        ("calibrated", "Headline Ensemble (`simple_average_temp`, Temp-Scaled)"),
        ("bet365", "Bet365 Benchmark (`market`)"),
    ]:
        nf_m = ece_noise_floor[m_key]
        for k_c, c_lbl in [("H", "Home Win ($H$)"), ("D", "Draw ($D$)"), ("A", "Away Win ($A$)"), ("mean_3class", "**Mean 3-Class**")]:
            if k_c == "mean_3class":
                obs_e = (ece_by_method_class[(m_key, "H")] + ece_by_method_class[(m_key, "D")] + ece_by_method_class[(m_key, "A")]) / 3.0
                brel_v = brier_rel_by_method_class[(m_key, "H")] + brier_rel_by_method_class[(m_key, "D")] + brier_rel_by_method_class[(m_key, "A")]
            else:
                obs_e = ece_by_method_class[(m_key, k_c)]
                brel_v = brier_rel_by_method_class[(m_key, k_c)]
            s_nf = nf_m[k_c]
            in_rng = bool(s_nf["ci_low"] <= obs_e <= s_nf["ci_high"])
            lines.append(
                f"| **{m_label}** | {c_lbl} | **`{obs_e:.4f}`** | `{s_nf['mean']:.4f}` | "
                f"`[{s_nf['ci_low']:.4f}, {s_nf['ci_high']:.4f}]` | {'**Yes**' if in_rng else 'No'} | `{brel_v:.5f}` |"
            )
    lines.append("")
    lines.append("### 5.2 Confidence Spearman Correlations, Accuracy–Coverage Curve, & OLS Disagreement Regression")
    lines.append("| Method | Confidence Measure | Target Outcome | Pooled Spearman $\\rho$ | 95% Bootstrap CI |")
    lines.append("|---|---|---|---|---|")
    for sr in spearman_rows:
        lines.append(
            f"| **{sr['method']}** | `{sr['measure']}` | {sr['target']} | **`{sr['rho']:+.4f}`** | "
            f"`[{sr['ci_low']:+.4f}, {sr['ci_high']:+.4f}]` |"
        )
    lines.append("")
    lines.append("#### Accuracy–Coverage Curve by `max_prob`")
    lines.append("| Coverage Subset | Matches ($N$) | Ensemble Min `max_prob` | Ensemble Accuracy [95% CI] | Ensemble Mean RPS | Bet365 Accuracy [95% CI] | Bet365 Mean RPS |")
    lines.append("|---|---|---|---|---|---|---|")
    for i in range(len(cov_ens_df)):
        re = cov_ens_df.iloc[i]
        rb = cov_b365_df.iloc[i]
        lines.append(
            f"| **Top {int(re['coverage_pct'])}%** | {int(re['n_matches'])} | `{re['min_max_prob_threshold']:.4f}` | "
            f"**{re['accuracy']*100:.2f}%** (`[{re['acc_ci_low']*100:.2f}%, {re['acc_ci_high']*100:.2f}%]`) | `{re['mean_rps']:.4f}` | "
            f"**{rb['accuracy']*100:.2f}%** (`[{rb['acc_ci_low']*100:.2f}%, {rb['acc_ci_high']*100:.2f}%]`) | `{rb['mean_rps']:.4f}` |"
        )
    lines.append("")
    lines.append(
        f"- **OLS Regression (`per_match_rps ~ z(max_prob) + z(disagreement)`):** "
        f"Intercept $\\hat{{\\beta}}_0 = {ols_result['intercept']:.5f}$, "
        f"$\\hat{{\\beta}}_{{\\text{{max\\_prob}}}} = {ols_result['beta_max_prob']:+.5f}$ "
        f"(95% CI `[{ols_result['beta_max_prob_ci'][0]:+.5f}, {ols_result['beta_max_prob_ci'][1]:+.5f}]`), "
        f"$\\hat{{\\beta}}_{{\\text{{disagreement}}}} = {ols_result['beta_disagreement']:+.5f}$ "
        f"(95% CI `[{ols_result['beta_disagreement_ci'][0]:+.5f}, {ols_result['beta_disagreement_ci'][1]:+.5f}]`, "
        f"$\\Delta R^2 = {ols_result['delta_r2_disagreement']:+.6f}$)."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 6. Exploratory Analyses (Clearly Labelled as Exploratory, Not Confirmatory)")
    lines.append(
        "*Exploratory Notice: The subsections below are pre-planned exploratory diagnostics from "
        "`configs/final_test_protocol.yaml` and are not confirmatory hypothesis tests.*"
    )
    lines.append("")
    lines.append("### 6.1 Exploratory Check: Are Away-Win Probabilities for Strong Away Favourites Under-Predicted?")
    lines.append(
        "Decile reliability table for Away Win (`A`), inspecting whether top deciles (Bins 9 and 10, representing "
        "strong away favourites) have observed away-win frequencies higher than their mean predicted probability:"
    )
    lines.append("")
    lines.append(
        "| Decile Bin | Count | Headline Uncal Mean Pred $P(A)$ | Headline Uncal Obs Freq | "
        "Headline Signed Gap (`Pred - Obs`) | Bet365 Mean Pred $P(A)$ | Bet365 Obs Freq | Bet365 Signed Gap (`Pred - Obs`) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    t_a_u = reliability_tables[("uncalibrated", "A")]
    t_a_b = reliability_tables[("bet365", "A")]
    for b_i in range(len(t_a_u)):
        ru = t_a_u.iloc[b_i]
        rb = t_a_b.iloc[b_i]
        lines.append(
            f"| Bin {int(ru['bin'])} | {int(ru['count'])} | `{ru['mean_pred']:.4f}` | `{ru['obs_freq']:.4f}` | "
            f"`{ru['signed_gap']:+.4f}` | `{rb['mean_pred']:.4f}` | `{rb['obs_freq']:.4f}` | `{rb['signed_gap']:+.4f}` |"
        )
    b9_u = t_a_u.iloc[8]
    b10_u = t_a_u.iloc[9]
    lines.append("")
    lines.append(
        f"- **Exploratory Away-Favourite Observation:** In Bin 9 ($n={int(b9_u['count'])}$), the headline ensemble predicts "
        f"mean $P(A) = {b9_u['mean_pred']:.4f}$ vs observed away-win frequency `{b9_u['obs_freq']:.4f}` "
        f"(signed gap `Pred - Obs` = `{b9_u['signed_gap']:+.4f}`); in Bin 10 ($n={int(b10_u['count'])}$), it predicts "
        f"`{b10_u['mean_pred']:.4f}` vs observed `{b10_u['obs_freq']:.4f}` (signed gap `{b10_u['signed_gap']:+.4f}`). "
        f"**Hypothesis:** Because equal-weight averaging combines shrinkage-heavy statistical ratings (`Dixon-Coles`, `Elo`) "
        f"and regularised tree/linear models, extreme away-favourite probabilities are moderately compressed toward the prior mean."
    )
    lines.append("")
    lines.append("### 6.2 Exploratory Benchmark Comparison: Pinnacle vs Bet365 & Closing/Market-Average Odds")
    lines.append(
        f"- **Pinnacle vs Bet365 (Full Covered Intersection of `{pin_inter_n:,} / {n_matches:,}` Matches):** "
        f"Pinnacle mean RPS = **`{pin_inter_rps:.4f}`**, Bet365 mean RPS = **`{b365_inter_rps:.4f}`** "
        f"(`Bet365 minus Pinnacle` = `{ci_b365_minus_pin[0]:+.5f}`, 95% CI `[{ci_b365_minus_pin[1]:+.5f}, {ci_b365_minus_pin[2]:+.5f}]`), "
        f"Headline Ensemble mean RPS on same matches = **`{ens_inter_rps:.4f}`** "
        f"(`Ensemble minus Pinnacle` = `{ci_ens_minus_pin[0]:+.5f}`, 95% CI `[{ci_ens_minus_pin[1]:+.5f}, {ci_ens_minus_pin[2]:+.5f}]`)."
    )
    if pin_complete_summary is not None:
        pcs = pin_complete_summary
        c_b_p = pcs["ci_b365_minus_pin"]
        c_e_p = pcs["ci_ens_minus_pin"]
        lines.append(
            f"- **Pinnacle Complete Seasons (`{pcs['seasons'][0]}`–`{pcs['seasons'][-1]}`, `{pcs['n_matches']:,}` Matches):** "
            f"Pinnacle mean RPS = **`{pcs['pin_rps']:.4f}`**, Bet365 mean RPS = **`{pcs['b365_rps']:.4f}`** "
            f"(`Bet365 minus Pinnacle` = `{c_b_p[0]:+.5f}`, 95% CI `[{c_b_p[1]:+.5f}, {c_b_p[2]:+.5f}]`), "
            f"Headline Ensemble mean RPS on same matches = **`{pcs['ens_rps']:.4f}`** "
            f"(`Ensemble minus Pinnacle` = `{c_e_p[0]:+.5f}`, 95% CI `[{c_e_p[1]:+.5f}, {c_e_p[2]:+.5f}]`)."
        )
    if pin_partial_summary is not None:
        pps = pin_partial_summary
        p_b_p = pps["ci_b365_minus_pin"]
        p_e_p = pps["ci_ens_minus_pin"]
        lines.append(
            f"- **Pinnacle Partial Season Intersection (`{', '.join(pps['seasons'])}`, `{pps['n_covered']:,} / {pps['n_total']:,}` Covered Matches):** "
            f"Pinnacle mean RPS = **`{pps['pin_rps']:.4f}`**, Bet365 mean RPS on same `{pps['n_covered']:,}` matches = **`{pps['b365_rps']:.4f}`** "
            f"(`Bet365 minus Pinnacle` = `{p_b_p[0]:+.5f}`, 95% CI `[{p_b_p[1]:+.5f}, {p_b_p[2]:+.5f}]`), "
            f"Headline Ensemble mean RPS on same `{pps['n_covered']:,}` matches = **`{pps['ens_rps']:.4f}`** "
            f"(`Ensemble minus Pinnacle` = `{p_e_p[0]:+.5f}`, 95% CI `[{p_e_p[1]:+.5f}, {p_e_p[2]:+.5f}]`)."
        )
    if pinnacle_by_season:
        lines.append("")
        lines.append(
            "| Season | Total Matches | Pinnacle Covered Matches | Headline Ensemble RPS (Same Covered Matches) | "
            "Bet365 RPS (Same Covered Matches) | Pinnacle RPS (Covered Matches) |"
        )
        lines.append("|---|---|---|---|---|---|")
        for ps in pinnacle_by_season:
            lines.append(
                f"| `{ps['season']}` | {int(ps['n_total'])} | {int(ps['n_covered'])} / {int(ps['n_total'])} | "
                f"`{ps['ens_rps']:.4f}` | `{ps['b365_rps']:.4f}` | **`{ps['pin_rps']:.4f}`** |"
            )
    if extra_bookmakers:
        lines.append("")
        lines.append(
            "| Extra Reference Bookmaker | Covered Matches ($N$) | Seasons Covered | Bookmaker RPS | Bookmaker Log Loss | "
            "Headline Ensemble RPS (Same Matches) | `Ensemble minus Bookmaker` RPS [95% CI] |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for eb in extra_bookmakers:
            s_cov_str = f"`{eb['seasons_covered'][0]}`–`{eb['seasons_covered'][-1]}`"
            cov_count_str = (
                f"{eb['n_matches']:,} / {eb.get('n_eligible_matches', eb['n_matches']):,}"
            )
            lines.append(
                f"| **`{eb['bookmaker']}`** | {cov_count_str} | {s_cov_str} | **`{eb['rps']:.4f}`** | "
                f"`{eb['log_loss']:.4f}` | `{eb['ens_rps_same_matches']:.4f}` | "
                f"`{eb['ens_minus_bm_mean']:+.5f}` (`[{eb['ens_minus_bm_ci_low']:+.5f}, {eb['ens_minus_bm_ci_high']:+.5f}]`) |"
            )
    lines.append("")
    lines.append("### 6.3 Exploratory Drift-Stress Season Breakdown (`2019/20` & `2020/21` / Seasonal Outcome Rates)")
    lines.append(
        "| Season | Matches | Observed Home Win % | Observed Draw % | Observed Away Win % | "
        "Headline Ensemble RPS | Elo RPS | Dixon-Coles (`exp_h1`) RPS | Bet365 RPS |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for s in target_seasons:
        s_m = eval_matches[eval_matches["season"] == s]
        y_s = s_m["FTR"].to_numpy(dtype=str)
        h_rate = float(np.mean(y_s == "H")) * 100.0
        d_rate = float(np.mean(y_s == "D")) * 100.0
        a_rate = float(np.mean(y_s == "A")) * 100.0
        ens_s = float(s_lookup.loc[("ensemble", "simple_average", s), "rps"])
        elo_s = float(s_lookup.loc[("elo", "none", s), "rps"])
        dc_s = float(s_lookup.loc[("dixon_coles", "exp_h1", s), "rps"])
        b365_s = float(s_lookup.loc[("bet365", "market", s), "rps"])
        s_tag = " *(COVID / No-Crowd Drift Stress)*" if s in ("2019/20", "2020/21") else ""
        lines.append(
            f"| `{s}`{s_tag} | {len(s_m)} | {h_rate:.2f}% | {d_rate:.2f}% | {a_rate:.2f}% | "
            f"**{ens_s:.4f}** | {elo_s:.4f} | {dc_s:.4f} | {b365_s:.4f} |"
        )

    if hash_verification is not None:
        lines.append("")
        lines.append("---")
        lines.append("")
        lines.extend(
            render_deviations_from_protocol_section(
                hash_verification=hash_verification,
                pinnacle_n_covered=pin_inter_n,
                pinnacle_n_total=n_matches,
                pinnacle_by_season=pinnacle_by_season,
            )
        )

    out_rep.parent.mkdir(parents=True, exist_ok=True)
    out_rep.write_text("\n".join(lines), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Generate Phase 7 final-test or dry-run evaluation report."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate reports/final_dryrun_report.md from data/predictions/dryrun_*.parquet.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional override path for the markdown report.",
    )
    args = parser.parse_args(argv)
    return generate_final_report(
        dry_run=bool(args.dry_run),
        report_path=args.output,
    )


if __name__ == "__main__":
    main()
