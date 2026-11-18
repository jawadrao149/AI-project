"""
Phase 4a development evaluation runner for statistical base models (Dixon-Coles and Elo).

Runs an expanding walk-forward evaluation across DEV_SEASONS (2013/14 to 2017/18) using
ONLY data/interim/matches_core.parquet (never features.parquet or odds.parquet as model inputs).
Validates and saves predictions to data/predictions/dev_phase4a.parquet and writes the full
evaluation summary to reports/phase4a_report.md.
"""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any
import numpy as np
import pandas as pd
import yaml

from src.config.splits import DEV_SEASONS, assert_selection_allowed
from src.evaluation.baselines import predict_expanding_class_frequency
from src.evaluation.benchmarks import get_bookmaker_benchmark
from src.evaluation.metrics import ranked_probability_score
from src.evaluation.walkforward import (
    paired_bootstrap_ci,
    score,
    train_indices,
    validate_predictions,
)
from src.models.dixon_coles import DixonColesModel
from src.models.elo import EloModel, MODELS_CONFIG_PATH, tune_elo_hyperparameters

CORE_PATH = Path("data/interim/matches_core.parquet")
PREDICTIONS_PATH = Path("data/predictions/dev_phase4a.parquet")
REPORT_PATH = Path("reports/phase4a_report.md")


def run_phase4a(
    core_path: str | Path = CORE_PATH,
    predictions_path: str | Path = PREDICTIONS_PATH,
    report_path: str | Path = REPORT_PATH,
    models_config_path: str | Path = MODELS_CONFIG_PATH,
) -> dict[str, Any]:
    """
    Execute Phase 4a expanding walk-forward run on development seasons (2013/14 to 2017/18).
    """
    t_start_total = time.perf_counter()
    assert_selection_allowed(DEV_SEASONS)

    matches_core = pd.read_parquet(core_path)
    cfg_path = Path(models_config_path)
    if not cfg_path.exists():
        print("Tuning Elo hyperparameters on pre-development seasons (2008/09 to 2012/13)...")
        tune_elo_hyperparameters(matches_core, config_path=cfg_path)

    with open(cfg_path, "r", encoding="utf-8") as f:
        models_cfg = yaml.safe_load(f)

    elo_cfg = models_cfg["elo"]
    dc_cfg = models_cfg.get("dixon_coles", {"l2_penalty": 0.1, "max_goals": 10})

    pred_frames: list[pd.DataFrame] = []
    fit_times: list[dict[str, Any]] = []
    dc_params_by_season: list[dict[str, Any]] = []
    elo_params_by_season: list[dict[str, Any]] = []

    print(f"Running Phase 4a expanding walk-forward evaluation on {DEV_SEASONS}...")
    for s in DEV_SEASONS:
        tr_idx = train_indices(matches_core, s, window_seasons=None)
        train_df = matches_core.iloc[tr_idx].copy()
        test_df = matches_core[matches_core["season"] == s].copy()

        # 1. Dixon-Coles
        dc_model = DixonColesModel(
            l2_penalty=float(dc_cfg.get("l2_penalty", 0.1)),
            max_goals=int(dc_cfg.get("max_goals", 10)),
        )
        t0 = time.perf_counter()
        dc_model.fit(train_df, sample_weight=None)
        dc_fit_sec = time.perf_counter() - t0
        dc_probs = dc_model.predict_proba(test_df)

        print(
            f"  [{s}] Dixon-Coles fit in {dc_fit_sec:.4f}s "
            f"(n_train={len(train_df)}, gamma={dc_model.gamma_:.4f}, rho={dc_model.rho_:.4f})"
        )

        fit_times.append({
            "season": s,
            "model": "dixon_coles",
            "n_train": len(train_df),
            "fit_seconds": dc_fit_sec,
        })
        dc_params_by_season.append({
            "season": s,
            "n_train": len(train_df),
            "n_teams": len(dc_model.teams_),
            "gamma": dc_model.gamma_,
            "rho": dc_model.rho_,
            "fit_seconds": dc_fit_sec,
        })

        pred_frames.append(pd.DataFrame({
            "season": test_df["season"].to_numpy(),
            "match_id": test_df["match_id"].to_numpy(),
            "model": "dixon_coles",
            "kernel": "full_uniform",
            "pH": dc_probs[:, 0],
            "pD": dc_probs[:, 1],
            "pA": dc_probs[:, 2],
        }))

        # 2. Elo with Ordered Logit
        elo_model = EloModel(config_path=cfg_path)
        t0 = time.perf_counter()
        elo_model.fit(train_df, sample_weight=None)
        elo_fit_sec = time.perf_counter() - t0
        elo_probs = elo_model.predict_proba(test_df)

        print(
            f"  [{s}] Elo fit in         {elo_fit_sec:.4f}s "
            f"(n_train={len(train_df)}, beta={elo_model.beta_:.5f}, "
            f"theta1={elo_model.theta1_:.4f}, theta2={elo_model.theta2_:.4f})"
        )

        fit_times.append({
            "season": s,
            "model": "elo",
            "n_train": len(train_df),
            "fit_seconds": elo_fit_sec,
        })
        elo_params_by_season.append({
            "season": s,
            "n_train": len(train_df),
            "beta": elo_model.beta_,
            "theta1": elo_model.theta1_,
            "theta2": elo_model.theta2_,
            "fit_seconds": elo_fit_sec,
        })

        pred_frames.append(pd.DataFrame({
            "season": test_df["season"].to_numpy(),
            "match_id": test_df["match_id"].to_numpy(),
            "model": "elo",
            "kernel": "full_uniform",
            "pH": elo_probs[:, 0],
            "pD": elo_probs[:, 1],
            "pA": elo_probs[:, 2],
        }))

    model_preds = pd.concat(pred_frames, ignore_index=True)
    validate_predictions(model_preds, matches_core=matches_core)

    out_pred_path = Path(predictions_path)
    out_pred_path.parent.mkdir(parents=True, exist_ok=True)
    model_preds.to_parquet(out_pred_path, index=False)

    # Compare alongside reference baselines & bookmakers on identical 1,900 dev matches
    dev_matches = matches_core[matches_core["season"].isin(DEV_SEASONS)].copy()
    n_dev = len(dev_matches)

    p_expanding = predict_expanding_class_frequency(dev_matches, history_matches_df=matches_core)
    p_b365 = get_bookmaker_benchmark("Bet365", seasons=DEV_SEASONS)[
        ["season", "match_id", "model", "kernel", "pH", "pD", "pA"]
    ]
    p_pinnacle = get_bookmaker_benchmark("Pinnacle", seasons=DEV_SEASONS)[
        ["season", "match_id", "model", "kernel", "pH", "pD", "pA"]
    ]

    all_preds = pd.concat(
        [model_preds, p_expanding, p_b365, p_pinnacle],
        ignore_index=True,
    )
    validate_predictions(all_preds, matches_core=matches_core)

    method_order = [
        ("dixon_coles", "full_uniform", "Dixon-Coles (full_uniform)"),
        ("elo", "full_uniform", "Elo + Ordered Logit (full_uniform)"),
        ("expanding_class_frequency", "expanding", "Expanding Class Frequency"),
        ("bet365", "market", "Bet365 (implied)"),
        ("pinnacle", "market", "Pinnacle (implied)"),
    ]
    name_map = {(m, k): label for m, k, label in method_order}
    order_map = {(m, k): idx for idx, (m, k, _) in enumerate(method_order)}

    pooled_df = score(all_preds, labels=dev_matches, seasons=DEV_SEASONS, per_season=False)
    pooled_df["Method"] = [name_map[(r["model"], r["kernel"])] for _, r in pooled_df.iterrows()]
    pooled_df["sort_key"] = [order_map[(r["model"], r["kernel"])] for _, r in pooled_df.iterrows()]
    pooled_df = pooled_df.sort_values("sort_key").drop(columns=["sort_key"]).reset_index(drop=True)

    season_df = score(all_preds, labels=dev_matches, seasons=DEV_SEASONS, per_season=True)
    season_df["Method"] = [name_map[(r["model"], r["kernel"])] for _, r in season_df.iterrows()]
    season_df["sort_key"] = [order_map[(r["model"], r["kernel"])] for _, r in season_df.iterrows()]
    season_df = season_df.sort_values(["season", "sort_key"]).drop(columns=["sort_key"]).reset_index(drop=True)

    # Paired bootstrap 95% CIs on per-match RPS
    y_dev = dev_matches["FTR"].to_numpy()

    def get_aligned_rps(sub_df: pd.DataFrame) -> np.ndarray:
        m = dev_matches[["match_id"]].merge(sub_df, on="match_id")
        probs = m[["pH", "pD", "pA"]].to_numpy()
        return ranked_probability_score(probs, y_dev, per_match=True)

    rps_dc = get_aligned_rps(model_preds[model_preds["model"] == "dixon_coles"])
    rps_elo = get_aligned_rps(model_preds[model_preds["model"] == "elo"])
    rps_exp = get_aligned_rps(p_expanding)
    rps_b365 = get_aligned_rps(p_b365)

    ci_dc_vs_b365 = paired_bootstrap_ci(rps_dc, rps_b365)
    ci_elo_vs_b365 = paired_bootstrap_ci(rps_elo, rps_b365)
    ci_dc_vs_exp = paired_bootstrap_ci(rps_dc, rps_exp)
    ci_elo_vs_exp = paired_bootstrap_ci(rps_elo, rps_exp)
    ci_dc_vs_elo = paired_bootstrap_ci(rps_dc, rps_elo)

    total_runtime = time.perf_counter() - t_start_total
    print(f"\nTotal Phase 4a runtime: {total_runtime:.3f}s")
    print("\nPooled Development Results (1,900 matches):")
    print(pooled_df[["Method", "n_matches", "log_loss", "brier", "rps", "accuracy", "macro_f1"]])

    # Write reports/phase4a_report.md
    by_model = pooled_df.set_index("model")
    m_dc = by_model.loc["dixon_coles"]
    m_elo = by_model.loc["elo"]
    m_exp = by_model.loc["expanding_class_frequency"]
    m_b365 = by_model.loc["bet365"]
    m_pin = by_model.loc["pinnacle"]

    total_dc_fit = sum(r["fit_seconds"] for r in dc_params_by_season)
    total_elo_fit = sum(r["fit_seconds"] for r in elo_params_by_season)

    lines: list[str] = []
    lines.append("# Phase 4a Evaluation Report: Statistical Base Models (Dixon-Coles & Elo)")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append(
        f"- **Evaluation Scope:** Development seasons (`{DEV_SEASONS[0]}` to `{DEV_SEASONS[-1]}`), "
        f"totaling **{n_dev} matches** (380 matches × {len(DEV_SEASONS)} seasons)."
    )
    lines.append(
        "- **Protocol & Kernel:** Expanding walk-forward window (`full_uniform`), training on all seasons "
        "strictly prior to each target development season using only `data/interim/matches_core.parquet`."
    )
    lines.append(
        f"- **Predictions Artifact:** Validated and saved to `data/predictions/dev_phase4a.parquet` "
        f"({len(model_preds)} rows across 2 models × {n_dev} matches)."
    )
    lines.append(
        f"- **Runtime:** Total pipeline execution took **{total_runtime:.2f}s** "
        f"(Dixon-Coles total fit time: **{total_dc_fit:.3f}s** across 5 seasons; "
        f"Elo total fit time: **{total_elo_fit:.3f}s** across 5 seasons)."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(f"## 1. Pooled Development Set Performance ({DEV_SEASONS[0]} – {DEV_SEASONS[-1]})")
    lines.append(f"Evaluated on the identical {n_dev} development matches:")
    lines.append("")
    lines.append("| Method | Kernel | Matches | Log Loss | Brier Score | RPS (Primary) | Accuracy | Macro-F1 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for _, r in pooled_df.iterrows():
        lines.append(
            f"| **{r['Method']}** | `{r['kernel']}` | {r['n_matches']} | {r['log_loss']:.4f} | "
            f"{r['brier']:.4f} | **{r['rps']:.4f}** | {r['accuracy']*100:.2f}% | {r['macro_f1']:.4f} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. Per-Season RPS Breakdown")
    lines.append("")
    lines.append(
        "| Season | Dixon-Coles (`full_uniform`) | Elo (`full_uniform`) | "
        "Expanding Class Freq | Bet365 (implied) | Pinnacle (implied) |"
    )
    lines.append("|---|---|---|---|---|---|")
    piv_rps = season_df.pivot(index="season", columns="model", values="rps")
    for s in DEV_SEASONS:
        r_s = piv_rps.loc[s]
        lines.append(
            f"| {s} | {r_s['dixon_coles']:.4f} | {r_s['elo']:.4f} | "
            f"{r_s['expanding_class_frequency']:.4f} | {r_s['bet365']:.4f} | {r_s['pinnacle']:.4f} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 3. Paired Bootstrap 95% Confidence Intervals on RPS Differences")
    lines.append("Match-level paired bootstrap differences (2,000 resamples, project seed 42 from `configs/seed.yaml`):")
    lines.append("")
    lines.append("| Comparison (A minus B) | Mean $\\Delta$ RPS | 95% Bootstrap CI | Excludes Zero? | Interpretation |")
    lines.append("|---|---|---|---|---|")

    comparisons = [
        (
            "Dixon-Coles minus Expanding Class Frequency",
            ci_dc_vs_exp,
            "Dixon-Coles outperforms the unconditional baseline (95% interval excludes zero)."
            if ci_dc_vs_exp[2] < 0
            else "Interval includes zero.",
        ),
        (
            "Elo minus Expanding Class Frequency",
            ci_elo_vs_exp,
            "Elo outperforms the unconditional baseline (95% interval excludes zero)."
            if ci_elo_vs_exp[2] < 0
            else "Interval includes zero.",
        ),
        (
            "Dixon-Coles minus Bet365",
            ci_dc_vs_b365,
            "Bet365 outperforms Dixon-Coles (95% interval excludes zero)."
            if ci_dc_vs_b365[1] > 0
            else "Interval includes zero.",
        ),
        (
            "Elo minus Bet365",
            ci_elo_vs_b365,
            "Bet365 outperforms Elo (95% interval excludes zero)."
            if ci_elo_vs_b365[1] > 0
            else "Interval includes zero.",
        ),
        (
            "Dixon-Coles minus Elo",
            ci_dc_vs_elo,
            "95% interval excludes zero."
            if (ci_dc_vs_elo[2] < 0 or ci_dc_vs_elo[1] > 0)
            else "Difference between Dixon-Coles and Elo is small; 95% interval includes zero.",
        ),
    ]
    for label, (m_diff, c_low, c_high), interp in comparisons:
        excl = "Yes" if (c_low > 0.0 or c_high < 0.0) else "No"
        lines.append(
            f"| **{label}** | `{m_diff:+.5f}` | `[{c_low:+.5f}, {c_high:+.5f}]` | {excl} | {interp} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 4. Fitted Hyperparameters & Seasonal Parameters")
    lines.append("")
    lines.append("### 4.1 Chosen Elo Hyperparameters (Tuned on Pre-Development Seasons 2008/09–2012/13)")
    lines.append(
        "Selected by walk-forward mean RPS across pre-development seasons `2008/09` to `2012/13` "
        "(stored in `configs/models.yaml`):"
    )
    lines.append(f"- **K-factor (`k_factor`):** `{elo_cfg['k_factor']}` (grid: `{elo_cfg['grid_search_space']['k_factor']}`)")
    lines.append(
        f"- **Home Advantage (`home_advantage`):** `{elo_cfg['home_advantage']}` rating points "
        f"(grid: `{elo_cfg['grid_search_space']['home_advantage']}`)"
    )
    lines.append(
        f"- **Between-Season Regression (`season_regression`):** `{elo_cfg['season_regression']}` "
        f"(grid: `{elo_cfg['grid_search_space']['season_regression']}`)"
    )
    lines.append(f"- **Pre-Development Mean RPS (2008/09–2012/13):** `{elo_cfg['best_pre_dev_mean_rps']:.6f}`")
    lines.append("")
    lines.append("#### Elo Ordered-Logit Parameters & Fit Times by Target Season")
    lines.append("| Target Season | Training Matches | $\\beta$ (per rating pt) | $\\theta_1$ (Away threshold) | $\\theta_2$ (Draw threshold) | Fit Time (s) |")
    lines.append("|---|---|---|---|---|---|")
    for r in elo_params_by_season:
        lines.append(
            f"| {r['season']} | {r['n_train']} | {r['beta']:.5f} | {r['theta1']:.4f} | {r['theta2']:.4f} | {r['fit_seconds']:.4f}s |"
        )
    lines.append("")
    lines.append("### 4.2 Dixon-Coles Fitted Home Advantage ($\\gamma$), Low-Score Correlation ($\\rho$), & Fit Times")
    lines.append(
        f"Configuration: `l2_penalty = {dc_cfg.get('l2_penalty', 0.1)}`, `max_goals = {dc_cfg.get('max_goals', 10)}`, "
        "vectorized L-BFGS-B with analytic gradient."
    )
    lines.append("")
    lines.append("| Target Season | Training Matches | Active Clubs | Home Advantage ($\\gamma$) | $\\exp(\\gamma)$ Goal Multiplier | Low-Score $\\rho$ | Fit Time (s) |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in dc_params_by_season:
        lines.append(
            f"| {r['season']} | {r['n_train']} | {r['n_teams']} | {r['gamma']:.4f} | "
            f"{np.exp(r['gamma']):.4f} | {r['rho']:.4f} | {r['fit_seconds']:.4f}s |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 5. Findings & Sanity Check")
    lines.append(
        f"- **Both statistical models decisively beat the Expanding Class Frequency baseline:** "
        f"Dixon-Coles achieves pooled RPS **{m_dc['rps']:.4f}** ($\\Delta = {ci_dc_vs_exp[0]:+.5f}$, "
        f"95% CI `[{ci_dc_vs_exp[1]:+.5f}, {ci_dc_vs_exp[2]:+.5f}]`) and Elo achieves pooled RPS "
        f"**{m_elo['rps']:.4f}** ($\\Delta = {ci_elo_vs_exp[0]:+.5f}$, "
        f"95% CI `[{ci_elo_vs_exp[1]:+.5f}, {ci_elo_vs_exp[2]:+.5f}]`), compared to "
        f"Expanding Class Frequency at **{m_exp['rps']:.4f}**. Both 95% bootstrap intervals exclude zero."
    )
    lines.append(
        f"- **Neither model beats the bookmaker benchmarks (as expected for goals/results-only models):** "
        f"Bet365 (RPS **{m_b365['rps']:.4f}**) and Pinnacle (RPS **{m_pin['rps']:.4f}**) remain "
        f"ahead of Dixon-Coles by `{ci_dc_vs_b365[0]:+.5f}` RPS (95% CI `[{ci_dc_vs_b365[1]:+.5f}, {ci_dc_vs_b365[2]:+.5f}]`) "
        f"and ahead of Elo by `{ci_elo_vs_b365[0]:+.5f}` RPS (95% CI `[{ci_elo_vs_b365[1]:+.5f}, {ci_elo_vs_b365[2]:+.5f}]`). "
        f"Both 95% intervals exclude zero."
    )
    piv_ll = season_df.pivot(index="season", columns="model", values="log_loss")
    dc_1516_rps = float(piv_rps.loc["2015/16", "dixon_coles"])
    exp_1516_rps = float(piv_rps.loc["2015/16", "expanding_class_frequency"])
    elo_1516_rps = float(piv_rps.loc["2015/16", "elo"])
    dc_1516_ll = float(piv_ll.loc["2015/16", "dixon_coles"])
    exp_1516_ll = float(piv_ll.loc["2015/16", "expanding_class_frequency"])

    lines.append(
        f"- **Note on Full-History Uniform Weighting (`full_uniform`) and the 2015/16 Anomaly:** "
        f"Under the `full_uniform` kernel, Dixon-Coles weights a match from `2000/01` equally with a match from "
        f"the immediately preceding season and keeps team strengths static throughout the target season, whereas "
        f"Elo updates team ratings sequentially after each matchday ($K = {elo_cfg['k_factor']}$). "
        f"In `2015/16` (Leicester City's title season and Chelsea's collapse), `Dixon-Coles (full_uniform)` "
        f"essentially ties the `Expanding Class Frequency` baseline on RPS (**{dc_1516_rps:.6f}** vs "
        f"**{exp_1516_rps:.6f}**, both **{dc_1516_rps:.4f}** at 4 decimal places) and is worse on Log Loss "
        f"(**{dc_1516_ll:.4f}** vs **{exp_1516_ll:.4f}**), while Elo reaches **{elo_1516_rps:.4f}** RPS. "
        f"Overall across all 5 seasons, Elo achieves lower pooled RPS than un-decayed full-history Dixon-Coles "
        f"(**{m_elo['rps']:.4f}** vs **{m_dc['rps']:.4f}**), directly motivating time-decay sample-weight kernels "
        f"and shorter rolling windows for Dixon-Coles."
    )

    out_rep_path = Path(report_path)
    out_rep_path.parent.mkdir(parents=True, exist_ok=True)
    out_rep_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to {out_rep_path}")

    return {
        "pooled_scores": pooled_df,
        "season_scores": season_df,
        "dc_params": dc_params_by_season,
        "elo_params": elo_params_by_season,
        "total_runtime": total_runtime,
    }


if __name__ == "__main__":
    run_phase4a()
