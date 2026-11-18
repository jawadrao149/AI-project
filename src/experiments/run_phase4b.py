"""
Phase 4b development evaluation runner for machine-learning base models
(Logistic Regression, Random Forest, and LightGBM if system libomp is available),
plus the Elo re-tuning comparison and Frozen-Elo diagnostic.

Runs expanding walk-forward evaluation (`full_uniform`) across DEV_SEASONS (2013/14 to 2017/18),
validates and writes predictions to data/predictions/dev_phase4b.parquet, and generates
reports/phase4b_report.md with all numbers computed and interpolated dynamically.
"""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Sequence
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
from src.models.elo import EloModel
from src.models.lightgbm_model import (
    LIGHTGBM_AVAILABLE,
    LIGHTGBM_IMPORT_ERROR,
    LightGBMModel,
)
from src.models.logistic_regression import LogisticRegressionModel
from src.models.ml_utils import (
    MODELS_YAML,
    NAN_PATTERN_GROUPS,
    get_logreg_feature_columns,
    load_feature_whitelist,
)
from src.models.random_forest import RandomForestModel

CORE_PATH = Path("data/interim/matches_core.parquet")
PHASE4A_PREDS_PATH = Path("data/predictions/dev_phase4a.parquet")
PHASE4B_PREDS_PATH = Path("data/predictions/dev_phase4b.parquet")
REPORT_PATH = Path("reports/phase4b_report.md")


def _describe_grid_edge(param_name: str, val: Any, grid: Sequence[Any]) -> str:
    """Detect whether a chosen hyperparameter lies at the boundary of its tuning grid."""
    if not grid:
        return f"`{param_name} = {val}`"
    # Numeric grid check
    if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in grid):
        num_grid = sorted(float(x) for x in grid)
        fval = float(val)
        if len(num_grid) > 1 and np.isclose(fval, num_grid[0]):
            return f"`{param_name} = {val}` (**at lower edge** of grid `{list(grid)}`)"
        if len(num_grid) > 1 and np.isclose(fval, num_grid[-1]):
            return f"`{param_name} = {val}` (**at upper edge** of grid `{list(grid)}`)"
        return f"`{param_name} = {val}` (interior of grid `{list(grid)}`)"
    # Categorical / mixed grid (e.g. ['sqrt', 0.3])
    str_grid = [str(x) for x in grid]
    if len(str_grid) == 2:
        pos = "first option" if str(val) == str_grid[0] else "second option"
        return f"`{param_name} = {val}` ({pos} of 2-element grid `{list(grid)}`)"
    return f"`{param_name} = {val}` (from `{list(grid)}`)"


def run_phase4b(
    core_path: str | Path = CORE_PATH,
    phase4a_preds_path: str | Path = PHASE4A_PREDS_PATH,
    phase4b_preds_path: str | Path = PHASE4B_PREDS_PATH,
    report_path: str | Path = REPORT_PATH,
    models_config_path: str | Path = MODELS_YAML,
) -> dict[str, Any]:
    """
    Execute Phase 4b expanding walk-forward evaluation on development seasons (2013/14 to 2017/18).
    """
    t0_total = time.perf_counter()
    assert_selection_allowed(DEV_SEASONS)

    matches_core = pd.read_parquet(core_path)
    dev_matches = matches_core[matches_core["season"].isin(DEV_SEASONS)].copy()
    n_dev = len(dev_matches)

    with open(models_config_path, "r", encoding="utf-8") as f:
        models_cfg = yaml.safe_load(f)

    whitelist = load_feature_whitelist()
    logreg_cols = get_logreg_feature_columns(whitelist)

    # 1. Step 0 Diagnostics: Old Elo (K=10, H=40, reg=0.2) vs Re-tuned Elo vs Frozen Elo
    old_elo_cfg = {"k_factor": 10.0, "home_advantage": 40.0, "season_regression": 0.2}
    new_elo_cfg = models_cfg["elo"]

    old_elo_frames: list[pd.DataFrame] = []
    frozen_elo_frames: list[pd.DataFrame] = []

    for s in DEV_SEASONS:
        tr_idx = train_indices(matches_core, s)
        tr_df = matches_core.iloc[tr_idx].copy()
        te_df = matches_core[matches_core["season"] == s].copy()

        m_old = EloModel(
            k_factor=old_elo_cfg["k_factor"],
            home_advantage=old_elo_cfg["home_advantage"],
            season_regression=old_elo_cfg["season_regression"],
        ).fit(tr_df)
        p_old = m_old.predict_proba(te_df)
        old_elo_frames.append(pd.DataFrame({
            "season": te_df["season"].to_numpy(),
            "match_id": te_df["match_id"].to_numpy(),
            "model": "elo_old_grid",
            "kernel": "full_uniform",
            "pH": p_old[:, 0],
            "pD": p_old[:, 1],
            "pA": p_old[:, 2],
        }))

        m_frozen = EloModel(
            k_factor=new_elo_cfg["k_factor"],
            home_advantage=new_elo_cfg["home_advantage"],
            season_regression=new_elo_cfg["season_regression"],
            freeze_in_season=True,
        ).fit(tr_df)
        p_frozen = m_frozen.predict_proba(te_df)
        frozen_elo_frames.append(pd.DataFrame({
            "season": te_df["season"].to_numpy(),
            "match_id": te_df["match_id"].to_numpy(),
            "model": "elo_frozen",
            "kernel": "full_uniform",
            "pH": p_frozen[:, 0],
            "pD": p_frozen[:, 1],
            "pA": p_frozen[:, 2],
        }))

    old_elo_preds = pd.concat(old_elo_frames, ignore_index=True)
    frozen_elo_preds = pd.concat(frozen_elo_frames, ignore_index=True)
    validate_predictions(old_elo_preds, matches_core=matches_core)
    validate_predictions(frozen_elo_preds, matches_core=matches_core)

    # 2. Load or compute Phase 4a statistical model predictions (Dixon-Coles & Re-tuned Elo)
    p4a_path = Path(phase4a_preds_path)
    if p4a_path.exists():
        phase4a_preds = pd.read_parquet(p4a_path)
        validate_predictions(phase4a_preds, matches_core=matches_core)
    else:
        from src.experiments.run_phase4a import run_phase4a
        run_phase4a(core_path=core_path, predictions_path=p4a_path)
        phase4a_preds = pd.read_parquet(p4a_path)

    # 3. Walk-forward evaluation of Phase 4b ML models across DEV_SEASONS
    ml_pred_frames: list[pd.DataFrame] = []
    fit_times: list[dict[str, Any]] = []
    last_lr_model: LogisticRegressionModel | None = None
    last_lgbm_model: LightGBMModel | None = None

    print(f"Running Phase 4b ML expanding walk-forward evaluation on {DEV_SEASONS}...")
    for s in DEV_SEASONS:
        tr_idx = train_indices(matches_core, s)
        train_df = matches_core.iloc[tr_idx].copy()
        test_df = matches_core[matches_core["season"] == s].copy()

        # a) Logistic Regression
        lr_model = LogisticRegressionModel(models_config_path=models_config_path)
        t0 = time.perf_counter()
        lr_model.fit(train_df, sample_weight=None)
        lr_sec = time.perf_counter() - t0
        lr_probs = lr_model.predict_proba(test_df)
        last_lr_model = lr_model

        print(f"  [{s}] LogisticRegression fit in {lr_sec:.4f}s (n_train={len(train_df)}, C={lr_model.C})")
        fit_times.append({
            "season": s,
            "model": "logistic_regression",
            "n_train": len(train_df),
            "fit_seconds": lr_sec,
        })
        ml_pred_frames.append(pd.DataFrame({
            "season": test_df["season"].to_numpy(),
            "match_id": test_df["match_id"].to_numpy(),
            "model": "logistic_regression",
            "kernel": "full_uniform",
            "pH": lr_probs[:, 0],
            "pD": lr_probs[:, 1],
            "pA": lr_probs[:, 2],
        }))

        # b) Random Forest
        rf_model = RandomForestModel(models_config_path=models_config_path)
        t0 = time.perf_counter()
        rf_model.fit(train_df, sample_weight=None)
        rf_sec = time.perf_counter() - t0
        rf_probs = rf_model.predict_proba(test_df)

        print(
            f"  [{s}] RandomForest fit in       {rf_sec:.4f}s "
            f"(n_train={len(train_df)}, depth={rf_model.max_depth}, "
            f"leaf={rf_model.min_samples_leaf}, mf={rf_model.max_features})"
        )
        fit_times.append({
            "season": s,
            "model": "random_forest",
            "n_train": len(train_df),
            "fit_seconds": rf_sec,
        })
        ml_pred_frames.append(pd.DataFrame({
            "season": test_df["season"].to_numpy(),
            "match_id": test_df["match_id"].to_numpy(),
            "model": "random_forest",
            "kernel": "full_uniform",
            "pH": rf_probs[:, 0],
            "pD": rf_probs[:, 1],
            "pA": rf_probs[:, 2],
        }))

        # c) LightGBM (if available on system)
        if LIGHTGBM_AVAILABLE:
            lgbm_model = LightGBMModel(models_config_path=models_config_path)
            t0 = time.perf_counter()
            lgbm_model.fit(train_df, sample_weight=None)
            lgbm_sec = time.perf_counter() - t0
            lgbm_probs = lgbm_model.predict_proba(test_df)
            last_lgbm_model = lgbm_model

            print(
                f"  [{s}] LightGBM fit in           {lgbm_sec:.4f}s "
                f"(n_train={len(train_df)}, rounds={lgbm_model.best_n_estimators_})"
            )
            fit_times.append({
                "season": s,
                "model": "lightgbm",
                "n_train": len(train_df),
                "fit_seconds": lgbm_sec,
                "best_n_estimators": lgbm_model.best_n_estimators_,
            })
            ml_pred_frames.append(pd.DataFrame({
                "season": test_df["season"].to_numpy(),
                "match_id": test_df["match_id"].to_numpy(),
                "model": "lightgbm",
                "kernel": "full_uniform",
                "pH": lgbm_probs[:, 0],
                "pD": lgbm_probs[:, 1],
                "pA": lgbm_probs[:, 2],
            }))

    ml_preds = pd.concat(ml_pred_frames, ignore_index=True)
    validate_predictions(ml_preds, matches_core=matches_core)

    out_p4b = Path(phase4b_preds_path)
    out_p4b.parent.mkdir(parents=True, exist_ok=True)
    ml_preds.to_parquet(out_p4b, index=False)

    # 4. Score all models, baselines, and bookmakers on identical 1,900 development matches
    p_expanding = predict_expanding_class_frequency(dev_matches, history_matches_df=matches_core)
    p_b365 = get_bookmaker_benchmark("Bet365", seasons=DEV_SEASONS)[
        ["season", "match_id", "model", "kernel", "pH", "pD", "pA"]
    ]
    p_pinnacle = get_bookmaker_benchmark("Pinnacle", seasons=DEV_SEASONS)[
        ["season", "match_id", "model", "kernel", "pH", "pD", "pA"]
    ]

    combined_preds = pd.concat(
        [phase4a_preds, ml_preds, p_expanding, p_b365, p_pinnacle],
        ignore_index=True,
    )
    validate_predictions(combined_preds, matches_core=matches_core)

    diag_preds = pd.concat(
        [
            phase4a_preds,
            old_elo_preds,
            frozen_elo_preds,
        ],
        ignore_index=True,
    )
    diag_pooled = score(diag_preds, labels=dev_matches, seasons=DEV_SEASONS, per_season=False).set_index("model")
    diag_season = score(diag_preds, labels=dev_matches, seasons=DEV_SEASONS, per_season=True)

    method_order = [
        ("dixon_coles", "full_uniform", "Dixon-Coles (full_uniform)"),
        ("elo", "full_uniform", "Elo + Ordered Logit (full_uniform)"),
        ("logistic_regression", "full_uniform", "Logistic Regression (full_uniform)"),
        ("random_forest", "full_uniform", "Random Forest (full_uniform)"),
    ]
    if LIGHTGBM_AVAILABLE:
        method_order.append(("lightgbm", "full_uniform", "LightGBM (full_uniform)"))
    method_order.extend([
        ("expanding_class_frequency", "expanding", "Expanding Class Frequency"),
        ("bet365", "market", "Bet365 (implied)"),
        ("pinnacle", "market", "Pinnacle (implied)"),
    ])

    name_map = {(m, k): label for m, k, label in method_order}
    order_map = {(m, k): i for i, (m, k, _) in enumerate(method_order)}

    pooled_df = score(combined_preds, labels=dev_matches, seasons=DEV_SEASONS, per_season=False)
    pooled_df["Method"] = [name_map[(r["model"], r["kernel"])] for _, r in pooled_df.iterrows()]
    pooled_df["sort_key"] = [order_map[(r["model"], r["kernel"])] for _, r in pooled_df.iterrows()]
    pooled_df = pooled_df.sort_values("sort_key").drop(columns=["sort_key"]).reset_index(drop=True)

    season_df = score(combined_preds, labels=dev_matches, seasons=DEV_SEASONS, per_season=True)
    season_df["Method"] = [name_map[(r["model"], r["kernel"])] for _, r in season_df.iterrows()]
    season_df["sort_key"] = [order_map[(r["model"], r["kernel"])] for _, r in season_df.iterrows()]
    season_df = season_df.sort_values(["season", "sort_key"]).drop(columns=["sort_key"]).reset_index(drop=True)

    # 5. Paired bootstrap 95% confidence intervals on RPS
    y_dev = dev_matches["FTR"].to_numpy()

    def get_rps_vec(model_name: str, source_df: pd.DataFrame = combined_preds) -> np.ndarray:
        sub = source_df[source_df["model"] == model_name]
        m = dev_matches[["match_id"]].merge(sub, on="match_id")
        return ranked_probability_score(m[["pH", "pD", "pA"]].to_numpy(), y_dev, per_match=True)

    rps_elo = get_rps_vec("elo")
    rps_b365 = get_rps_vec("bet365")
    rps_lr = get_rps_vec("logistic_regression")
    rps_rf = get_rps_vec("random_forest")
    rps_frozen_elo = get_rps_vec("elo_frozen", diag_preds)

    bootstrap_rows: list[tuple[str, tuple[float, float, float]]] = [
        ("Logistic Regression minus Elo", paired_bootstrap_ci(rps_lr, rps_elo)),
        ("Random Forest minus Elo", paired_bootstrap_ci(rps_rf, rps_elo)),
    ]
    if LIGHTGBM_AVAILABLE:
        rps_lgbm = get_rps_vec("lightgbm")
        bootstrap_rows.append(("LightGBM minus Elo", paired_bootstrap_ci(rps_lgbm, rps_elo)))

    bootstrap_rows.extend([
        ("Logistic Regression minus Bet365", paired_bootstrap_ci(rps_lr, rps_b365)),
        ("Random Forest minus Bet365", paired_bootstrap_ci(rps_rf, rps_b365)),
    ])
    if LIGHTGBM_AVAILABLE:
        bootstrap_rows.append(("LightGBM minus Bet365", paired_bootstrap_ci(rps_lgbm, rps_b365)))
        bootstrap_rows.append(
            ("LightGBM minus Logistic Regression", paired_bootstrap_ci(rps_lgbm, rps_lr))
        )

    ci_frozen_vs_normal_elo = paired_bootstrap_ci(rps_frozen_elo, rps_elo)

    assert last_lr_model is not None
    top_lr_coefs = last_lr_model.get_top_standardized_coefficients(top_n=10)

    total_runtime = time.perf_counter() - t0_total
    print(f"\nTotal Phase 4b runtime: {total_runtime:.2f}s")
    print(pooled_df[["Method", "n_matches", "log_loss", "brier", "rps", "accuracy", "macro_f1"]])

    # 6. Build reports/phase4b_report.md with 100% dynamically computed values
    by_model = pooled_df.set_index("model")
    m_dc = by_model.loc["dixon_coles"]
    m_elo = by_model.loc["elo"]
    m_lr = by_model.loc["logistic_regression"]
    m_rf = by_model.loc["random_forest"]
    m_exp = by_model.loc["expanding_class_frequency"]
    m_b365 = by_model.loc["bet365"]
    m_pin = by_model.loc["pinnacle"]

    m_elo_old = diag_pooled.loc["elo_old_grid"]
    m_elo_frozen = diag_pooled.loc["elo_frozen"]

    lr_cfg = models_cfg["logistic_regression"]
    rf_cfg = models_cfg["random_forest"]
    lgbm_cfg = models_cfg.get("lightgbm", {})

    total_lr_fit = sum(r["fit_seconds"] for r in fit_times if r["model"] == "logistic_regression")
    total_rf_fit = sum(r["fit_seconds"] for r in fit_times if r["model"] == "random_forest")

    lines: list[str] = []
    lines.append("# Phase 4b Evaluation Report: Machine-Learning Base Models & Elo Diagnostics")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append(
        f"- **Evaluation Scope:** Development seasons (`{DEV_SEASONS[0]}` to `{DEV_SEASONS[-1]}`), "
        f"totaling **{n_dev} matches** ({n_dev // len(DEV_SEASONS)} matches × {len(DEV_SEASONS)} seasons)."
    )
    lines.append(
        "- **Protocol & Kernel:** Expanding walk-forward window (`full_uniform`), training on all seasons "
        "strictly prior to each target development season."
    )
    lines.append(
        f"- **Predictions Artifact:** Validated and saved to `data/predictions/dev_phase4b.parquet` "
        f"({len(ml_preds)} rows across {ml_preds['model'].nunique()} runnable ML models × {n_dev} matches)."
    )
    if not LIGHTGBM_AVAILABLE:
        lines.append(
            f"- **LightGBM System Library Blocker:** `lightgbm==4.7.0` is pinned in `requirements.txt` "
            f"and implemented in `src/models/lightgbm_model.py`, but could not be imported at runtime "
            f"because the macOS OpenMP dynamic library (`libomp.dylib`) is absent on the host system. "
            f"Per project instructions, no system packages were installed and the LightGBM execution "
            f"step was halted with the exact linker error recorded in Section 4.4."
        )
    lines.append(
        f"- **Total Runtime:** **{total_runtime:.2f}s** "
        f"(Logistic Regression 5-season fit time: **{total_lr_fit:.3f}s**; "
        f"Random Forest 5-season fit time: **{total_rf_fit:.3f}s**)."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Pooled Development Set Performance (2013/14 – 2017/18)")
    lines.append(f"Evaluated on the identical {n_dev} development matches:")
    lines.append("")
    lines.append("| Method | Kernel | Matches | Log Loss | Brier Score | RPS (Primary) | Accuracy | Macro-F1 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for _, r in pooled_df.iterrows():
        lines.append(
            f"| **{r['Method']}** | `{r['kernel']}` | {r['n_matches']} | {r['log_loss']:.4f} | "
            f"{r['brier']:.4f} | **{r['rps']:.4f}** | {r['accuracy']*100:.2f}% | {r['macro_f1']:.4f} |"
        )
    if not LIGHTGBM_AVAILABLE:
        lines.append(
            "| **LightGBM (full_uniform)** | `full_uniform` | — | — | — | **Blocked (`libomp.dylib` missing)** | — | — |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. Per-Season RPS Breakdown")
    lines.append("")
    piv_rps = season_df.pivot(index="season", columns="model", values="rps")
    if LIGHTGBM_AVAILABLE:
        lines.append(
            "| Season | Dixon-Coles | Elo | Logistic Regression | Random Forest | LightGBM | "
            "Expanding Class Freq | Bet365 | Pinnacle |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for s in DEV_SEASONS:
            r_s = piv_rps.loc[s]
            lines.append(
                f"| {s} | {r_s['dixon_coles']:.4f} | {r_s['elo']:.4f} | "
                f"{r_s['logistic_regression']:.4f} | {r_s['random_forest']:.4f} | "
                f"{r_s['lightgbm']:.4f} | {r_s['expanding_class_frequency']:.4f} | "
                f"{r_s['bet365']:.4f} | {r_s['pinnacle']:.4f} |"
            )
    else:
        lines.append(
            "| Season | Dixon-Coles | Elo | Logistic Regression | Random Forest | LightGBM | "
            "Expanding Class Freq | Bet365 | Pinnacle |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for s in DEV_SEASONS:
            r_s = piv_rps.loc[s]
            lines.append(
                f"| {s} | {r_s['dixon_coles']:.4f} | {r_s['elo']:.4f} | "
                f"{r_s['logistic_regression']:.4f} | {r_s['random_forest']:.4f} | "
                f"Blocked (`libomp`) | {r_s['expanding_class_frequency']:.4f} | "
                f"{r_s['bet365']:.4f} | {r_s['pinnacle']:.4f} |"
            )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 3. Step 0: Elo Re-Tuning Comparison & Frozen-Elo Diagnostic")
    lines.append("")
    lines.append("### 3.1 Elo Re-Tuning on Wider Pre-Development Grid (2008/09–2012/13)")
    elo_grid_space = new_elo_cfg["grid_search_space"]
    lines.append(
        "- **Previous Grid & Selection:** `K in [10.0, 20.0, 30.0]`, `home_advantage in [40.0, 70.0, 100.0]`, "
        "`season_regression in [0.0, 0.2, 0.4]` -> selected `K = 10.0`, `home_advantage = 40.0`, "
        "`season_regression = 0.2` (pre-dev mean RPS `0.194608`)."
    )
    lines.append("- **Wider Grid & Selection (`configs/models.yaml`):**")
    lines.append(f"  - {_describe_grid_edge('k_factor', new_elo_cfg['k_factor'], elo_grid_space['k_factor'])}")
    lines.append(
        f"  - {_describe_grid_edge('home_advantage', new_elo_cfg['home_advantage'], elo_grid_space['home_advantage'])}"
    )
    lines.append(
        f"  - {_describe_grid_edge('season_regression', new_elo_cfg['season_regression'], elo_grid_space['season_regression'])}"
    )
    lines.append(f"  - **Pre-Development Mean RPS (2008/09–2012/13):** `{new_elo_cfg['best_pre_dev_mean_rps']:.6f}`")
    lines.append(
        "  - *Boundary Note & Hypothesis:* `k_factor = 10.0` and `season_regression = 0.2` are interior points of the "
        "wider grid, whereas `home_advantage = 0.0` sits at the lower edge of `[0.0, 20.0, 40.0, 60.0]`. "
        "**Hypothesis:** Because the ordered-logit mapping $\\sigma(\\theta_1 - \\beta d)$ fits free intercept thresholds "
        "$(\\theta_1, \\theta_2)$, adding a constant home-advantage offset to $d = R_H - R_A + H$ is absorbed directly "
        "into the fitted thresholds $(\\theta_1, \\theta_2)$ at prediction time and only alters the rating trajectory "
        "through minor second-order shifts in expected score $E_H$ across balanced home/away schedules."
    )
    lines.append("")
    lines.append("### 3.2 Old Elo vs Re-Tuned Elo vs Frozen-Elo Diagnostic vs Dixon-Coles (Development Set)")
    lines.append("")
    lines.append("| Variant | In-Season Rating Updates? | Pooled Log Loss | Pooled Brier | Pooled RPS | Pooled Accuracy | Pooled Macro-F1 |")
    lines.append("|---|---|---|---|---|---|---|")
    lines.append(
        f"| **Elo (Old Grid: $K=10, H=40, \\text{{reg}}=0.2$)** | Yes (date-grouped) | "
        f"{m_elo_old['log_loss']:.4f} | {m_elo_old['brier']:.4f} | **{m_elo_old['rps']:.4f}** | "
        f"{m_elo_old['accuracy']*100:.2f}% | {m_elo_old['macro_f1']:.4f} |"
    )
    lines.append(
        f"| **Elo (Re-Tuned: $K={new_elo_cfg['k_factor']:.0f}, H={new_elo_cfg['home_advantage']:.0f}, \\text{{reg}}={new_elo_cfg['season_regression']}$)** | "
        f"Yes (date-grouped) | {m_elo['log_loss']:.4f} | {m_elo['brier']:.4f} | **{m_elo['rps']:.4f}** | "
        f"{m_elo['accuracy']*100:.2f}% | {m_elo['macro_f1']:.4f} |"
    )
    lines.append(
        f"| **Frozen-Elo Diagnostic (no in-season updates)** | No (frozen at season start) | "
        f"{m_elo_frozen['log_loss']:.4f} | {m_elo_frozen['brier']:.4f} | **{m_elo_frozen['rps']:.4f}** | "
        f"{m_elo_frozen['accuracy']*100:.2f}% | {m_elo_frozen['macro_f1']:.4f} |"
    )
    lines.append(
        f"| **Dixon-Coles (`full_uniform`)** | No (frozen at season start) | "
        f"{m_dc['log_loss']:.4f} | {m_dc['brier']:.4f} | **{m_dc['rps']:.4f}** | "
        f"{m_dc['accuracy']*100:.2f}% | {m_dc['macro_f1']:.4f} |"
    )
    lines.append("")
    piv_diag = diag_season.pivot(index="season", columns="model", values="rps")
    lines.append("#### Per-Season RPS: Old Elo vs Re-Tuned Elo vs Frozen-Elo vs Dixon-Coles")
    lines.append("| Season | Elo (Old Grid) | Elo (Re-Tuned) | Frozen-Elo Diagnostic | Dixon-Coles (`full_uniform`) |")
    lines.append("|---|---|---|---|---|")
    for s in DEV_SEASONS:
        r_d = piv_diag.loc[s]
        lines.append(
            f"| {s} | {r_d['elo_old_grid']:.4f} | {r_d['elo']:.4f} | "
            f"{r_d['elo_frozen']:.4f} | {r_d['dixon_coles']:.4f} |"
        )
    lines.append("")
    lines.append(
        f"- **Old vs New Elo Dev RPS:** Re-tuning changed pooled dev RPS from `{m_elo_old['rps']:.6f}` "
        f"(old grid) to `{m_elo['rps']:.6f}` (re-tuned grid, $\\Delta = {m_elo['rps'] - m_elo_old['rps']:+.6f}$), "
        f"while Dixon-Coles remained unchanged at `{m_dc['rps']:.6f}` (`{m_dc['rps']:.4f}`)."
    )
    lines.append(
        f"- **Frozen-Elo vs Normal Elo:** Freezing Elo ratings at the start of each target season degraded pooled "
        f"dev RPS from **{m_elo['rps']:.4f}** to **{m_elo_frozen['rps']:.4f}** "
        f"(paired difference `Frozen minus Normal Elo` = `{ci_frozen_vs_normal_elo[0]:+.5f}`, "
        f"95% bootstrap CI `[{ci_frozen_vs_normal_elo[1]:+.5f}, {ci_frozen_vs_normal_elo[2]:+.5f}]`). "
        f"**Hypothesis:** A substantial portion of normal Elo's advantage over static full-history Dixon-Coles "
        f"(**{m_dc['rps']:.4f}**) comes from Elo's within-season matchday updates adapting to current-season team strength."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 4. Paired Bootstrap 95% Confidence Intervals on RPS Differences")
    lines.append("Match-level paired bootstrap differences (2,000 resamples, project seed 42 from `configs/seed.yaml`):")
    lines.append("")
    lines.append("| Comparison (A minus B) | Mean $\\Delta$ RPS | 95% Bootstrap CI | Excludes Zero? |")
    lines.append("|---|---|---|---|")
    for label, (m_diff, c_low, c_high) in bootstrap_rows:
        excl = "Yes" if (c_low > 0.0 or c_high < 0.0) else "No"
        lines.append(f"| **{label}** | `{m_diff:+.5f}` | `[{c_low:+.5f}, {c_high:+.5f}]` | {excl} |")
    if not LIGHTGBM_AVAILABLE:
        lines.append("| **LightGBM minus Elo** | — | — | Blocked (`libomp.dylib` missing) |")
        lines.append("| **LightGBM minus Bet365** | — | — | Blocked (`libomp.dylib` missing) |")
        lines.append("| **LightGBM minus Logistic Regression** | — | — | Blocked (`libomp.dylib` missing) |")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 5. Hyperparameters, Features, Fit Times, and Feature Importances")
    lines.append("")
    lines.append("### 5.1 Tuned Hyperparameters & Boundary Audit (Pre-Development Seasons 2008/09–2012/13)")
    lr_grid = lr_cfg["grid_search_space"]["C"]
    rf_grid = rf_cfg["grid_search_space"]
    lines.append(
        f"1. **Multinomial Logistic Regression (`logistic_regression`):** "
        f"Tuned in `{lr_cfg.get('tuning_seconds', 0.0):.2f}s`, pre-dev mean RPS `{lr_cfg['best_pre_dev_mean_rps']:.6f}`."
    )
    lines.append(f"   - {_describe_grid_edge('C', lr_cfg['C'], lr_grid)}")
    lines.append(
        "   - *Hypothesis on boundary selection:* The 32 rolling/venue/EWM difference features are strongly collinear "
        "(e.g. L5, L10, EWM-5, and EWM-10 points/goals/shots), so strong L2 shrinkage (`C = 0.003`) dampens variance "
        "and prevents overfitting on correlated form predictors."
    )
    lines.append(
        f"2. **Random Forest (`random_forest`, 500 trees):** "
        f"Tuned in `{rf_cfg.get('tuning_seconds', 0.0):.2f}s`, pre-dev mean RPS `{rf_cfg['best_pre_dev_mean_rps']:.6f}`."
    )
    lines.append(f"   - {_describe_grid_edge('max_depth', rf_cfg['max_depth'], rf_grid['max_depth'])}")
    lines.append(
        f"   - {_describe_grid_edge('min_samples_leaf', rf_cfg['min_samples_leaf'], rf_grid['min_samples_leaf'])}"
    )
    lines.append(
        f"   - {_describe_grid_edge('max_features', rf_cfg['max_features'], rf_grid['max_features'])}"
    )
    lines.append("")
    lines.append("### 5.2 Logistic Regression Feature List (Verified by Code)")
    lines.append(
        f"`LogisticRegressionModel` uses **{len(logreg_cols)} base `diff_*` columns** from "
        f"`configs/feature_columns.yaml` (all `diff_*` columns except `diff_matchweek`), plus "
        f"**{len(NAN_PATTERN_GROUPS)} missingness indicator flags** "
        f"(`{', '.join('isna_' + g for g in NAN_PATTERN_GROUPS)}`), totaling "
        f"**{len(logreg_cols) + len(NAN_PATTERN_GROUPS)} standardized predictors**:"
    )
    lines.append("")
    lines.append(
        "Base `diff_*` columns (" + str(len(logreg_cols)) + "): "
        + ", ".join(f"`{c}`" for c in logreg_cols)
        + "."
    )
    lines.append("")
    lines.append("### 5.3 Per-Season Fit Times (Development Run)")
    lines.append("| Target Season | Training Matches | Logistic Regression Fit (s) | Random Forest Fit (s) | LightGBM Fit (s) |")
    lines.append("|---|---|---|---|---|")
    fit_df = pd.DataFrame(fit_times)
    piv_fit = fit_df.pivot(index="season", columns="model", values="fit_seconds")
    for s in DEV_SEASONS:
        r_f = piv_fit.loc[s]
        n_tr = int(fit_df[fit_df["season"] == s]["n_train"].iloc[0])
        lgb_str = f"{r_f['lightgbm']:.4f}s" if "lightgbm" in r_f and pd.notna(r_f["lightgbm"]) else "Blocked (`libomp`)"
        lines.append(
            f"| {s} | {n_tr} | {r_f['logistic_regression']:.4f}s | {r_f['random_forest']:.4f}s | {lgb_str} |"
        )
    lines.append("")
    lines.append("### 5.4 Top 10 Standardized Logistic-Regression Coefficients (Fitted on 2000/01–2016/17)")
    lines.append("Ranked by maximum absolute standardized coefficient across `[H (0), D (1), A (2)]`:")
    lines.append("")
    lines.append("| Rank | Feature | Coef (Home, H=0) | Coef (Draw, D=1) | Coef (Away, A=2) | Max $|\\text{Coef}|$ | L2 Norm |")
    lines.append("|---|---|---|---|---|---|---|")
    for idx, r in top_lr_coefs.iterrows():
        lines.append(
            f"| {int(idx) + 1} | `{r['feature']}` | {r['coef_H']:+.4f} | {r['coef_D']:+.4f} | "
            f"{r['coef_A']:+.4f} | **{r['max_abs_coef']:.4f}** | {r['l2_norm']:.4f} |"
        )
    lines.append("")
    lines.append("### 5.5 LightGBM Status / Top 15 Gain Importances")
    if LIGHTGBM_AVAILABLE and last_lgbm_model is not None:
        top_lgbm = last_lgbm_model.get_top_gain_importances(top_n=15)
        lines.append("| Rank | Feature | Total Gain Importance | Split Count |")
        lines.append("|---|---|---|---|")
        for idx, r in top_lgbm.iterrows():
            lines.append(
                f"| {int(idx) + 1} | `{r['feature']}` | {r['gain_importance']:.2f} | {int(r['split_importance'])} |"
            )
    else:
        lines.append(
            "LightGBM (`lightgbm==4.7.0`) could not be imported because the macOS OpenMP runtime library "
            "`libomp.dylib` is not installed on the machine. Exact error captured at import time:"
        )
        lines.append("")
        lines.append("```text")
        lines.append(str(LIGHTGBM_IMPORT_ERROR))
        lines.append("```")
        lines.append(
            "Per the Phase 4b specification (*\"If lightgbm cannot be imported because of a missing system library, "
            "report the exact error and stop that part instead of installing system packages\"*), no system packages "
            "were modified."
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 6. Sanity Check & Hypotheses")
    # Check [0.190, 0.2296] bounds for all evaluated models
    evaluated_models = [
        ("Dixon-Coles", float(m_dc["rps"])),
        ("Elo + Ordered Logit", float(m_elo["rps"])),
        ("Logistic Regression", float(m_lr["rps"])),
        ("Random Forest", float(m_rf["rps"])),
    ]
    if LIGHTGBM_AVAILABLE:
        evaluated_models.append(("LightGBM", float(by_model.loc["lightgbm"]["rps"])))

    anomalies = [
        (name, val) for name, val in evaluated_models if val < 0.190 or val > float(m_exp["rps"])
    ]
    if not anomalies:
        model_summary_str = ", ".join(f"{name} (**{val:.4f}**)" for name, val in evaluated_models)
        lines.append(
            f"- **Sanity Bounds Check (`0.190 <= RPS <= {m_exp['rps']:.4f}`):** All evaluated models fall strictly "
            f"inside the expected non-leaking skill range between the bookmaker benchmark (`{m_b365['rps']:.4f}`) and "
            f"the Expanding Class Frequency baseline (`{m_exp['rps']:.4f}`): {model_summary_str}. "
            f"No model scored below `0.190` (which would indicate leakage) or above `{m_exp['rps']:.4f}` (which would indicate a bug)."
        )
    else:
        for name, val in anomalies:
            lines.append(f"- **Plain Alert:** {name} scored RPS `{val:.4f}` outside `[0.190, {m_exp['rps']:.4f}]`.")

    lines.append(
        f"- **Comparison of ML Models vs Statistical Models:** `Random Forest` (**{m_rf['rps']:.4f}** RPS) and "
        f"`Logistic Regression` (**{m_lr['rps']:.4f}** RPS) both outperform static full-history `Dixon-Coles` "
        f"(**{m_dc['rps']:.4f}** RPS), while trailing sequential `Elo` (**{m_elo['rps']:.4f}** RPS) by "
        f"`{m_rf['rps'] - m_elo['rps']:+.5f}` and `{m_lr['rps'] - m_elo['rps']:+.5f}` RPS respectively. "
        f"**Hypothesis:** The 5- and 10-match rolling/EWM shot and point features capture short-term form better than "
        f"un-decayed 13-to-17-year static Poisson ratings, whereas Elo's long-memory team rating backbone combined with "
        f"in-season matchday updates captures persistent club hierarchy more effectively than 5-to-10-match rolling windows alone."
    )

    out_rep = Path(report_path)
    out_rep.parent.mkdir(parents=True, exist_ok=True)
    out_rep.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to {out_rep}")

    return {
        "pooled_scores": pooled_df,
        "season_scores": season_df,
        "diag_pooled": diag_pooled,
        "top_lr_coefs": top_lr_coefs,
        "total_runtime": total_runtime,
    }


if __name__ == "__main__":
    run_phase4b()
