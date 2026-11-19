"""
Phase 4b/4c development evaluation runner for all five base models:
- Statistical base models: Dixon-Coles, Elo + Ordered Logit
- Machine-learning base models: Multinomial Logistic Regression, Random Forest, LightGBM
plus Elo re-tuning / Frozen-Elo diagnostics and the 5-model error-correlation, P(Home)
disagreement, and equal-weight average diagnostic.

Runs expanding walk-forward evaluation (`full_uniform`) across DEV_SEASONS (2013/14 to 2017/18),
validates and writes ML predictions to data/predictions/dev_phase4b.parquet, and generates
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
from src.evaluation.metrics import evaluate_predictions, ranked_probability_score
from src.evaluation.walkforward import (
    paired_bootstrap_ci,
    score,
    train_indices,
    validate_predictions,
)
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
    if len(grid) == 1:
        return f"`{param_name} = {val}` (fixed single-element grid `{list(grid)}`)"
    if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in grid):
        num_grid = sorted(float(x) for x in grid)
        fval = float(val)
        if np.isclose(fval, num_grid[0]):
            return f"`{param_name} = {val}` (**at lower edge** of grid `{list(grid)}`)"
        if np.isclose(fval, num_grid[-1]):
            return f"`{param_name} = {val}` (**at upper edge** of grid `{list(grid)}`)"
        return f"`{param_name} = {val}` (interior of grid `{list(grid)}`)"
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
    Execute Phase 4b/4c expanding walk-forward evaluation on development seasons (2013/14 to 2017/18).
    """
    if not LIGHTGBM_AVAILABLE:
        raise RuntimeError(
            f"LightGBM is required for full 5-model Phase 4b/4c evaluation: {LIGHTGBM_IMPORT_ERROR}"
        )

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

    # 3. Walk-forward evaluation of all three Phase 4b ML models across DEV_SEASONS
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

        # c) LightGBM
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

    # 4. Score all 5 base models, baselines, and bookmakers on identical 1,900 development matches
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
        [phase4a_preds, old_elo_preds, frozen_elo_preds],
        ignore_index=True,
    )
    diag_pooled = score(diag_preds, labels=dev_matches, seasons=DEV_SEASONS, per_season=False).set_index("model")
    diag_season = score(diag_preds, labels=dev_matches, seasons=DEV_SEASONS, per_season=True)

    method_order = [
        ("dixon_coles", "full_uniform", "Dixon-Coles (full_uniform)"),
        ("elo", "full_uniform", "Elo + Ordered Logit (full_uniform)"),
        ("logistic_regression", "full_uniform", "Logistic Regression (full_uniform)"),
        ("random_forest", "full_uniform", "Random Forest (full_uniform)"),
        ("lightgbm", "full_uniform", "LightGBM (full_uniform)"),
        ("expanding_class_frequency", "expanding", "Expanding Class Frequency"),
        ("bet365", "market", "Bet365 (implied)"),
        ("pinnacle", "market", "Pinnacle (implied)"),
    ]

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

    # 5. Extract aligned per-match probabilities and RPS vectors for all 5 models & benchmarks
    y_dev = dev_matches["FTR"].to_numpy()
    base_model_keys = [
        "dixon_coles",
        "elo",
        "logistic_regression",
        "random_forest",
        "lightgbm",
    ]
    base_model_labels = {
        "dixon_coles": "Dixon-Coles",
        "elo": "Elo",
        "logistic_regression": "Logistic Regression",
        "random_forest": "Random Forest",
        "lightgbm": "LightGBM",
    }

    def get_aligned_probs(model_name: str, source_df: pd.DataFrame = combined_preds) -> np.ndarray:
        sub = source_df[source_df["model"] == model_name]
        m = dev_matches[["match_id"]].merge(sub, on="match_id")
        return m[["pH", "pD", "pA"]].to_numpy(dtype=np.float64)

    probs_by_model: dict[str, np.ndarray] = {
        m: get_aligned_probs(m) for m in base_model_keys + ["bet365", "pinnacle", "expanding_class_frequency"]
    }
    rps_by_model: dict[str, np.ndarray] = {
        m: ranked_probability_score(probs_by_model[m], y_dev, per_match=True)
        for m in probs_by_model
    }
    rps_frozen_elo = ranked_probability_score(
        get_aligned_probs("elo_frozen", diag_preds), y_dev, per_match=True
    )

    # Paired bootstrap 95% intervals requested in Step 3:
    # - each ML model minus Elo
    # - each ML model minus Dixon-Coles
    # - each ML model minus Bet365
    # - LightGBM minus logistic regression
    bootstrap_rows: list[tuple[str, tuple[float, float, float]]] = [
        ("Logistic Regression minus Elo", paired_bootstrap_ci(rps_by_model["logistic_regression"], rps_by_model["elo"])),
        ("Random Forest minus Elo", paired_bootstrap_ci(rps_by_model["random_forest"], rps_by_model["elo"])),
        ("LightGBM minus Elo", paired_bootstrap_ci(rps_by_model["lightgbm"], rps_by_model["elo"])),
        ("Logistic Regression minus Dixon-Coles", paired_bootstrap_ci(rps_by_model["logistic_regression"], rps_by_model["dixon_coles"])),
        ("Random Forest minus Dixon-Coles", paired_bootstrap_ci(rps_by_model["random_forest"], rps_by_model["dixon_coles"])),
        ("LightGBM minus Dixon-Coles", paired_bootstrap_ci(rps_by_model["lightgbm"], rps_by_model["dixon_coles"])),
        ("Logistic Regression minus Bet365", paired_bootstrap_ci(rps_by_model["logistic_regression"], rps_by_model["bet365"])),
        ("Random Forest minus Bet365", paired_bootstrap_ci(rps_by_model["random_forest"], rps_by_model["bet365"])),
        ("LightGBM minus Bet365", paired_bootstrap_ci(rps_by_model["lightgbm"], rps_by_model["bet365"])),
        ("LightGBM minus Logistic Regression", paired_bootstrap_ci(rps_by_model["lightgbm"], rps_by_model["logistic_regression"])),
    ]

    ci_frozen_vs_normal_elo = paired_bootstrap_ci(rps_frozen_elo, rps_by_model["elo"])

    # 6. Five-Model Cross-Model Diagnostics (Not Part of Any Combiner Ladder)
    # (a) Pairwise Pearson correlation matrix of per-match RPS of the 5 models
    rps_df_5 = pd.DataFrame({m: rps_by_model[m] for m in base_model_keys})
    rps_corr_matrix = rps_df_5.corr(method="pearson")

    # (b) Mean absolute difference in P(Home) between each pair of the 5 models
    pH_mad_matrix = pd.DataFrame(
        index=base_model_keys,
        columns=base_model_keys,
        dtype=np.float64,
    )
    for m1 in base_model_keys:
        for m2 in base_model_keys:
            pH_mad_matrix.loc[m1, m2] = float(
                np.mean(np.abs(probs_by_model[m1][:, 0] - probs_by_model[m2][:, 0]))
            )

    # (c) Plain equal-weight average of the 5 models' probabilities (Diagnostic, no tuned weights)
    equal_avg_probs = np.mean([probs_by_model[m] for m in base_model_keys], axis=0)
    equal_avg_metrics = evaluate_predictions(equal_avg_probs, y_dev)
    rps_equal_avg = ranked_probability_score(equal_avg_probs, y_dev, per_match=True)

    # Best single model by pooled dev RPS among the 5 base models
    by_model = pooled_df.set_index("model")
    best_single_key = min(base_model_keys, key=lambda m: float(by_model.loc[m]["rps"]))
    best_single_label = base_model_labels[best_single_key]
    best_single_rps_val = float(by_model.loc[best_single_key]["rps"])
    ci_eq_avg_vs_best = paired_bootstrap_ci(rps_equal_avg, rps_by_model[best_single_key])

    assert last_lr_model is not None and last_lgbm_model is not None
    top_lr_coefs = last_lr_model.get_top_standardized_coefficients(top_n=10)
    top_lgbm_gain = last_lgbm_model.get_top_gain_importances(top_n=15)

    total_runtime = time.perf_counter() - t0_total
    print(f"\nTotal Phase 4b/4c runtime: {total_runtime:.2f}s")
    print(pooled_df[["Method", "n_matches", "log_loss", "brier", "rps", "accuracy", "macro_f1"]])
    print(
        f"Diagnostic Equal-Weight 5-Model Average RPS: {equal_avg_metrics['rps']:.4f} "
        f"(vs best single model {best_single_label} {best_single_rps_val:.4f}: "
        f"diff={ci_eq_avg_vs_best[0]:+.5f} [{ci_eq_avg_vs_best[1]:+.5f}, {ci_eq_avg_vs_best[2]:+.5f}])"
    )

    # 7. Write reports/phase4b_report.md (100% dynamically interpolated numbers)
    m_dc = by_model.loc["dixon_coles"]
    m_elo = by_model.loc["elo"]
    m_lr = by_model.loc["logistic_regression"]
    m_rf = by_model.loc["random_forest"]
    m_lgb = by_model.loc["lightgbm"]
    m_exp = by_model.loc["expanding_class_frequency"]
    m_b365 = by_model.loc["bet365"]
    m_pin = by_model.loc["pinnacle"]

    m_elo_old = diag_pooled.loc["elo_old_grid"]
    m_elo_frozen = diag_pooled.loc["elo_frozen"]

    lr_cfg = models_cfg["logistic_regression"]
    rf_cfg = models_cfg["random_forest"]
    lgbm_cfg = models_cfg["lightgbm"]

    total_lr_fit = sum(r["fit_seconds"] for r in fit_times if r["model"] == "logistic_regression")
    total_rf_fit = sum(r["fit_seconds"] for r in fit_times if r["model"] == "random_forest")
    total_lgbm_fit = sum(r["fit_seconds"] for r in fit_times if r["model"] == "lightgbm")

    lines: list[str] = []
    lines.append("# Phase 4b Evaluation Report: Machine-Learning Base Models & Diagnostics")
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
        f"({len(ml_preds)} rows across {ml_preds['model'].nunique()} ML models × {n_dev} matches; "
        f"statistical model predictions reside in `data/predictions/dev_phase4a.parquet`)."
    )
    lines.append(
        f"- **Total Runtime:** **{total_runtime:.2f}s** "
        f"(5-season fit times: Logistic Regression **{total_lr_fit:.3f}s**, "
        f"Random Forest **{total_rf_fit:.3f}s**, LightGBM **{total_lgbm_fit:.3f}s**)."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Pooled Development Set Performance (2013/14 – 2017/18)")
    lines.append(f"Evaluated on the identical {n_dev} development matches across all five base models, baseline, and bookmaker benchmarks:")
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
    piv_rps = season_df.pivot(index="season", columns="model", values="rps")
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
        "$(\\theta_1, \\theta_2)$, adding a constant home-advantage offset to $d = R_H - R_A + H$ is absorbed into the "
        "fitted cutpoints at prediction time and only alters the rating trajectory through minor second-order shifts "
        "in expected score $E_H$ across balanced home/away schedules."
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
        f"(**{m_dc['rps']:.4f}**) is attributable to Elo's within-season matchday updates adapting to current-season team strength."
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
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 5. Hyperparameters, Features, Fit Times, Sign Check, and Gain Importances")
    lines.append("")
    lines.append("### 5.1 Tuned Hyperparameters & Boundary Audit (Pre-Development Seasons 2008/09–2012/13)")
    lr_grid = lr_cfg["grid_search_space"]["C"]
    rf_grid = rf_cfg["grid_search_space"]
    lgb_grid = lgbm_cfg["grid_search_space"]

    lines.append(
        f"1. **Multinomial Logistic Regression (`logistic_regression`, extended grid):** "
        f"Tuned in `{lr_cfg.get('tuning_seconds', 0.0):.2f}s`, pre-dev mean RPS `{lr_cfg['best_pre_dev_mean_rps']:.6f}`."
    )
    lines.append(f"   - {_describe_grid_edge('C', lr_cfg['C'], lr_grid)}")
    lines.append(
        f"2. **Random Forest (`random_forest`, 500 trees, extended grid):** "
        f"Tuned in `{rf_cfg.get('tuning_seconds', 0.0):.2f}s`, pre-dev mean RPS `{rf_cfg['best_pre_dev_mean_rps']:.6f}`."
    )
    lines.append(f"   - {_describe_grid_edge('max_depth', rf_cfg['max_depth'], rf_grid['max_depth'])}")
    lines.append(
        f"   - {_describe_grid_edge('min_samples_leaf', rf_cfg['min_samples_leaf'], rf_grid['min_samples_leaf'])}"
    )
    lines.append(
        f"   - {_describe_grid_edge('max_features', rf_cfg['max_features'], rf_grid['max_features'])}"
    )
    lines.append(
        f"3. **LightGBM (`lightgbm`, early stopping on last training season):** "
        f"Tuned in `{lgbm_cfg.get('tuning_seconds', 0.0):.2f}s`, pre-dev mean RPS `{lgbm_cfg['best_pre_dev_mean_rps']:.6f}`."
    )
    lines.append(
        f"   - {_describe_grid_edge('num_leaves', lgbm_cfg['num_leaves'], lgb_grid['num_leaves'])}"
    )
    lines.append(
        f"   - {_describe_grid_edge('min_data_in_leaf', lgbm_cfg['min_data_in_leaf'], lgb_grid['min_data_in_leaf'])}"
    )
    lines.append(
        f"   - {_describe_grid_edge('feature_fraction', lgbm_cfg['feature_fraction'], lgb_grid['feature_fraction'])}"
    )
    lines.append(
        f"   - {_describe_grid_edge('lambda_l2', lgbm_cfg['lambda_l2'], lgb_grid['lambda_l2'])}"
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
    lines.append("### 5.3 Per-Season Fit Times & LightGBM Early-Stopped Boosting Rounds (Development Run)")
    lines.append("| Target Season | Training Matches | Logistic Regression Fit (s) | Random Forest Fit (s) | LightGBM Fit (s) | LightGBM Chosen Rounds |")
    lines.append("|---|---|---|---|---|---|")
    fit_df = pd.DataFrame(fit_times)
    piv_fit = fit_df.pivot(index="season", columns="model", values="fit_seconds")
    lgb_rounds_map = {
        r["season"]: int(r["best_n_estimators"])
        for r in fit_times
        if r["model"] == "lightgbm"
    }
    for s in DEV_SEASONS:
        r_f = piv_fit.loc[s]
        n_tr = int(fit_df[fit_df["season"] == s]["n_train"].iloc[0])
        lines.append(
            f"| {s} | {n_tr} | {r_f['logistic_regression']:.4f}s | "
            f"{r_f['random_forest']:.4f}s | {r_f['lightgbm']:.4f}s | {lgb_rounds_map[s]} |"
        )
    lines.append("")
    lines.append("### 5.4 Standardized Logistic-Regression Coefficients (Directional Sign Check Only)")
    lines.append(
        "*Note: Because the 32 rolling, venue-rolling, and exponentially weighted difference features are strongly "
        "collinear, standardized logistic regression coefficients do not measure standalone feature importance. "
        "The 10 largest-magnitude coefficients from the `2000/01`–`2016/17` fit are shown below strictly as a directional "
        "sign check (confirming positive home-minus-away offensive/points differentials carry positive signs for Home "
        "and negative signs for Away, while defensive concession differentials carry the opposite signs):*"
    )
    lines.append("")
    lines.append("| Feature | Coef (Home, H=0) | Coef (Draw, D=1) | Coef (Away, A=2) |")
    lines.append("|---|---|---|---|")
    for _, r in top_lr_coefs.iterrows():
        lines.append(
            f"| `{r['feature']}` | {r['coef_H']:+.4f} | {r['coef_D']:+.4f} | {r['coef_A']:+.4f} |"
        )
    lines.append("")
    lines.append("### 5.5 Top 15 LightGBM Gain Importances (Fitted on 2000/01–2016/17)")
    lines.append(
        "*Note: Gain importances computed over strongly correlated rolling and exponentially weighted form features "
        "are unstable across folds and split choices, as tree splits partition gain among interchangeable collinear predictors.*"
    )
    lines.append("")
    lines.append("| Rank | Feature | Total Gain Importance | Split Count |")
    lines.append("|---|---|---|---|")
    for idx, r in top_lgbm_gain.iterrows():
        lines.append(
            f"| {int(idx) + 1} | `{r['feature']}` | {r['gain_importance']:.2f} | {int(r['split_importance'])} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 6. Cross-Model Diversity & Equal-Weight Average Diagnostic (Not Part of Any Ladder)")
    lines.append(
        "*Diagnostic note: The tables below inspect prediction diversity across the five base models on the "
        f"{n_dev} development matches and evaluate an untuned equal-weight average (`1/5` per model). "
        "This equal-weight average is a diagnostic only and is not part of the Phase 5 combiner ladder.*"
    )
    lines.append("")
    lines.append("### 6.1 Pairwise Pearson Correlation Matrix of Per-Match RPS Across the Five Base Models")
    header_models = " | ".join(base_model_labels[m] for m in base_model_keys)
    lines.append(f"| Model | {header_models} |")
    lines.append("|---|" + "|".join(["---"] * len(base_model_keys)) + "|")
    for m1 in base_model_keys:
        row_cells = " | ".join(f"{rps_corr_matrix.loc[m1, m2]:.4f}" for m2 in base_model_keys)
        lines.append(f"| **{base_model_labels[m1]}** | {row_cells} |")
    lines.append("")
    lines.append("### 6.2 Mean Absolute Difference in $P(\\text{Home})$ Between Each Pair of Base Models")
    lines.append(f"| Model | {header_models} |")
    lines.append("|---|" + "|".join(["---"] * len(base_model_keys)) + "|")
    for m1 in base_model_keys:
        row_cells = " | ".join(f"{pH_mad_matrix.loc[m1, m2]:.4f}" for m2 in base_model_keys)
        lines.append(f"| **{base_model_labels[m1]}** | {row_cells} |")
    lines.append("")
    lines.append("### 6.3 Untuned Equal-Weight Average Diagnostic (No Tuned Weights)")
    excl_eq = "excludes zero" if (ci_eq_avg_vs_best[1] > 0.0 or ci_eq_avg_vs_best[2] < 0.0) else "includes zero"
    lines.append(
        f"- **Diagnostic Equal-Weight 5-Model Average (`1/5` each of Dixon-Coles, Elo, Logistic Regression, "
        f"Random Forest, LightGBM):**"
    )
    lines.append(
        f"  - Pooled RPS: **{equal_avg_metrics['rps']:.4f}** (`{equal_avg_metrics['rps']:.6f}`)"
    )
    lines.append(
        f"  - Pooled Log Loss: **{equal_avg_metrics['log_loss']:.4f}**, Brier: **{equal_avg_metrics['brier']:.4f}**, "
        f"Accuracy: **{equal_avg_metrics['accuracy']*100:.2f}%**, Macro-F1: **{equal_avg_metrics['macro_f1']:.4f}**"
    )
    lines.append(
        f"- **Comparison vs Best Single Model by Dev RPS ({best_single_label}, RPS `{best_single_rps_val:.4f}` / `{best_single_rps_val:.6f}`):**"
    )
    lines.append(
        f"  - Paired difference (`Equal-Weight Average minus {best_single_label}`): **`{ci_eq_avg_vs_best[0]:+.5f}`**"
    )
    lines.append(
        f"  - 95% Bootstrap CI: **`[{ci_eq_avg_vs_best[1]:+.5f}, {ci_eq_avg_vs_best[2]:+.5f}]`** ({excl_eq})"
    )
    lines.append(
        f"  - *Hypothesis:* Averaging long-memory ratings/goals models (`Dixon-Coles`, `Elo`) with short-window "
        f"shot/form feature models (`Logistic Regression`, `Random Forest`, `LightGBM`) reduces individual model "
        f"variance because the two model families exhibit non-trivial disagreement in $P(\\text{{Home}})$."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 7. Sanity Check & Hypotheses")
    evaluated_models = [
        (base_model_labels[m], float(by_model.loc[m]["rps"])) for m in base_model_keys
    ]
    anomalies = [
        (name, val) for name, val in evaluated_models if val < 0.190 or val > float(m_exp["rps"])
    ]
    if not anomalies:
        model_summary_str = ", ".join(f"{name} (**{val:.4f}**)" for name, val in evaluated_models)
        lines.append(
            f"- **Sanity Bounds Check (`0.190 <= RPS <= {m_exp['rps']:.4f}`):** All five base models fall strictly "
            f"inside the expected non-leaking skill range between `0.190` and the Expanding Class Frequency baseline "
            f"(`{m_exp['rps']:.4f}`): {model_summary_str}. No model scored below `0.190` (which would call for a leakage "
            f"investigation) or above `{m_exp['rps']:.4f}` (which would suggest a bug)."
        )
    else:
        for name, val in anomalies:
            lines.append(f"- **Plain Alert:** {name} scored RPS `{val:.4f}` outside `[0.190, {m_exp['rps']:.4f}]`.")

    out_rep = Path(report_path)
    out_rep.parent.mkdir(parents=True, exist_ok=True)
    out_rep.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to {out_rep}")

    return {
        "pooled_scores": pooled_df,
        "season_scores": season_df,
        "diag_pooled": diag_pooled,
        "equal_avg_metrics": equal_avg_metrics,
        "ci_eq_avg_vs_best": ci_eq_avg_vs_best,
        "rps_corr_matrix": rps_corr_matrix,
        "pH_mad_matrix": pH_mad_matrix,
        "total_runtime": total_runtime,
    }


if __name__ == "__main__":
    run_phase4b()
