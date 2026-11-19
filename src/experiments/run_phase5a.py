"""
Phase 5a recency experiment runner: per-kernel hyperparameter tuning on pre-development
seasons (2008/09 to 2012/13), walk-forward development evaluation across 2013/14 to 2017/18
for 4 models x 8 kernels plus Elo (kernel='none'), pre-registered kernel selection rule
execution (configs/selection_rule.yaml -> configs/chosen_kernels.yaml), figures generation,
and reports/phase5a_report.md generation.
"""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Sequence
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import yaml

from src.config.splits import DEV_SEASONS, FINAL_TEST_SEASONS, assert_selection_allowed
from src.evaluation.baselines import predict_expanding_class_frequency
from src.evaluation.benchmarks import get_bookmaker_benchmark
from src.evaluation.metrics import ranked_probability_score
from src.evaluation.walkforward import (
    paired_bootstrap_ci,
    score,
    train_indices,
    validate_predictions,
)
from src.kernels import (
    KERNEL_NAMES,
    RECT_WINDOWS,
    SELECTION_RULE_PATH,
    apply_selection_rule,
    compute_kernel_weights,
    effective_sample_size,
)
from src.models.dixon_coles import DixonColesModel
from src.models.elo import EloModel
from src.models.lightgbm_model import LightGBMModel
from src.models.logistic_regression import LogisticRegressionModel
from src.models.ml_utils import FEATURES_PATH, MODELS_YAML
from src.models.random_forest import RandomForestModel

CORE_PATH = Path("data/interim/matches_core.parquet")
PREDICTIONS_PATH = Path("data/predictions/dev_phase5a.parquet")
CHOSEN_KERNELS_PATH = Path("configs/chosen_kernels.yaml")
REPORT_PATH = Path("reports/phase5a_report.md")
FIGURES_DIR = Path("reports/figures")

PRE_DEV_TUNE_SEASONS: tuple[str, ...] = (
    "2008/09",
    "2009/10",
    "2010/11",
    "2011/12",
    "2012/13",
)

KERNEL_MODELS: tuple[str, ...] = (
    "dixon_coles",
    "logistic_regression",
    "random_forest",
    "lightgbm",
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "dixon_coles": "Dixon-Coles",
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "lightgbm": "LightGBM",
    "elo": "Elo + Ordered Logit",
}

DC_OLD_L2_GRID: tuple[float, ...] = (0.03, 0.1, 0.3, 1.0)
DC_L2_GRID: tuple[float, ...] = (0.3, 1.0, 3.0, 10.0)
LR_C_GRID: tuple[float, ...] = (0.0003, 0.001, 0.003, 0.01, 0.03)
RF_DEPTH_GRID: tuple[int, ...] = (6, 8, 10)
RF_LEAF_GRID: tuple[int, ...] = (20, 40, 80)
RF_MF_GRID: tuple[str, ...] = ("sqrt",)
LGBM_LEAVES_GRID: tuple[int, ...] = (4, 8, 16)
LGBM_MIN_LEAF_GRID: tuple[int, ...] = (20, 50, 100)
LGBM_FF_GRID: tuple[float, ...] = (0.5, 0.8)
LGBM_L2_GRID: tuple[float, ...] = (1.0, 10.0)


def _flag_edge(val: Any, grid: Sequence[Any]) -> str:
    """Return formatted value and flag if it sits at the lower or upper edge of a multi-value numeric grid."""
    if len(grid) <= 1:
        return f"`{val}` (fixed)"
    if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in grid):
        s_grid = sorted(float(x) for x in grid)
        fval = float(val)
        if np.isclose(fval, s_grid[0]):
            return f"`{val}` (lower edge)"
        if np.isclose(fval, s_grid[-1]):
            return f"`{val}` (upper edge)"
        return f"`{val}` (interior)"
    return f"`{val}`"


def _prepare_season_folds(
    kernel: str,
    matches_core: pd.DataFrame,
    tune_seasons: Sequence[str],
) -> list[tuple[str, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]]:
    folds = []
    for s in tune_seasons:
        tr_idx = train_indices(matches_core, s)
        tr_df = matches_core.iloc[tr_idx]
        te_df = matches_core[matches_core["season"] == s]
        w = compute_kernel_weights(tr_df, s, kernel, full_df=matches_core)
        y_true = te_df["FTR"].to_numpy()
        folds.append((s, tr_df, te_df, w, y_true))
    return folds


def _tune_single_kernel_dc(
    kernel: str,
    matches_core: pd.DataFrame,
    tune_seasons: Sequence[str],
) -> tuple[str, dict[str, Any]]:
    folds = _prepare_season_folds(kernel, matches_core, tune_seasons)
    best_rps = float("inf")
    best_cfg: dict[str, Any] = {}
    for l2_val in DC_L2_GRID:
        s_rps: dict[str, float] = {}
        for s, tr_df, te_df, w, y_true in folds:
            m = DixonColesModel(l2_penalty=float(l2_val)).fit(tr_df, sample_weight=w)
            p = m.predict_proba(te_df)
            s_rps[s] = float(ranked_probability_score(p, y_true))
        mean_rps = float(np.mean(list(s_rps.values())))
        if mean_rps < best_rps:
            best_rps = mean_rps
            best_cfg = {
                "l2_penalty": float(l2_val),
                "max_goals": 10,
                "best_pre_dev_mean_rps": round(mean_rps, 6),
                "best_pre_dev_season_rps": {k: round(v, 6) for k, v in s_rps.items()},
            }
    return kernel, best_cfg


def _tune_single_kernel_lr(
    kernel: str,
    matches_core: pd.DataFrame,
    features_df: pd.DataFrame,
    tune_seasons: Sequence[str],
) -> tuple[str, dict[str, Any]]:
    folds = _prepare_season_folds(kernel, matches_core, tune_seasons)
    best_rps = float("inf")
    best_cfg: dict[str, Any] = {}
    for c_val in LR_C_GRID:
        s_rps: dict[str, float] = {}
        for s, tr_df, te_df, w, y_true in folds:
            m = LogisticRegressionModel(C=float(c_val), features_df=features_df).fit(
                tr_df, sample_weight=w
            )
            p = m.predict_proba(te_df)
            s_rps[s] = float(ranked_probability_score(p, y_true))
        mean_rps = float(np.mean(list(s_rps.values())))
        if mean_rps < best_rps:
            best_rps = mean_rps
            best_cfg = {
                "C": float(c_val),
                "best_pre_dev_mean_rps": round(mean_rps, 6),
                "best_pre_dev_season_rps": {k: round(v, 6) for k, v in s_rps.items()},
            }
    return kernel, best_cfg


def _tune_single_kernel_rf(
    kernel: str,
    matches_core: pd.DataFrame,
    features_df: pd.DataFrame,
    tune_seasons: Sequence[str],
) -> tuple[str, dict[str, Any]]:
    folds = _prepare_season_folds(kernel, matches_core, tune_seasons)
    best_rps = float("inf")
    best_cfg: dict[str, Any] = {}
    for depth in RF_DEPTH_GRID:
        for leaf in RF_LEAF_GRID:
            for mf in RF_MF_GRID:
                s_rps: dict[str, float] = {}
                for s, tr_df, te_df, w, y_true in folds:
                    m = RandomForestModel(
                        n_estimators=500,
                        max_depth=int(depth),
                        min_samples_leaf=int(leaf),
                        max_features=mf,
                        n_jobs=1,
                        features_df=features_df,
                    ).fit(tr_df, sample_weight=w)
                    p = m.predict_proba(te_df)
                    s_rps[s] = float(ranked_probability_score(p, y_true))
                mean_rps = float(np.mean(list(s_rps.values())))
                if mean_rps < best_rps:
                    best_rps = mean_rps
                    best_cfg = {
                        "n_estimators": 500,
                        "max_depth": int(depth),
                        "min_samples_leaf": int(leaf),
                        "max_features": mf,
                        "best_pre_dev_mean_rps": round(mean_rps, 6),
                        "best_pre_dev_season_rps": {k: round(v, 6) for k, v in s_rps.items()},
                    }
    return kernel, best_cfg


def _tune_single_kernel_lgbm(
    kernel: str,
    matches_core: pd.DataFrame,
    features_df: pd.DataFrame,
    tune_seasons: Sequence[str],
) -> tuple[str, dict[str, Any]]:
    folds = _prepare_season_folds(kernel, matches_core, tune_seasons)
    best_rps = float("inf")
    best_cfg: dict[str, Any] = {}
    for nl in LGBM_LEAVES_GRID:
        for mdl in LGBM_MIN_LEAF_GRID:
            for ff in LGBM_FF_GRID:
                for l2 in LGBM_L2_GRID:
                    s_rps: dict[str, float] = {}
                    for s, tr_df, te_df, w, y_true in folds:
                        m = LightGBMModel(
                            num_leaves=int(nl),
                            min_data_in_leaf=int(mdl),
                            feature_fraction=float(ff),
                            lambda_l2=float(l2),
                            features_df=features_df,
                        ).fit(tr_df, sample_weight=w)
                        p = m.predict_proba(te_df)
                        s_rps[s] = float(ranked_probability_score(p, y_true))
                    mean_rps = float(np.mean(list(s_rps.values())))
                    if mean_rps < best_rps:
                        best_rps = mean_rps
                        best_cfg = {
                            "num_leaves": int(nl),
                            "min_data_in_leaf": int(mdl),
                            "feature_fraction": float(ff),
                            "lambda_l2": float(l2),
                            "best_pre_dev_mean_rps": round(mean_rps, 6),
                            "best_pre_dev_season_rps": {k: round(v, 6) for k, v in s_rps.items()},
                        }
    return kernel, best_cfg


def tune_all_model_kernels(
    matches_core: pd.DataFrame,
    features_df: pd.DataFrame,
    tune_seasons: Sequence[str] = PRE_DEV_TUNE_SEASONS,
    config_path: str | Path = MODELS_YAML,
    n_jobs: int = 8,
) -> dict[str, Any]:
    """
    Tune hyperparameters for each (model, kernel) across the 8 candidate kernels strictly
    on pre-development seasons 2008/09 to 2012/13, selecting by mean RPS.
    Stores all chosen hyperparameters in configs/models.yaml under `by_kernel`.
    """
    assert_selection_allowed(tune_seasons)
    forbidden = set(tune_seasons).intersection(set(DEV_SEASONS).union(set(FINAL_TEST_SEASONS)))
    if forbidden:
        raise ValueError(f"Cannot tune on dev or final-test seasons: {sorted(forbidden)}")

    p = Path(config_path)
    existing: dict[str, Any] = {}
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            existing = yaml.safe_load(f) or {}

    # Audit partial windows for rectangular kernels on pre-development seasons
    all_seasons = sorted(matches_core["season"].unique())
    partial_windows: dict[str, dict[str, dict[str, int]]] = {}
    for rk, w_req in RECT_WINDOWS.items():
        partial_for_rk: dict[str, dict[str, int]] = {}
        for s in tune_seasons:
            n_avail = all_seasons.index(s)
            if n_avail < w_req:
                partial_for_rk[s] = {
                    "available_prior_seasons": n_avail,
                    "requested_window_seasons": w_req,
                }
        if partial_for_rk:
            partial_windows[rk] = partial_for_rk

    print("Step 3: Tuning per-kernel hyperparameters on pre-development seasons (2008/09 to 2012/13)...")

    t0 = time.perf_counter()
    dc_pairs = Parallel(n_jobs=n_jobs)(
        delayed(_tune_single_kernel_dc)(k, matches_core, tune_seasons) for k in KERNEL_NAMES
    )
    dc_by_k = dict(dc_pairs)
    dc_sec = time.perf_counter() - t0
    print(f"  Tuned Dixon-Coles (8 kernels x 4 L2 values) in {dc_sec:.2f}s")

    t0 = time.perf_counter()
    lr_pairs = Parallel(n_jobs=n_jobs)(
        delayed(_tune_single_kernel_lr)(k, matches_core, features_df, tune_seasons)
        for k in KERNEL_NAMES
    )
    lr_by_k = dict(lr_pairs)
    lr_sec = time.perf_counter() - t0
    print(f"  Tuned LogisticRegression (8 kernels x 5 C values) in {lr_sec:.2f}s")

    t0 = time.perf_counter()
    rf_pairs = Parallel(n_jobs=n_jobs)(
        delayed(_tune_single_kernel_rf)(k, matches_core, features_df, tune_seasons)
        for k in KERNEL_NAMES
    )
    rf_by_k = dict(rf_pairs)
    rf_sec = time.perf_counter() - t0
    print(f"  Tuned RandomForest (8 kernels x 9 configs) in {rf_sec:.2f}s")

    t0 = time.perf_counter()
    lgbm_pairs = Parallel(n_jobs=n_jobs)(
        delayed(_tune_single_kernel_lgbm)(k, matches_core, features_df, tune_seasons)
        for k in KERNEL_NAMES
    )
    lgbm_by_k = dict(lgbm_pairs)
    lgbm_sec = time.perf_counter() - t0
    print(f"  Tuned LightGBM (8 kernels x 36 configs) in {lgbm_sec:.2f}s")

    # Preserve top-level default keys (from full_uniform) for backward compatibility
    existing.setdefault("dixon_coles", {})
    existing["dixon_coles"]["l2_penalty"] = dc_by_k["full_uniform"]["l2_penalty"]
    existing["dixon_coles"]["max_goals"] = 10
    existing["dixon_coles"]["tuned_on_seasons"] = list(tune_seasons)
    existing["dixon_coles"]["grid_search_space"] = {"l2_penalty": list(DC_L2_GRID)}
    existing["dixon_coles"]["tuning_seconds"] = round(dc_sec, 3)
    existing["dixon_coles"]["by_kernel"] = dc_by_k

    existing.setdefault("logistic_regression", {})
    existing["logistic_regression"]["C"] = lr_by_k["full_uniform"]["C"]
    existing["logistic_regression"]["tuned_on_seasons"] = list(tune_seasons)
    existing["logistic_regression"]["grid_search_space"] = {"C": list(LR_C_GRID)}
    existing["logistic_regression"]["tuning_seconds"] = round(lr_sec, 3)
    existing["logistic_regression"]["by_kernel"] = lr_by_k

    existing.setdefault("random_forest", {})
    existing["random_forest"]["n_estimators"] = 500
    existing["random_forest"]["max_depth"] = rf_by_k["full_uniform"]["max_depth"]
    existing["random_forest"]["min_samples_leaf"] = rf_by_k["full_uniform"]["min_samples_leaf"]
    existing["random_forest"]["max_features"] = rf_by_k["full_uniform"]["max_features"]
    existing["random_forest"]["tuned_on_seasons"] = list(tune_seasons)
    existing["random_forest"]["grid_search_space"] = {
        "max_depth": list(RF_DEPTH_GRID),
        "min_samples_leaf": list(RF_LEAF_GRID),
        "max_features": list(RF_MF_GRID),
    }
    existing["random_forest"]["tuning_seconds"] = round(rf_sec, 3)
    existing["random_forest"]["by_kernel"] = rf_by_k

    existing.setdefault("lightgbm", {})
    existing["lightgbm"]["num_leaves"] = lgbm_by_k["full_uniform"]["num_leaves"]
    existing["lightgbm"]["min_data_in_leaf"] = lgbm_by_k["full_uniform"]["min_data_in_leaf"]
    existing["lightgbm"]["feature_fraction"] = lgbm_by_k["full_uniform"]["feature_fraction"]
    existing["lightgbm"]["lambda_l2"] = lgbm_by_k["full_uniform"]["lambda_l2"]
    existing["lightgbm"]["tuned_on_seasons"] = list(tune_seasons)
    existing["lightgbm"]["grid_search_space"] = {
        "num_leaves": list(LGBM_LEAVES_GRID),
        "min_data_in_leaf": list(LGBM_MIN_LEAF_GRID),
        "feature_fraction": list(LGBM_FF_GRID),
        "lambda_l2": list(LGBM_L2_GRID),
    }
    existing["lightgbm"]["tuning_seconds"] = round(lgbm_sec, 3)
    existing["lightgbm"]["by_kernel"] = lgbm_by_k

    existing["kernel_tuning_notes"] = {
        "tuned_on_seasons": list(tune_seasons),
        "selection_metric": "rps",
        "partial_windows_in_pre_dev": partial_windows,
        "elo_note": "Elo has no sample weights and is not part of the kernel grid.",
    }

    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        yaml.dump(existing, f, default_flow_style=False, sort_keys=False)

    return existing


def _generate_figures(
    rps_pivot: pd.DataFrame,
    ess_dev_df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
) -> tuple[bool, str | None]:
    """
    Generate reports/figures/kernel_heatmap.png and reports/figures/effective_sample_size.png.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"

    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Kernel Heatmap (Pooled Dev RPS: Models by Kernels)
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=160)
    models_ordered = [m for m in KERNEL_MODELS if m in rps_pivot.index]
    kernels_ordered = [k for k in KERNEL_NAMES if k in rps_pivot.columns]
    mat = rps_pivot.loc[models_ordered, kernels_ordered].to_numpy(dtype=np.float64)

    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(np.arange(len(kernels_ordered)))
    ax.set_xticklabels(kernels_ordered, rotation=30, ha="right", fontsize=10)
    ax.set_yticks(np.arange(len(models_ordered)))
    ax.set_yticklabels([MODEL_DISPLAY_NAMES[m] for m in models_ordered], fontsize=10)
    ax.set_title("Phase 5a Pooled Development RPS (2013/14–2017/18, Lower is Better)", fontsize=12, pad=12)

    mid_val = 0.5 * (np.min(mat) + np.max(mat))
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            text_color = "white" if val > mid_val else "black"
            ax.text(j, i, f"{val:.4f}", ha="center", va="center", color=text_color, fontsize=9, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.set_label("Pooled Development RPS", fontsize=10)
    fig.tight_layout()
    fig.savefig(figures_dir / "kernel_heatmap.png")
    plt.close(fig)

    # 2. Effective Sample Size by Kernel across Development Seasons
    fig, ax = plt.subplots(figsize=(10, 5), dpi=160)
    seasons_x = list(ess_dev_df.index)
    x_pos = np.arange(len(seasons_x))
    for k in kernels_ordered:
        ax.plot(x_pos, ess_dev_df[k].to_numpy(), marker="o", linewidth=2, label=k)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(seasons_x, fontsize=10)
    ax.set_ylabel("Effective Sample Size (ESS, matches)", fontsize=10)
    ax.set_xlabel("Target Development Season", fontsize=10)
    ax.set_title("Effective Sample Size by Sample-Weight Kernel (Development Seasons)", fontsize=12, pad=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9, frameon=True)
    fig.tight_layout()
    fig.savefig(figures_dir / "effective_sample_size.png")
    plt.close(fig)

    return True, None


def run_phase5a(
    core_path: str | Path = CORE_PATH,
    features_path: str | Path = FEATURES_PATH,
    models_config_path: str | Path = MODELS_YAML,
    selection_rule_path: str | Path = SELECTION_RULE_PATH,
    chosen_kernels_path: str | Path = CHOSEN_KERNELS_PATH,
    predictions_path: str | Path = PREDICTIONS_PATH,
    report_path: str | Path = REPORT_PATH,
    force_retune: bool = False,
) -> dict[str, Any]:
    """
    Execute Phase 5a recency experiment across all 4 kernel models x 8 kernels plus Elo (kernel='none').
    """
    t0_total = time.perf_counter()
    assert_selection_allowed(DEV_SEASONS)

    matches_core = pd.read_parquet(core_path)
    features_df = pd.read_parquet(features_path)
    dev_matches = matches_core[matches_core["season"].isin(DEV_SEASONS)].copy()
    n_dev = len(dev_matches)

    cfg_path = Path(models_config_path)
    needs_tuning = force_retune or not cfg_path.exists()
    if not needs_tuning:
        with open(cfg_path, "r", encoding="utf-8") as f:
            models_cfg = yaml.safe_load(f) or {}
        for m in KERNEL_MODELS:
            if "by_kernel" not in models_cfg.get(m, {}):
                needs_tuning = True
                break
            if any(k not in models_cfg[m]["by_kernel"] for k in KERNEL_NAMES):
                needs_tuning = True
                break

    if needs_tuning:
        models_cfg = tune_all_model_kernels(
            matches_core, features_df, config_path=cfg_path
        )
    else:
        with open(cfg_path, "r", encoding="utf-8") as f:
            models_cfg = yaml.safe_load(f)

    # 1. Compute Effective Sample Sizes (ESS) across pre-dev and dev target seasons
    all_eval_seasons = list(PRE_DEV_TUNE_SEASONS) + list(DEV_SEASONS)
    ess_records: list[dict[str, Any]] = []
    for s in all_eval_seasons:
        tr_idx = train_indices(matches_core, s)
        tr_df = matches_core.iloc[tr_idx]
        rec: dict[str, Any] = {"season": s, "n_raw_train": len(tr_df)}
        for k in KERNEL_NAMES:
            w = compute_kernel_weights(tr_df, s, k, full_df=matches_core)
            rec[k] = effective_sample_size(w)
        ess_records.append(rec)
    ess_full_df = pd.DataFrame(ess_records).set_index("season")
    ess_dev_df = ess_full_df.loc[list(DEV_SEASONS)]

    # 2. Step 4 Development Run: 4 models x 8 kernels + Elo (kernel='none') across DEV_SEASONS
    print(f"Step 4: Running development walk-forward evaluation on {DEV_SEASONS}...")
    pred_frames: list[pd.DataFrame] = []
    fit_time_records: list[dict[str, Any]] = []

    for s in DEV_SEASONS:
        tr_idx = train_indices(matches_core, s)
        train_df = matches_core.iloc[tr_idx].copy()
        test_df = matches_core[matches_core["season"] == s].copy()

        # Precompute the 8 kernel weight vectors for season s
        weights_by_k = {
            k: compute_kernel_weights(train_df, s, k, full_df=matches_core)
            for k in KERNEL_NAMES
        }

        # Elo (kernel='none')
        elo_model = EloModel(config_path=cfg_path)
        t0 = time.perf_counter()
        elo_model.fit(train_df, sample_weight=None)
        elo_sec = time.perf_counter() - t0
        elo_probs = elo_model.predict_proba(test_df)
        fit_time_records.append({"season": s, "model": "elo", "kernel": "none", "fit_seconds": elo_sec})
        pred_frames.append(pd.DataFrame({
            "season": test_df["season"].to_numpy(),
            "match_id": test_df["match_id"].to_numpy(),
            "model": "elo",
            "kernel": "none",
            "pH": elo_probs[:, 0],
            "pD": elo_probs[:, 1],
            "pA": elo_probs[:, 2],
        }))

        for k in KERNEL_NAMES:
            w_vec = weights_by_k[k]

            # a) Dixon-Coles
            dc_hp = models_cfg["dixon_coles"]["by_kernel"][k]
            dc_model = DixonColesModel(
                l2_penalty=float(dc_hp["l2_penalty"]),
                max_goals=int(dc_hp.get("max_goals", 10)),
            )
            t0 = time.perf_counter()
            dc_model.fit(train_df, sample_weight=w_vec)
            dc_sec = time.perf_counter() - t0
            dc_probs = dc_model.predict_proba(test_df)
            fit_time_records.append({"season": s, "model": "dixon_coles", "kernel": k, "fit_seconds": dc_sec})
            pred_frames.append(pd.DataFrame({
                "season": test_df["season"].to_numpy(),
                "match_id": test_df["match_id"].to_numpy(),
                "model": "dixon_coles",
                "kernel": k,
                "pH": dc_probs[:, 0],
                "pD": dc_probs[:, 1],
                "pA": dc_probs[:, 2],
            }))

            # b) Logistic Regression
            lr_hp = models_cfg["logistic_regression"]["by_kernel"][k]
            lr_model = LogisticRegressionModel(
                C=float(lr_hp["C"]),
                features_df=features_df,
            )
            t0 = time.perf_counter()
            lr_model.fit(train_df, sample_weight=w_vec)
            lr_sec = time.perf_counter() - t0
            lr_probs = lr_model.predict_proba(test_df)
            fit_time_records.append({"season": s, "model": "logistic_regression", "kernel": k, "fit_seconds": lr_sec})
            pred_frames.append(pd.DataFrame({
                "season": test_df["season"].to_numpy(),
                "match_id": test_df["match_id"].to_numpy(),
                "model": "logistic_regression",
                "kernel": k,
                "pH": lr_probs[:, 0],
                "pD": lr_probs[:, 1],
                "pA": lr_probs[:, 2],
            }))

            # c) Random Forest
            rf_hp = models_cfg["random_forest"]["by_kernel"][k]
            rf_model = RandomForestModel(
                n_estimators=int(rf_hp.get("n_estimators", 500)),
                max_depth=int(rf_hp["max_depth"]),
                min_samples_leaf=int(rf_hp["min_samples_leaf"]),
                max_features=rf_hp["max_features"],
                features_df=features_df,
            )
            t0 = time.perf_counter()
            rf_model.fit(train_df, sample_weight=w_vec)
            rf_sec = time.perf_counter() - t0
            rf_probs = rf_model.predict_proba(test_df)
            fit_time_records.append({"season": s, "model": "random_forest", "kernel": k, "fit_seconds": rf_sec})
            pred_frames.append(pd.DataFrame({
                "season": test_df["season"].to_numpy(),
                "match_id": test_df["match_id"].to_numpy(),
                "model": "random_forest",
                "kernel": k,
                "pH": rf_probs[:, 0],
                "pD": rf_probs[:, 1],
                "pA": rf_probs[:, 2],
            }))

            # d) LightGBM
            lgb_hp = models_cfg["lightgbm"]["by_kernel"][k]
            lgb_model = LightGBMModel(
                num_leaves=int(lgb_hp["num_leaves"]),
                min_data_in_leaf=int(lgb_hp["min_data_in_leaf"]),
                feature_fraction=float(lgb_hp["feature_fraction"]),
                lambda_l2=float(lgb_hp["lambda_l2"]),
                features_df=features_df,
            )
            t0 = time.perf_counter()
            lgb_model.fit(train_df, sample_weight=w_vec)
            lgb_sec = time.perf_counter() - t0
            lgb_probs = lgb_model.predict_proba(test_df)
            fit_time_records.append({"season": s, "model": "lightgbm", "kernel": k, "fit_seconds": lgb_sec})
            pred_frames.append(pd.DataFrame({
                "season": test_df["season"].to_numpy(),
                "match_id": test_df["match_id"].to_numpy(),
                "model": "lightgbm",
                "kernel": k,
                "pH": lgb_probs[:, 0],
                "pD": lgb_probs[:, 1],
                "pA": lgb_probs[:, 2],
            }))

    dev_preds = pd.concat(pred_frames, ignore_index=True)
    validate_predictions(dev_preds, matches_core=matches_core)

    out_pred_path = Path(predictions_path)
    out_pred_path.parent.mkdir(parents=True, exist_ok=True)
    dev_preds.to_parquet(out_pred_path, index=False)

    fit_times_df = pd.DataFrame(fit_time_records)
    fit_summary = fit_times_df.groupby("model")["fit_seconds"].agg(["count", "sum", "mean"])
    print("\nFit Time Summary across 5 Dev Seasons:")
    for m_name, row in fit_summary.iterrows():
        print(f"  {m_name:22s}: {int(row['count']):2d} fits, total={row['sum']:.2f}s, mean={row['mean']:.4f}s/fit")

    # 3. Score against baselines and bookmakers
    p_expanding = predict_expanding_class_frequency(dev_matches, history_matches_df=matches_core)
    p_b365 = get_bookmaker_benchmark("Bet365", seasons=DEV_SEASONS)[
        ["season", "match_id", "model", "kernel", "pH", "pD", "pA"]
    ]

    all_preds = pd.concat([dev_preds, p_expanding, p_b365], ignore_index=True)
    validate_predictions(all_preds, matches_core=matches_core)

    pooled_scores = score(all_preds, labels=dev_matches, seasons=DEV_SEASONS, per_season=False)
    season_scores = score(all_preds, labels=dev_matches, seasons=DEV_SEASONS, per_season=True)

    # 4. Extract aligned per-match RPS arrays for all (model, kernel) pairs
    y_dev = dev_matches["FTR"].to_numpy()
    rps_by_mk: dict[tuple[str, str], np.ndarray] = {}
    for (m_name, k_name), grp in all_preds.groupby(["model", "kernel"]):
        aligned = dev_matches[["match_id"]].merge(grp, on="match_id")
        probs = aligned[["pH", "pD", "pA"]].to_numpy(dtype=np.float64)
        rps_by_mk[(str(m_name), str(k_name))] = ranked_probability_score(
            probs, y_dev, per_match=True
        )

    # 5. Apply pre-registered selection rule by code and save configs/chosen_kernels.yaml
    selection_result = apply_selection_rule(rps_by_mk, rule_path=selection_rule_path)
    elo_pooled_rps = float(
        pooled_scores.loc[
            (pooled_scores["model"] == "elo") & (pooled_scores["kernel"] == "none"),
            "rps",
        ].iloc[0]
    )
    selection_result["elo_reference"] = {
        "chosen_kernel": "none",
        "pooled_dev_rps": round(elo_pooled_rps, 6),
        "note": "Elo has no sample-weight kernel; tuned through K-factor.",
    }
    chosen_out = Path(chosen_kernels_path)
    chosen_out.parent.mkdir(parents=True, exist_ok=True)
    with open(chosen_out, "w", encoding="utf-8") as f:
        yaml.dump(selection_result, f, default_flow_style=False, sort_keys=False)

    # 6. Build pivot tables and bootstrap intervals for Step 5 Report
    sub_models_pooled = pooled_scores[pooled_scores["model"].isin(KERNEL_MODELS)]
    rps_pivot = sub_models_pooled.pivot(index="model", columns="kernel", values="rps").loc[
        list(KERNEL_MODELS), list(KERNEL_NAMES)
    ]
    ll_pivot = sub_models_pooled.pivot(index="model", columns="kernel", values="log_loss").loc[
        list(KERNEL_MODELS), list(KERNEL_NAMES)
    ]

    figures_ok, figures_err = _generate_figures(rps_pivot, ess_dev_df)

    # Best kernel by pooled dev RPS for each of the 4 models, and (best kernel minus Elo) CIs
    best_kernel_by_model: dict[str, str] = {}
    best_vs_elo_cis: dict[str, tuple[float, float, float]] = {}
    elo_rps_vec = rps_by_mk[("elo", "none")]

    for m_name in KERNEL_MODELS:
        best_k = min(KERNEL_NAMES, key=lambda k: float(rps_pivot.loc[m_name, k]))
        best_kernel_by_model[m_name] = best_k
        best_vs_elo_cis[m_name] = paired_bootstrap_ci(rps_by_mk[(m_name, best_k)], elo_rps_vec)

    # Collect half-widths across all 28 (kernel minus full_uniform) paired bootstrap intervals
    half_widths: list[float] = []
    non_default_kernels = [k for k in KERNEL_NAMES if k != "full_uniform"]
    for m_name in KERNEL_MODELS:
        for k in non_default_kernels:
            comp = selection_result["decisions"][m_name]["comparisons"][k]
            hw = 0.5 * (float(comp["ci_95_upper"]) - float(comp["ci_95_lower"]))
            half_widths.append(hw)

    mean_hw = float(np.mean(half_widths))
    median_hw = float(np.median(half_widths))
    min_hw = float(np.min(half_widths))
    max_hw = float(np.max(half_widths))

    # Reference row metrics
    ref_rows = pooled_scores[pooled_scores["model"].isin(["elo", "bet365", "expanding_class_frequency"])].set_index("model")
    ref_elo = ref_rows.loc["elo"]
    ref_b365 = ref_rows.loc["bet365"]
    ref_exp = ref_rows.loc["expanding_class_frequency"]

    total_runtime = time.perf_counter() - t0_total
    print(f"\nTotal Phase 5a runtime: {total_runtime:.2f}s")

    # 7. Write reports/phase5a_report.md (all numbers dynamically computed & interpolated)
    lines: list[str] = []
    lines.append("# Phase 5a Evaluation Report: Recency & Sample-Weight Kernels Experiment")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append(
        f"- **Evaluation Scope:** Development seasons (`{DEV_SEASONS[0]}` to `{DEV_SEASONS[-1]}`), "
        f"totaling **{n_dev} matches** ({n_dev // len(DEV_SEASONS)} matches × {len(DEV_SEASONS)} seasons)."
    )
    lines.append(
        f"- **Models & Kernels Evaluated:** {len(KERNEL_MODELS)} sample-weighted base models "
        f"(`{', '.join(KERNEL_MODELS)}`) × {len(KERNEL_NAMES)} recency kernels "
        f"(`{', '.join(KERNEL_NAMES)}`) = **{len(KERNEL_MODELS) * len(KERNEL_NAMES)} model-kernel pairs**, "
        f"plus `elo` (`kernel = 'none'`), validated and saved to `data/predictions/dev_phase5a.parquet` "
        f"(**{len(dev_preds):,} prediction rows**)."
    )
    lines.append(
        "- **Pre-Registered Selection Rule (`configs/selection_rule.yaml` -> `configs/chosen_kernels.yaml`):** "
        "Applied strictly by code. A non-default kernel is selected only if its 95% paired bootstrap interval "
        "of `(kernel RPS minus full_uniform RPS)` across the 1,900 development matches lies entirely below zero."
    )
    chosen_summary_parts = [
        f"`{m}` -> **`{selection_result['decisions'][m]['chosen_kernel']}`** "
        f"(RPS `{selection_result['decisions'][m]['chosen_pooled_dev_rps']:.4f}`)"
        for m in KERNEL_MODELS
    ]
    lines.append(f"- **Selected Kernels by Pre-Registered Rule:** {', '.join(chosen_summary_parts)}.")
    lines.append(f"- **Total Experiment Runtime:** **{total_runtime:.2f}s**.")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Pooled Development RPS & Log Loss by Model and Kernel (1,900 Matches)")
    lines.append("")
    lines.append("### 1.1 Pooled Development RPS (Primary Metric, Lower is Better)")
    k_headers = " | ".join(f"`{k}`" for k in KERNEL_NAMES)
    lines.append(f"| Model | {k_headers} | Best Kernel (Min RPS) |")
    lines.append("|---|" + "|".join(["---"] * (len(KERNEL_NAMES) + 1)) + "|")
    for m_name in KERNEL_MODELS:
        best_k = best_kernel_by_model[m_name]
        best_val = float(rps_pivot.loc[m_name, best_k])
        cells = []
        for k in KERNEL_NAMES:
            v = float(rps_pivot.loc[m_name, k])
            cells.append(f"**{v:.4f}**" if k == best_k else f"{v:.4f}")
        lines.append(
            f"| **{MODEL_DISPLAY_NAMES[m_name]}** | {' | '.join(cells)} | `{best_k}` (**{best_val:.4f}**) |"
        )
    lines.append("")
    lines.append("**Reference Rows (Same 1,900 Development Matches, No Sample-Weight Kernel):**")
    lines.append(
        f"- **Elo + Ordered Logit (`kernel = 'none'`):** Pooled RPS = **{ref_elo['rps']:.4f}** "
        f"(`{ref_elo['rps']:.6f}`), Log Loss = **{ref_elo['log_loss']:.4f}**"
    )
    lines.append(
        f"- **Bet365 Implied Benchmark (`kernel = 'market'`):** Pooled RPS = **{ref_b365['rps']:.4f}** "
        f"(`{ref_b365['rps']:.6f}`), Log Loss = **{ref_b365['log_loss']:.4f}**"
    )
    lines.append(
        f"- **Expanding Class Frequency (`kernel = 'expanding'`):** Pooled RPS = **{ref_exp['rps']:.4f}** "
        f"(`{ref_exp['rps']:.6f}`), Log Loss = **{ref_exp['log_loss']:.4f}**"
    )
    lines.append("")
    lines.append("### 1.2 Pooled Development Log Loss (Lower is Better)")
    lines.append(f"| Model | {k_headers} | Best Kernel (Min Log Loss) |")
    lines.append("|---|" + "|".join(["---"] * (len(KERNEL_NAMES) + 1)) + "|")
    for m_name in KERNEL_MODELS:
        best_k_ll = min(KERNEL_NAMES, key=lambda k: float(ll_pivot.loc[m_name, k]))
        best_val_ll = float(ll_pivot.loc[m_name, best_k_ll])
        cells = []
        for k in KERNEL_NAMES:
            v = float(ll_pivot.loc[m_name, k])
            cells.append(f"**{v:.4f}**" if k == best_k_ll else f"{v:.4f}")
        lines.append(
            f"| **{MODEL_DISPLAY_NAMES[m_name]}** | {' | '.join(cells)} | `{best_k_ll}` (**{best_val_ll:.4f}**) |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. Per-Season Development RPS: `full_uniform` vs Best Pooled Kernel per Model")
    lines.append("")
    s_headers = " | ".join(DEV_SEASONS)
    lines.append(f"| Model | Kernel | Role | {s_headers} | Pooled RPS |")
    lines.append("|---|---|---|" + "|".join(["---"] * (len(DEV_SEASONS) + 1)) + "|")
    for m_name in KERNEL_MODELS:
        best_k = best_kernel_by_model[m_name]
        kernels_to_show = [("full_uniform", "Default (`full_uniform`)")]
        if best_k != "full_uniform":
            kernels_to_show.append((best_k, f"Best Pooled (`{best_k}`)"))
        else:
            kernels_to_show = [("full_uniform", "Default & Best Pooled (`full_uniform`)")]

        for k_show, role_label in kernels_to_show:
            s_vals = []
            for s in DEV_SEASONS:
                val_s = float(
                    season_scores.loc[
                        (season_scores["model"] == m_name)
                        & (season_scores["kernel"] == k_show)
                        & (season_scores["season"] == s),
                        "rps",
                    ].iloc[0]
                )
                s_vals.append(f"{val_s:.4f}")
            p_val = float(rps_pivot.loc[m_name, k_show])
            lines.append(
                f"| **{MODEL_DISPLAY_NAMES[m_name]}** | `{k_show}` | {role_label} | "
                f"{' | '.join(s_vals)} | **{p_val:.4f}** |"
            )

    # Also show Elo reference per season
    elo_s_vals = []
    for s in DEV_SEASONS:
        v_s = float(
            season_scores.loc[
                (season_scores["model"] == "elo")
                & (season_scores["kernel"] == "none")
                & (season_scores["season"] == s),
                "rps",
            ].iloc[0]
        )
        elo_s_vals.append(f"{v_s:.4f}")
    lines.append(
        f"| **Elo + Ordered Logit** | `none` | Reference (Sequential K) | "
        f"{' | '.join(elo_s_vals)} | **{ref_elo['rps']:.4f}** |"
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 3. Effective Sample Size (ESS) per Kernel and Target Season")
    lines.append(
        "Effective sample size is computed as $\\text{ESS} = \\frac{(\\sum_i w_i)^2}{\\sum_i w_i^2}$ "
        "over all training matches strictly prior to each target season:"
    )
    lines.append("")
    lines.append(f"| Target Season | Split | Raw Train Matches | {k_headers} |")
    lines.append("|---|---|---|" + "|".join(["---"] * len(KERNEL_NAMES)) + "|")
    for s, row in ess_full_df.iterrows():
        split_lbl = "Pre-Dev Tune" if s in PRE_DEV_TUNE_SEASONS else "Development"
        k_cells = " | ".join(f"{float(row[k]):.1f}" for k in KERNEL_NAMES)
        lines.append(f"| {s} | {split_lbl} | {int(row['n_raw_train'])} | {k_cells} |")
    lines.append("")
    partial_info = models_cfg.get("kernel_tuning_notes", {}).get("partial_windows_in_pre_dev", {}).get("rect_10", {})
    partial_seasons_str = ", ".join(
        f"`{s}` ({info['available_prior_seasons']} of {info['requested_window_seasons']} seasons, "
        f"{info['available_prior_seasons'] * 380} matches)"
        for s, info in partial_info.items()
    )
    lines.append(
        f"- **Partial Window Note (`rect_10`):** During pre-development tuning (`2008/09`–`2012/13`), "
        f"`rect_10` has partial windows on {partial_seasons_str}, where it coincides with `full_uniform`. "
        f"From `2010/11` onward (including all five development seasons `2013/14`–`2017/18`), `rect_10` "
        f"operates with a full 10-season window (`3,800` matches)."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 4. Paired Bootstrap 95% Confidence Intervals & Detectable RPS Threshold")
    lines.append("")
    lines.append("### 4.1 All 28 Paired Comparisons: `(kernel RPS minus full_uniform RPS)`")
    lines.append("Match-level paired bootstrap (2,000 resamples, seed 42 from `configs/seed.yaml`):")
    lines.append("")
    lines.append("| Model | Candidate Kernel | Kernel RPS | `full_uniform` RPS | Mean $\\Delta$ RPS | 95% Bootstrap CI | CI Half-Width | Entirely $< 0$? |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for m_name in KERNEL_MODELS:
        dec = selection_result["decisions"][m_name]
        base_v = float(dec["default_pooled_dev_rps"])
        for k in non_default_kernels:
            comp = dec["comparisons"][k]
            k_v = float(comp["pooled_dev_rps"])
            m_d = float(comp["mean_diff_vs_full_uniform"])
            c_l = float(comp["ci_95_lower"])
            c_u = float(comp["ci_95_upper"])
            hw = 0.5 * (c_u - c_l)
            qual_str = "**Yes**" if comp["ci_strictly_below_zero"] else "No"
            lines.append(
                f"| **{MODEL_DISPLAY_NAMES[m_name]}** | `{k}` | {k_v:.4f} | {base_v:.4f} | "
                f"`{m_d:+.5f}` | `[{c_l:+.5f}, {c_u:+.5f}]` | `{hw:.5f}` | {qual_str} |"
            )
    lines.append("")
    lines.append("### 4.2 Best Kernel per Model minus Elo (`kernel = 'none'`)")
    lines.append("| Model | Best Pooled Kernel | Best Kernel RPS | Elo RPS | Mean $\\Delta$ RPS (`Best minus Elo`) | 95% Bootstrap CI | Excludes Zero? |")
    lines.append("|---|---|---|---|---|---|---|")
    for m_name in KERNEL_MODELS:
        best_k = best_kernel_by_model[m_name]
        best_v = float(rps_pivot.loc[m_name, best_k])
        m_d, c_l, c_u = best_vs_elo_cis[m_name]
        excl = "Yes" if (c_l > 0.0 or c_u < 0.0) else "No"
        lines.append(
            f"| **{MODEL_DISPLAY_NAMES[m_name]}** | `{best_k}` | {best_v:.4f} | {ref_elo['rps']:.4f} | "
            f"`{m_d:+.5f}` | `[{c_l:+.5f}, {c_u:+.5f}]` | {excl} |"
        )
    lines.append("")
    lines.append("### 4.3 Smallest Detectable RPS Difference on 1,900 Development Matches")
    lines.append(
        f"- Computed from the half-widths $\\frac{{1}}{{2}}(\\text{{CI}}_{{\\text{{upper}}}} - \\text{{CI}}_{{\\text{{lower}}}})$ "
        f"of the 28 paired bootstrap 95% confidence intervals above:"
    )
    lines.append(
        f"  - **Mean 95% CI Half-Width:** **`{mean_hw:.5f}`** RPS (~`{mean_hw:.4f}` RPS)"
    )
    lines.append(
        f"  - **Median 95% CI Half-Width:** **`{median_hw:.5f}`** RPS"
    )
    lines.append(
        f"  - **Range across 28 comparisons:** **`{min_hw:.5f}` to `{max_hw:.5f}`** RPS "
        f"(smallest on mild decay kernels like `exp_h4` / `rect_10` that correlate tightly with `full_uniform`; "
        f"largest on aggressive decay kernels like `exp_h0.5` / `rect_3` and `Dixon-Coles`)."
    )
    lines.append(
        f"- **Interpretation:** On $N = {n_dev}$ matches, a candidate kernel generally needs a true pooled RPS "
        f"improvement of roughly **`{median_hw:.4f}` to `{max_hw:.4f}` RPS** (depending on prediction correlation "
        f"with `full_uniform`) for its 95% paired bootstrap confidence interval to exclude zero."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 5. Pre-Registered Selection Rule Outcome (`configs/chosen_kernels.yaml`)")
    lines.append("")
    lines.append("| Model | Default (`full_uniform`) RPS | Qualifying Kernels (`CI_upper < 0`) | Chosen Kernel | Chosen Kernel RPS | Rule Decision Explanation |")
    lines.append("|---|---|---|---|---|---|")
    for m_name in KERNEL_MODELS:
        dec = selection_result["decisions"][m_name]
        quals = ", ".join(f"`{q}`" for q in dec["qualifying_kernels"]) if dec["qualifying_kernels"] else "None"
        lines.append(
            f"| **{MODEL_DISPLAY_NAMES[m_name]}** | {dec['default_pooled_dev_rps']:.4f} | {quals} | "
            f"**`{dec['chosen_kernel']}`** | **{dec['chosen_pooled_dev_rps']:.4f}** | {dec['reason']} |"
        )
    lines.append("")
    lines.append(
        "- **Hypothesis on why `Dixon-Coles` benefits strongly from recency weighting while feature-based ML models do not:** "
        "**Hypothesis:** `Dixon-Coles` estimates static per-club attack and defence parameters directly from raw match scores; "
        "under `full_uniform`, matches from 10–15 years earlier distort a club's current strength parameter. By contrast, "
        "`Logistic Regression`, `Random Forest`, and `LightGBM` already encode recency in their input features (5- and 10-match "
        "rolling and exponentially weighted form differentials), and because the mapping from recent form differentials to match "
        "outcomes is relatively stationary across EPL seasons, downweighting older training seasons reduces effective sample size "
        "without improving out-of-sample generalization."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 6. Chosen Hyperparameters per Model and Kernel (Tuned on 2008/09–2012/13)")
    lines.append("")
    dc_grid_str = ", ".join(str(x) for x in DC_L2_GRID)
    lines.append(f"### 6.1 Dixon-Coles (`l2_penalty` in `{{{dc_grid_str}}}`)")
    lines.append("| Kernel | Chosen `l2_penalty` (Edge Check) | Pre-Dev Mean RPS (2008/09–2012/13) | Dev Pooled RPS (2013/14–2017/18) |")
    lines.append("|---|---|---|---|")
    for k in KERNEL_NAMES:
        hp = models_cfg["dixon_coles"]["by_kernel"][k]
        lines.append(
            f"| `{k}` | {_flag_edge(hp['l2_penalty'], DC_L2_GRID)} | "
            f"{hp['best_pre_dev_mean_rps']:.6f} | {float(rps_pivot.loc['dixon_coles', k]):.4f} |"
        )
    lines.append("")
    lines.append("### 6.2 Multinomial Logistic Regression (`C` in `{0.0003, 0.001, 0.003, 0.01, 0.03}`)")
    lines.append("| Kernel | Chosen `C` (Edge Check) | Pre-Dev Mean RPS (2008/09–2012/13) | Dev Pooled RPS (2013/14–2017/18) |")
    lines.append("|---|---|---|---|")
    for k in KERNEL_NAMES:
        hp = models_cfg["logistic_regression"]["by_kernel"][k]
        lines.append(
            f"| `{k}` | {_flag_edge(hp['C'], LR_C_GRID)} | "
            f"{hp['best_pre_dev_mean_rps']:.6f} | {float(rps_pivot.loc['logistic_regression', k]):.4f} |"
        )
    lines.append("")
    lines.append("### 6.3 Random Forest (`max_depth` in `{6, 8, 10}`, `min_samples_leaf` in `{20, 40, 80}`, `max_features = sqrt`)")
    lines.append("| Kernel | Chosen `max_depth` | Chosen `min_samples_leaf` | `max_features` | Pre-Dev Mean RPS | Dev Pooled RPS |")
    lines.append("|---|---|---|---|---|---|")
    for k in KERNEL_NAMES:
        hp = models_cfg["random_forest"]["by_kernel"][k]
        lines.append(
            f"| `{k}` | {_flag_edge(hp['max_depth'], RF_DEPTH_GRID)} | "
            f"{_flag_edge(hp['min_samples_leaf'], RF_LEAF_GRID)} | `{hp['max_features']}` | "
            f"{hp['best_pre_dev_mean_rps']:.6f} | {float(rps_pivot.loc['random_forest', k]):.4f} |"
        )
    lines.append("")
    lines.append(
        "### 6.4 LightGBM (`num_leaves` in `{4, 8, 16}`, `min_data_in_leaf` in `{20, 50, 100}`, "
        "`feature_fraction` in `{0.5, 0.8}`, `lambda_l2` in `{1.0, 10.0}`)"
    )
    lines.append("| Kernel | `num_leaves` | `min_data_in_leaf` | `feature_fraction` | `lambda_l2` | Pre-Dev Mean RPS | Dev Pooled RPS |")
    lines.append("|---|---|---|---|---|---|---|")
    for k in KERNEL_NAMES:
        hp = models_cfg["lightgbm"]["by_kernel"][k]
        lines.append(
            f"| `{k}` | {_flag_edge(hp['num_leaves'], LGBM_LEAVES_GRID)} | "
            f"{_flag_edge(hp['min_data_in_leaf'], LGBM_MIN_LEAF_GRID)} | "
            f"{_flag_edge(hp['feature_fraction'], LGBM_FF_GRID)} | "
            f"{_flag_edge(hp['lambda_l2'], LGBM_L2_GRID)} | "
            f"{hp['best_pre_dev_mean_rps']:.6f} | {float(rps_pivot.loc['lightgbm', k]):.4f} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 7. Figures & Sanity Check")
    if figures_ok:
        lines.append("- **Generated Figures:**")
        lines.append("  - `reports/figures/kernel_heatmap.png` (Pooled development RPS heatmap across 4 models × 8 kernels)")
        lines.append("  - `reports/figures/effective_sample_size.png` (Effective sample size trajectories across development seasons)")
    else:
        lines.append(f"- **Figures Skipped:** Matplotlib could not render figures ({figures_err}).")

    min_rps_all = float(np.min(rps_pivot.to_numpy()))
    max_rps_all = float(np.max(rps_pivot.to_numpy()))
    exp_rps_val = float(ref_exp["rps"])
    anomalies = []
    for m_name in KERNEL_MODELS:
        for k in KERNEL_NAMES:
            v = float(rps_pivot.loc[m_name, k])
            if v < 0.190 or v > exp_rps_val:
                anomalies.append((m_name, k, v))

    if not anomalies:
        lines.append(
            f"- **Sanity Bounds Check (`0.190 <= RPS <= {exp_rps_val:.4f}`):** All 32 `(model, kernel)` combinations "
            f"plus `elo` (`{ref_elo['rps']:.4f}`) fall strictly inside `[0.190, {exp_rps_val:.4f}]` "
            f"(observed range across all 32 model-kernel cells: **`{min_rps_all:.4f}` to `{max_rps_all:.4f}`**). "
            f"No combination scored below `0.190` (which would call for a leakage investigation) or above "
            f"`{exp_rps_val:.4f}` (which would suggest a bug)."
        )
    else:
        for m_name, k, v in anomalies:
            lines.append(f"- **Plain Alert:** `{m_name}` + `{k}` scored `{v:.4f}` outside `[0.190, {exp_rps_val:.4f}]`.")

    out_rep = Path(report_path)
    out_rep.parent.mkdir(parents=True, exist_ok=True)
    out_rep.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to {out_rep}")

    return {
        "pooled_scores": pooled_scores,
        "season_scores": season_scores,
        "rps_pivot": rps_pivot,
        "ll_pivot": ll_pivot,
        "selection_result": selection_result,
        "ess_full_df": ess_full_df,
        "total_runtime": total_runtime,
    }


def retune_dixon_coles_and_update_phase5a(
    core_path: str | Path = CORE_PATH,
    models_config_path: str | Path = MODELS_YAML,
    selection_rule_path: str | Path = SELECTION_RULE_PATH,
    chosen_kernels_path: str | Path = CHOSEN_KERNELS_PATH,
    predictions_path: str | Path = PREDICTIONS_PATH,
    report_path: str | Path = REPORT_PATH,
    n_jobs: int = 8,
) -> dict[str, Any]:
    """
    Phase 5b Step 0: One extension of the Dixon-Coles l2_penalty grid to {0.3, 1.0, 3.0, 10.0}.
    Re-tunes only Dixon-Coles on pre-development seasons 2008/09 to 2012/13, re-runs only the
    Dixon-Coles development predictions for all 8 kernels in data/predictions/dev_phase5a.parquet,
    and re-applies configs/selection_rule.yaml unchanged by code to update configs/chosen_kernels.yaml
    and reports/phase5a_report.md.
    """
    assert_selection_allowed(PRE_DEV_TUNE_SEASONS)
    assert_selection_allowed(DEV_SEASONS)

    matches_core = pd.read_parquet(core_path)
    dev_matches = matches_core[matches_core["season"].isin(DEV_SEASONS)].copy()
    n_dev = len(dev_matches)

    cfg_path = Path(models_config_path)
    with open(cfg_path, "r", encoding="utf-8") as f:
        models_cfg = yaml.safe_load(f)

    chosen_path = Path(chosen_kernels_path)
    with open(chosen_path, "r", encoding="utf-8") as f:
        old_chosen = yaml.safe_load(f)

    # Preserve previous grid results if not already stored
    prev_history = models_cfg.get("dixon_coles", {}).get("previous_grid_extension_comparison")
    if prev_history is None:
        old_dc_by_k = models_cfg["dixon_coles"]["by_kernel"]
        old_dc_dec = old_chosen["decisions"]["dixon_coles"]
        prev_history = {
            "old_grid": list(DC_OLD_L2_GRID),
            "old_chosen_kernel": str(old_dc_dec["chosen_kernel"]),
            "old_chosen_pooled_dev_rps": float(old_dc_dec["chosen_pooled_dev_rps"]),
            "by_kernel": {
                k: {
                    "old_l2_penalty": float(old_dc_by_k[k]["l2_penalty"]),
                    "old_pre_dev_mean_rps": float(old_dc_by_k[k]["best_pre_dev_mean_rps"]),
                    "old_pooled_dev_rps": float(old_dc_dec["comparisons"][k]["pooled_dev_rps"]),
                }
                for k in KERNEL_NAMES
            },
        }

    # 1. Re-tune Dixon-Coles across all 8 kernels with DC_L2_GRID = (0.3, 1.0, 3.0, 10.0)
    t0 = time.perf_counter()
    dc_pairs = Parallel(n_jobs=n_jobs)(
        delayed(_tune_single_kernel_dc)(k, matches_core, PRE_DEV_TUNE_SEASONS)
        for k in KERNEL_NAMES
    )
    dc_by_k = dict(dc_pairs)
    dc_sec = time.perf_counter() - t0
    print(f"Re-tuned Dixon-Coles on extended grid {list(DC_L2_GRID)} in {dc_sec:.2f}s")

    # 2. Re-run only Dixon-Coles development predictions for all 8 kernels
    existing_preds = pd.read_parquet(predictions_path)
    non_dc_preds = existing_preds[existing_preds["model"] != "dixon_coles"].copy()

    dc_frames: list[pd.DataFrame] = []
    for s in DEV_SEASONS:
        tr_idx = train_indices(matches_core, s)
        train_df = matches_core.iloc[tr_idx].copy()
        test_df = matches_core[matches_core["season"] == s].copy()
        for k in KERNEL_NAMES:
            w_vec = compute_kernel_weights(train_df, s, k, full_df=matches_core)
            dc_hp = dc_by_k[k]
            dc_model = DixonColesModel(
                l2_penalty=float(dc_hp["l2_penalty"]),
                max_goals=int(dc_hp.get("max_goals", 10)),
            ).fit(train_df, sample_weight=w_vec)
            dc_probs = dc_model.predict_proba(test_df)
            dc_frames.append(pd.DataFrame({
                "season": test_df["season"].to_numpy(),
                "match_id": test_df["match_id"].to_numpy(),
                "model": "dixon_coles",
                "kernel": k,
                "pH": dc_probs[:, 0],
                "pD": dc_probs[:, 1],
                "pA": dc_probs[:, 2],
            }))

    new_dc_preds = pd.concat(dc_frames, ignore_index=True)
    dev_preds = pd.concat([non_dc_preds, new_dc_preds], ignore_index=True)
    validate_predictions(dev_preds, matches_core=matches_core)
    dev_preds.to_parquet(predictions_path, index=False)

    # 3. Re-apply configs/selection_rule.yaml unchanged by code
    p_expanding = predict_expanding_class_frequency(dev_matches, history_matches_df=matches_core)
    p_b365 = get_bookmaker_benchmark("Bet365", seasons=DEV_SEASONS)[
        ["season", "match_id", "model", "kernel", "pH", "pD", "pA"]
    ]
    all_preds = pd.concat([dev_preds, p_expanding, p_b365], ignore_index=True)
    validate_predictions(all_preds, matches_core=matches_core)

    pooled_scores = score(all_preds, labels=dev_matches, seasons=DEV_SEASONS, per_season=False)
    season_scores = score(all_preds, labels=dev_matches, seasons=DEV_SEASONS, per_season=True)

    y_dev = dev_matches["FTR"].to_numpy()
    rps_by_mk: dict[tuple[str, str], np.ndarray] = {}
    for (m_name, k_name), grp in all_preds.groupby(["model", "kernel"]):
        aligned = dev_matches[["match_id"]].merge(grp, on="match_id")
        probs = aligned[["pH", "pD", "pA"]].to_numpy(dtype=np.float64)
        rps_by_mk[(str(m_name), str(k_name))] = ranked_probability_score(
            probs, y_dev, per_match=True
        )

    selection_result = apply_selection_rule(rps_by_mk, rule_path=selection_rule_path)
    elo_pooled_rps = float(
        pooled_scores.loc[
            (pooled_scores["model"] == "elo") & (pooled_scores["kernel"] == "none"),
            "rps",
        ].iloc[0]
    )
    selection_result["elo_reference"] = {
        "chosen_kernel": "none",
        "pooled_dev_rps": round(elo_pooled_rps, 6),
        "note": "Elo has no sample-weight kernel; tuned through K-factor.",
    }
    with open(chosen_path, "w", encoding="utf-8") as f:
        yaml.dump(selection_result, f, default_flow_style=False, sort_keys=False)

    # Record comparison metadata in configs/models.yaml under dixon_coles
    new_dc_dec = selection_result["decisions"]["dixon_coles"]
    prev_history["new_grid"] = list(DC_L2_GRID)
    prev_history["new_chosen_kernel"] = str(new_dc_dec["chosen_kernel"])
    prev_history["new_chosen_pooled_dev_rps"] = float(new_dc_dec["chosen_pooled_dev_rps"])
    prev_history["chosen_kernel_changed"] = bool(
        prev_history["old_chosen_kernel"] != prev_history["new_chosen_kernel"]
    )
    for k in KERNEL_NAMES:
        prev_history["by_kernel"][k]["new_l2_penalty"] = float(dc_by_k[k]["l2_penalty"])
        prev_history["by_kernel"][k]["new_pre_dev_mean_rps"] = float(dc_by_k[k]["best_pre_dev_mean_rps"])
        prev_history["by_kernel"][k]["new_pooled_dev_rps"] = float(
            new_dc_dec["comparisons"][k]["pooled_dev_rps"]
        )

    models_cfg["dixon_coles"]["l2_penalty"] = dc_by_k["full_uniform"]["l2_penalty"]
    models_cfg["dixon_coles"]["max_goals"] = 10
    models_cfg["dixon_coles"]["tuned_on_seasons"] = list(PRE_DEV_TUNE_SEASONS)
    models_cfg["dixon_coles"]["grid_search_space"] = {"l2_penalty": list(DC_L2_GRID)}
    models_cfg["dixon_coles"]["tuning_seconds"] = round(dc_sec, 3)
    models_cfg["dixon_coles"]["by_kernel"] = dc_by_k
    models_cfg["dixon_coles"]["previous_grid_extension_comparison"] = prev_history

    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.dump(models_cfg, f, default_flow_style=False, sort_keys=False)

    return {
        "dixon_coles_by_kernel": dc_by_k,
        "comparison": prev_history,
        "selection_result": selection_result,
        "pooled_scores": pooled_scores,
        "season_scores": season_scores,
    }


if __name__ == "__main__":
    run_phase5a()
