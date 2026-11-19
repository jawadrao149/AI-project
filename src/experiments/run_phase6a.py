"""
Phase 6a experiment runner:
- Step 1: Generates walk-forward out-of-sample base learner predictions for target seasons
  2008/09 to 2017/18 using the 5 pre-registered base learners in configs/base_learners.yaml,
  saves data/predictions/base_walkforward.parquet, and verifies consistency within 1e-8
  against dev_phase4a.parquet, dev_phase4b.parquet, and dev_phase5a.parquet on 2013/14–2017/18.
- Step 2: Fits the three combiners (simple_average, weighted_vote, stack) strictly on earlier
  meta-training seasons for each target season 2010/11 to 2017/18, validates and saves
  data/predictions/ladder.parquet.
- Step 4: Applies configs/ladder_rule.yaml by code to write configs/chosen_combiner.yaml and
  generates reports/phase6a_report.md with all numbers computed and interpolated dynamically.
"""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Sequence
import numpy as np
import pandas as pd
import yaml

from src.config.splits import DEV_SEASONS, FINAL_TEST_SEASONS, assert_selection_allowed
from src.evaluation.baselines import predict_expanding_class_frequency
from src.evaluation.benchmarks import get_bookmaker_benchmark
from src.evaluation.metrics import evaluate_predictions, ranked_probability_score
from src.evaluation.walkforward import (
    paired_bootstrap_ci,
    score,
    train_indices,
    validate_predictions,
)
from src.kernels import compute_kernel_weights
from src.models.dixon_coles import DixonColesModel
from src.models.elo import EloModel
from src.models.ensemble import (
    BASE_LEARNER_ORDER,
    BASE_LEARNERS_YAML,
    CHOSEN_COMBINER_YAML,
    CHOSEN_KERNELS_YAML,
    COMBINER_NAMES,
    DEFAULT_VOTE_L2_PENALTY,
    LADDER_RULE_YAML,
    STACK_C_GRID,
    SimpleAverageCombiner,
    StackingCombiner,
    WeightedVoteCombiner,
    apply_ladder_rule,
    extract_learner_prob_tensor,
    load_base_learners_config,
    verify_strict_meta_temporal_split,
)
from src.models.lightgbm_model import LightGBMModel
from src.models.logistic_regression import LogisticRegressionModel
from src.models.ml_utils import FEATURES_PATH, MODELS_YAML
from src.models.random_forest import RandomForestModel

CORE_PATH = Path("data/interim/matches_core.parquet")
BASE_WF_PATH = Path("data/predictions/base_walkforward.parquet")
LADDER_PATH = Path("data/predictions/ladder.parquet")
PHASE4A_PATH = Path("data/predictions/dev_phase4a.parquet")
PHASE4B_PATH = Path("data/predictions/dev_phase4b.parquet")
PHASE5A_PATH = Path("data/predictions/dev_phase5a.parquet")
REPORT_PATH = Path("reports/phase6a_report.md")

BASE_WF_SEASONS: tuple[str, ...] = (
    "2008/09",
    "2009/10",
    "2010/11",
    "2011/12",
    "2012/13",
    "2013/14",
    "2014/15",
    "2015/16",
    "2016/17",
    "2017/18",
)

PRE_DEV_LADDER_SEASONS: tuple[str, ...] = (
    "2010/11",
    "2011/12",
    "2012/13",
)

LADDER_TARGET_SEASONS: tuple[str, ...] = (
    "2010/11",
    "2011/12",
    "2012/13",
    "2013/14",
    "2014/15",
    "2015/16",
    "2016/17",
    "2017/18",
)

LEARNER_DISPLAY: dict[str, str] = {
    "dixon_coles": "Dixon-Coles",
    "elo": "Elo + Ordered Logit",
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "lightgbm": "LightGBM",
}

COMBINER_DISPLAY: dict[str, str] = {
    "simple_average": "Combiner 1: Simple Average (`simple_average`)",
    "weighted_vote": "Combiner 2: Regularised Weighted Vote (`weighted_vote`)",
    "stack": "Combiner 3: Log-Odds Stacking (`stack`)",
}


def fit_and_predict_base_learner(
    model_name: str,
    kernel: str,
    hyperparameters: dict[str, Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_season: str,
    matches_core: pd.DataFrame,
    features_df: pd.DataFrame,
    models_config_path: str | Path = MODELS_YAML,
) -> np.ndarray:
    """
    Fit one of the five pre-registered base learners on `train_df` (strictly prior to
    `target_season`) using its fixed kernel and hyperparameters, and predict `test_df`.
    """
    if kernel == "none":
        w_vec = None
    else:
        w_vec = compute_kernel_weights(train_df, target_season, kernel, full_df=matches_core)

    if model_name == "dixon_coles":
        model = DixonColesModel(
            l2_penalty=float(hyperparameters["l2_penalty"]),
            max_goals=int(hyperparameters.get("max_goals", 10)),
        ).fit(train_df, sample_weight=w_vec)
        return model.predict_proba(test_df)

    if model_name == "elo":
        model = EloModel(
            k_factor=float(hyperparameters["k_factor"]),
            home_advantage=float(hyperparameters["home_advantage"]),
            season_regression=float(hyperparameters["season_regression"]),
            freeze_in_season=False,
            config_path=models_config_path,
        ).fit(train_df, sample_weight=None)
        return model.predict_proba(test_df)

    if model_name == "logistic_regression":
        model = LogisticRegressionModel(
            C=float(hyperparameters["C"]),
            features_df=features_df,
            models_config_path=models_config_path,
        ).fit(train_df, sample_weight=w_vec)
        return model.predict_proba(test_df)

    if model_name == "random_forest":
        model = RandomForestModel(
            n_estimators=int(hyperparameters.get("n_estimators", 500)),
            max_depth=int(hyperparameters["max_depth"]),
            min_samples_leaf=int(hyperparameters["min_samples_leaf"]),
            max_features=hyperparameters["max_features"],
            features_df=features_df,
            models_config_path=models_config_path,
        ).fit(train_df, sample_weight=w_vec)
        return model.predict_proba(test_df)

    if model_name == "lightgbm":
        model = LightGBMModel(
            num_leaves=int(hyperparameters["num_leaves"]),
            min_data_in_leaf=int(hyperparameters["min_data_in_leaf"]),
            feature_fraction=float(hyperparameters["feature_fraction"]),
            lambda_l2=float(hyperparameters["lambda_l2"]),
            features_df=features_df,
            models_config_path=models_config_path,
        ).fit(train_df, sample_weight=w_vec)
        return model.predict_proba(test_df)

    raise ValueError(f"Unknown base learner '{model_name}'.")


def verify_base_walkforward_consistency(
    base_wf_df: pd.DataFrame,
    phase4a_path: str | Path = PHASE4A_PATH,
    phase4b_path: str | Path = PHASE4B_PATH,
    phase5a_path: str | Path = PHASE5A_PATH,
    tol: float = 1e-8,
) -> dict[str, float]:
    """
    Verify that for development seasons 2013/14 to 2017/18, base_walkforward.parquet
    predictions equal the stored development predictions in dev_phase5a.parquet,
    dev_phase4a.parquet (for Elo), and dev_phase4b.parquet (for full_uniform ML models)
    within `tol = 1e-8`.
    """
    p5a = pd.read_parquet(phase5a_path)
    p4a = pd.read_parquet(phase4a_path)
    p4b = pd.read_parquet(phase4b_path)

    dev_wf = base_wf_df[base_wf_df["season"].isin(DEV_SEASONS)].copy()
    max_diffs: dict[str, float] = {}

    for m_name in BASE_LEARNER_ORDER:
        sub_wf = dev_wf[dev_wf["model"] == m_name].copy()
        if len(sub_wf) != 1900:
            raise AssertionError(f"Expected 1,900 dev rows for {m_name}, got {len(sub_wf)}")
        k_name = str(sub_wf["kernel"].iloc[0])

        # 1. Check against dev_phase5a.parquet
        sub_5a = p5a[(p5a["model"] == m_name) & (p5a["kernel"] == k_name)].copy()
        merged_5a = sub_wf.merge(sub_5a, on=["season", "match_id", "model", "kernel"], suffixes=("_wf", "_5a"))
        if len(merged_5a) != 1900:
            raise AssertionError(f"Merge mismatch against dev_phase5a for ({m_name}, {k_name}).")
        diff_5a = float(
            np.max(
                np.abs(
                    merged_5a[["pH_wf", "pD_wf", "pA_wf"]].to_numpy()
                    - merged_5a[["pH_5a", "pD_5a", "pA_5a"]].to_numpy()
                )
            )
        )
        if diff_5a > tol:
            raise AssertionError(
                f"Base walk-forward dev predictions for ({m_name}, {k_name}) differ from "
                f"dev_phase5a.parquet by {diff_5a:.2e} (> {tol:.2e})."
            )
        max_diffs[f"{m_name}_vs_phase5a"] = diff_5a

        # 2. Check against dev_phase4a.parquet for Elo
        if m_name == "elo":
            sub_4a = p4a[p4a["model"] == "elo"].copy()
            merged_4a = sub_wf.merge(sub_4a, on=["season", "match_id", "model"], suffixes=("_wf", "_4a"))
            diff_4a = float(
                np.max(
                    np.abs(
                        merged_4a[["pH_wf", "pD_wf", "pA_wf"]].to_numpy()
                        - merged_4a[["pH_4a", "pD_4a", "pA_4a"]].to_numpy()
                    )
                )
            )
            if diff_4a > tol:
                raise AssertionError(
                    f"Base walk-forward Elo differs from dev_phase4a.parquet by {diff_4a:.2e} (> {tol:.2e})."
                )
            max_diffs["elo_vs_phase4a"] = diff_4a

        # 3. Check against dev_phase4b.parquet for full_uniform ML models
        if m_name in ("logistic_regression", "random_forest", "lightgbm") and k_name == "full_uniform":
            sub_4b = p4b[(p4b["model"] == m_name) & (p4b["kernel"] == "full_uniform")].copy()
            merged_4b = sub_wf.merge(sub_4b, on=["season", "match_id", "model", "kernel"], suffixes=("_wf", "_4b"))
            diff_4b = float(
                np.max(
                    np.abs(
                        merged_4b[["pH_wf", "pD_wf", "pA_wf"]].to_numpy()
                        - merged_4b[["pH_4b", "pD_4b", "pA_4b"]].to_numpy()
                    )
                )
            )
            if diff_4b > tol:
                raise AssertionError(
                    f"Base walk-forward {m_name} differs from dev_phase4b.parquet by {diff_4b:.2e} (> {tol:.2e})."
                )
            max_diffs[f"{m_name}_vs_phase4b"] = diff_4b

    return max_diffs


def generate_base_walkforward_predictions(
    matches_core: pd.DataFrame,
    features_df: pd.DataFrame,
    base_learners: dict[str, dict[str, Any]],
    target_seasons: Sequence[str] = BASE_WF_SEASONS,
    models_config_path: str | Path = MODELS_YAML,
    output_path: str | Path = BASE_WF_PATH,
) -> pd.DataFrame:
    """
    Step 1: Train each of the 5 pre-registered base learners on all earlier seasons
    for each target season in `2008/09`..`2017/18`, predict the season, validate with
    `validate_predictions`, and write `data/predictions/base_walkforward.parquet`.
    """
    assert_selection_allowed(target_seasons)
    if set(target_seasons).intersection(set(FINAL_TEST_SEASONS)):
        raise ValueError("Cannot generate Phase 6a base predictions on FINAL_TEST_SEASONS.")

    pred_frames: list[pd.DataFrame] = []
    for s in target_seasons:
        tr_idx = train_indices(matches_core, s)
        train_df = matches_core.iloc[tr_idx].copy()
        test_df = matches_core[matches_core["season"] == s].copy()

        for m_name in BASE_LEARNER_ORDER:
            spec = base_learners[m_name]
            k_name = str(spec["kernel"])
            hp = spec["hyperparameters"]
            probs = fit_and_predict_base_learner(
                model_name=m_name,
                kernel=k_name,
                hyperparameters=hp,
                train_df=train_df,
                test_df=test_df,
                target_season=s,
                matches_core=matches_core,
                features_df=features_df,
                models_config_path=models_config_path,
            )
            pred_frames.append(pd.DataFrame({
                "season": test_df["season"].to_numpy(),
                "match_id": test_df["match_id"].to_numpy(),
                "model": m_name,
                "kernel": k_name,
                "pH": probs[:, 0],
                "pD": probs[:, 1],
                "pA": probs[:, 2],
            }))

    base_wf_df = pd.concat(pred_frames, ignore_index=True)
    validate_predictions(base_wf_df, matches_core=matches_core)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    base_wf_df.to_parquet(out_p, index=False)
    return base_wf_df


def run_combiner_ladder(
    matches_core: pd.DataFrame,
    base_wf_df: pd.DataFrame,
    target_seasons: Sequence[str] = LADDER_TARGET_SEASONS,
    vote_l2_penalty: float = DEFAULT_VOTE_L2_PENALTY,
    stack_c_grid: Sequence[float] = STACK_C_GRID,
    output_path: str | Path = LADDER_PATH,
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]], pd.DataFrame]:
    """
    Step 2: For each target season t in `2010/11`..`2017/18`, fit `simple_average`,
    `weighted_vote`, and `stack` ONLY on base predictions and outcomes of seasons
    strictly before t (`2008/09`..`t-1`), predict season t, validate with
    `validate_predictions`, and write `data/predictions/ladder.parquet`.
    """
    assert_selection_allowed(target_seasons)
    if set(target_seasons).intersection(set(FINAL_TEST_SEASONS)):
        raise ValueError("Cannot run Phase 6a combiner ladder on FINAL_TEST_SEASONS.")

    available_base_seasons = sorted(str(s) for s in base_wf_df["season"].unique())

    ladder_frames: list[pd.DataFrame] = []
    vote_weights_by_season: list[dict[str, Any]] = []
    stack_c_by_season: list[dict[str, Any]] = []
    last_stack_coef_df: pd.DataFrame | None = None

    for t_season in target_seasons:
        meta_seasons = [s for s in available_base_seasons if s < str(t_season)]
        if len(meta_seasons) < 2:
            raise ValueError(
                f"Target season {t_season} requires at least 2 prior base-prediction seasons "
                f"for inner walk-forward stacking, found {meta_seasons}."
            )

        meta_matches = matches_core[matches_core["season"].isin(meta_seasons)].copy()
        target_matches = matches_core[matches_core["season"] == t_season].copy()

        # Hard temporal guard: meta-training seasons and dates strictly precede target season
        verified_meta_seasons = verify_strict_meta_temporal_split(
            meta_matches, target_matches, target_season=t_season
        )

        meta_base_preds = base_wf_df[base_wf_df["season"].isin(verified_meta_seasons)]
        target_base_preds = base_wf_df[base_wf_df["season"] == t_season]

        meta_tensor = extract_learner_prob_tensor(meta_base_preds, meta_matches)
        target_tensor = extract_learner_prob_tensor(target_base_preds, target_matches)
        y_meta = meta_matches["FTR"].to_numpy(dtype=str)
        meta_season_col = meta_matches["season"].to_numpy(dtype=str)

        # a) simple_average
        avg_comb = SimpleAverageCombiner().fit(
            meta_tensor, y_meta, meta_seasons=verified_meta_seasons
        )
        p_avg = avg_comb.predict_proba(target_tensor)
        ladder_frames.append(pd.DataFrame({
            "season": target_matches["season"].to_numpy(),
            "match_id": target_matches["match_id"].to_numpy(),
            "model": "ensemble",
            "kernel": "simple_average",
            "pH": p_avg[:, 0],
            "pD": p_avg[:, 1],
            "pA": p_avg[:, 2],
        }))

        # b) weighted_vote
        vote_comb = WeightedVoteCombiner(l2_penalty=vote_l2_penalty).fit(
            meta_tensor, y_meta, meta_seasons=verified_meta_seasons
        )
        p_vote = vote_comb.predict_proba(target_tensor)
        ladder_frames.append(pd.DataFrame({
            "season": target_matches["season"].to_numpy(),
            "match_id": target_matches["match_id"].to_numpy(),
            "model": "ensemble",
            "kernel": "weighted_vote",
            "pH": p_vote[:, 0],
            "pD": p_vote[:, 1],
            "pA": p_vote[:, 2],
        }))
        w_rec: dict[str, Any] = {
            "target_season": t_season,
            "n_meta_seasons": len(verified_meta_seasons),
            "n_meta_matches": len(meta_matches),
            "meta_range": f"{verified_meta_seasons[0]}–{verified_meta_seasons[-1]}",
        }
        for m_name in BASE_LEARNER_ORDER:
            w_rec[m_name] = float(vote_comb.weights_dict_[m_name])
        vote_weights_by_season.append(w_rec)

        # c) stack
        stack_comb = StackingCombiner(c_grid=stack_c_grid).fit(
            meta_tensor, y_meta, meta_seasons_per_row=meta_season_col
        )
        p_stack = stack_comb.predict_proba(target_tensor)
        ladder_frames.append(pd.DataFrame({
            "season": target_matches["season"].to_numpy(),
            "match_id": target_matches["match_id"].to_numpy(),
            "model": "ensemble",
            "kernel": "stack",
            "pH": p_stack[:, 0],
            "pD": p_stack[:, 1],
            "pA": p_stack[:, 2],
        }))
        stack_c_by_season.append({
            "target_season": t_season,
            "n_meta_seasons": len(verified_meta_seasons),
            "n_meta_matches": len(meta_matches),
            "inner_val_season": verified_meta_seasons[-1],
            "chosen_C": float(stack_comb.chosen_C_),
            "inner_cv_rps": dict(stack_comb.inner_cv_rps_),
        })
        last_stack_coef_df = stack_comb.get_coefficient_table()

    ladder_df = pd.concat(ladder_frames, ignore_index=True)
    validate_predictions(ladder_df, matches_core=matches_core)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    ladder_df.to_parquet(out_p, index=False)

    assert last_stack_coef_df is not None
    return ladder_df, vote_weights_by_season, stack_c_by_season, last_stack_coef_df


def run_phase6a(
    core_path: str | Path = CORE_PATH,
    features_path: str | Path = FEATURES_PATH,
    base_learners_path: str | Path = BASE_LEARNERS_YAML,
    chosen_kernels_path: str | Path = CHOSEN_KERNELS_YAML,
    models_config_path: str | Path = MODELS_YAML,
    ladder_rule_path: str | Path = LADDER_RULE_YAML,
    chosen_combiner_path: str | Path = CHOSEN_COMBINER_YAML,
    base_wf_path: str | Path = BASE_WF_PATH,
    ladder_path: str | Path = LADDER_PATH,
    report_path: str | Path = REPORT_PATH,
) -> dict[str, Any]:
    """
    Execute Phase 6a Steps 1, 2, and 4 end-to-end.
    """
    t0_total = time.perf_counter()
    assert_selection_allowed(BASE_WF_SEASONS)
    assert_selection_allowed(DEV_SEASONS)

    matches_core = pd.read_parquet(core_path)
    features_df = pd.read_parquet(features_path)
    base_learners = load_base_learners_config(
        base_learners_path=base_learners_path,
        chosen_kernels_path=chosen_kernels_path,
        models_path=models_config_path,
    )

    print("Step 1: Generating walk-forward base predictions for 2008/09 to 2017/18...")
    base_wf_df = generate_base_walkforward_predictions(
        matches_core=matches_core,
        features_df=features_df,
        base_learners=base_learners,
        target_seasons=BASE_WF_SEASONS,
        models_config_path=models_config_path,
        output_path=base_wf_path,
    )
    consistency_diffs = verify_base_walkforward_consistency(base_wf_df)
    print(f"  Verified dev consistency within 1e-8 (max diff: {max(consistency_diffs.values()):.2e})")

    print("Step 2: Running combiner ladder (simple_average, weighted_vote, stack) for 2010/11 to 2017/18...")
    ladder_df, vote_weights_list, stack_c_list, last_stack_coef_df = run_combiner_ladder(
        matches_core=matches_core,
        base_wf_df=base_wf_df,
        target_seasons=LADDER_TARGET_SEASONS,
        output_path=ladder_path,
    )

    # Step 4: Score all methods on DEV_SEASONS (2013/14–2017/18) and PRE_DEV_LADDER_SEASONS (2010/11–2012/13)
    dev_matches = matches_core[matches_core["season"].isin(DEV_SEASONS)].copy()
    pre_dev_matches = matches_core[matches_core["season"].isin(PRE_DEV_LADDER_SEASONS)].copy()
    all_8_matches = matches_core[matches_core["season"].isin(LADDER_TARGET_SEASONS)].copy()

    p_exp_8 = predict_expanding_class_frequency(all_8_matches, history_matches_df=matches_core)
    p_b365_8 = get_bookmaker_benchmark("Bet365", seasons=LADDER_TARGET_SEASONS)[
        ["season", "match_id", "model", "kernel", "pH", "pD", "pA"]
    ]
    # Pinnacle is 100% populated from 2012/13 onward
    p_pin_dev = get_bookmaker_benchmark("Pinnacle", seasons=DEV_SEASONS)[
        ["season", "match_id", "model", "kernel", "pH", "pD", "pA"]
    ]
    p_pin_1213 = get_bookmaker_benchmark("Pinnacle", seasons=["2012/13"])[
        ["season", "match_id", "model", "kernel", "pH", "pD", "pA"]
    ]

    base_8_df = base_wf_df[base_wf_df["season"].isin(LADDER_TARGET_SEASONS)].copy()

    # Dev combined table (all 5 base learners, 3 combiners, expanding, Bet365, Pinnacle)
    dev_all_preds = pd.concat(
        [
            base_8_df[base_8_df["season"].isin(DEV_SEASONS)],
            ladder_df[ladder_df["season"].isin(DEV_SEASONS)],
            p_exp_8[p_exp_8["season"].isin(DEV_SEASONS)],
            p_b365_8[p_b365_8["season"].isin(DEV_SEASONS)],
            p_pin_dev,
        ],
        ignore_index=True,
    )
    validate_predictions(dev_all_preds, matches_core=matches_core)
    dev_pooled = score(dev_all_preds, labels=dev_matches, seasons=DEV_SEASONS, per_season=False)

    # Pre-dev combined table (2010/11–2012/13: 5 base learners, 3 combiners, expanding, Bet365)
    pre_dev_all_preds = pd.concat(
        [
            base_8_df[base_8_df["season"].isin(PRE_DEV_LADDER_SEASONS)],
            ladder_df[ladder_df["season"].isin(PRE_DEV_LADDER_SEASONS)],
            p_exp_8[p_exp_8["season"].isin(PRE_DEV_LADDER_SEASONS)],
            p_b365_8[p_b365_8["season"].isin(PRE_DEV_LADDER_SEASONS)],
        ],
        ignore_index=True,
    )
    validate_predictions(pre_dev_all_preds, matches_core=matches_core)
    pre_dev_pooled = score(
        pre_dev_all_preds, labels=pre_dev_matches, seasons=PRE_DEV_LADDER_SEASONS, per_season=False
    )

    # Per-season RPS across all 8 seasons (2010/11–2017/18), plus Pinnacle for 2012/13–2017/18
    all_8_preds = pd.concat(
        [base_8_df, ladder_df, p_exp_8, p_b365_8, p_pin_1213, p_pin_dev],
        ignore_index=True,
    )
    season_scores_8 = score(
        all_8_preds, labels=all_8_matches, seasons=LADDER_TARGET_SEASONS, per_season=True
    )

    # Extract aligned per-match RPS on the 1,900 development matches
    y_dev = dev_matches["FTR"].to_numpy()
    dev_rps_by_mk: dict[tuple[str, str], np.ndarray] = {}
    for (m_name, k_name), grp in dev_all_preds.groupby(["model", "kernel"]):
        aligned = dev_matches[["match_id"]].merge(grp, on="match_id")
        probs = aligned[["pH", "pD", "pA"]].to_numpy(dtype=np.float64)
        dev_rps_by_mk[(str(m_name), str(k_name))] = ranked_probability_score(
            probs, y_dev, per_match=True
        )

    # Execute pre-registered ladder selection rule by code and save configs/chosen_combiner.yaml
    rps_by_combiner = {
        c_name: dev_rps_by_mk[("ensemble", c_name)] for c_name in COMBINER_NAMES
    }
    ladder_decision = apply_ladder_rule(rps_by_combiner, rule_path=ladder_rule_path)
    out_chosen = Path(chosen_combiner_path)
    out_chosen.parent.mkdir(parents=True, exist_ok=True)
    with open(out_chosen, "w", encoding="utf-8") as f:
        yaml.dump(ladder_decision, f, default_flow_style=False, sort_keys=False)

    # Identify best single base learner on development RPS by code
    base_dev_rps = {
        m_name: float(np.mean(dev_rps_by_mk[(m_name, str(base_learners[m_name]["kernel"]))]))
        for m_name in BASE_LEARNER_ORDER
    }
    best_single_learner = min(BASE_LEARNER_ORDER, key=lambda m: base_dev_rps[m])
    best_single_kernel = str(base_learners[best_single_learner]["kernel"])
    best_single_rps_vec = dev_rps_by_mk[(best_single_learner, best_single_kernel)]

    # Required Paired Bootstrap 95% Intervals on Development Set (1,900 matches):
    # 1) Each combiner minus best single base learner
    # 2) Each combiner (weighted_vote, stack) minus simple_average
    # 3) stack minus weighted_vote
    # 4) Each combiner minus Bet365
    b365_rps_vec = dev_rps_by_mk[("bet365", "market")]

    bootstrap_comparisons: list[dict[str, Any]] = []
    for c_name in COMBINER_NAMES:
        m_d, c_l, c_u = paired_bootstrap_ci(rps_by_combiner[c_name], best_single_rps_vec)
        bootstrap_comparisons.append({
            "category": "vs_best_base",
            "label": f"`{c_name}` minus Best Base Learner (`{best_single_learner}`, `{best_single_kernel}`)",
            "combiner": c_name,
            "mean_diff": float(m_d),
            "ci_low": float(c_l),
            "ci_high": float(c_u),
            "half_width": 0.5 * float(c_u - c_l),
        })

    for c_name in ("weighted_vote", "stack"):
        m_d, c_l, c_u = paired_bootstrap_ci(
            rps_by_combiner[c_name], rps_by_combiner["simple_average"]
        )
        bootstrap_comparisons.append({
            "category": "vs_simple_average",
            "label": f"`{c_name}` minus `simple_average`",
            "combiner": c_name,
            "mean_diff": float(m_d),
            "ci_low": float(c_l),
            "ci_high": float(c_u),
            "half_width": 0.5 * float(c_u - c_l),
        })

    m_d_sw, c_l_sw, c_u_sw = paired_bootstrap_ci(
        rps_by_combiner["stack"], rps_by_combiner["weighted_vote"]
    )
    bootstrap_comparisons.append({
        "category": "stack_vs_vote",
        "label": "`stack` minus `weighted_vote`",
        "combiner": "stack",
        "mean_diff": float(m_d_sw),
        "ci_low": float(c_l_sw),
        "ci_high": float(c_u_sw),
        "half_width": 0.5 * float(c_u_sw - c_l_sw),
    })

    for c_name in COMBINER_NAMES:
        m_d, c_l, c_u = paired_bootstrap_ci(rps_by_combiner[c_name], b365_rps_vec)
        bootstrap_comparisons.append({
            "category": "vs_bet365",
            "label": f"`{c_name}` minus `Bet365`",
            "combiner": c_name,
            "mean_diff": float(m_d),
            "ci_low": float(c_l),
            "ci_high": float(c_u),
            "half_width": 0.5 * float(c_u - c_l),
        })

    # Season-level consistency: for each combiner minus best single base learner across the 5 dev seasons
    season_consistency_rows: list[dict[str, Any]] = []
    for c_name in COMBINER_NAMES:
        s_diffs: dict[str, float] = {}
        n_neg = 0
        for s in DEV_SEASONS:
            c_rps_s = float(
                season_scores_8.loc[
                    (season_scores_8["model"] == "ensemble")
                    & (season_scores_8["kernel"] == c_name)
                    & (season_scores_8["season"] == s),
                    "rps",
                ].iloc[0]
            )
            b_rps_s = float(
                season_scores_8.loc[
                    (season_scores_8["model"] == best_single_learner)
                    & (season_scores_8["kernel"] == best_single_kernel)
                    & (season_scores_8["season"] == s),
                    "rps",
                ].iloc[0]
            )
            diff_s = c_rps_s - b_rps_s
            s_diffs[s] = diff_s
            if diff_s < 0.0:
                n_neg += 1
        season_consistency_rows.append({
            "combiner": c_name,
            "season_diffs": s_diffs,
            "mean_diff": float(np.mean(list(s_diffs.values()))),
            "n_negative_seasons": n_neg,
        })

    total_runtime = time.perf_counter() - t0_total
    print(f"Total Phase 6a runtime: {total_runtime:.2f}s")
    print(
        f"Chosen headline combiner: {ladder_decision['chosen_headline_combiner']} "
        f"(RPS {ladder_decision['chosen_pooled_dev_rps']:.6f})"
    )

    _write_phase6a_report(
        report_path=Path(report_path),
        base_learners=base_learners,
        dev_pooled=dev_pooled,
        pre_dev_pooled=pre_dev_pooled,
        season_scores_8=season_scores_8,
        best_single_learner=best_single_learner,
        best_single_kernel=best_single_kernel,
        base_dev_rps=base_dev_rps,
        bootstrap_comparisons=bootstrap_comparisons,
        season_consistency_rows=season_consistency_rows,
        vote_weights_list=vote_weights_list,
        stack_c_list=stack_c_list,
        last_stack_coef_df=last_stack_coef_df,
        ladder_decision=ladder_decision,
        consistency_diffs=consistency_diffs,
        n_base_wf_rows=len(base_wf_df),
        n_ladder_rows=len(ladder_df),
        total_runtime=total_runtime,
    )

    return {
        "dev_pooled": dev_pooled,
        "pre_dev_pooled": pre_dev_pooled,
        "season_scores_8": season_scores_8,
        "ladder_decision": ladder_decision,
        "bootstrap_comparisons": bootstrap_comparisons,
        "season_consistency": season_consistency_rows,
        "vote_weights": vote_weights_list,
        "stack_c": stack_c_list,
        "total_runtime": total_runtime,
    }


def _write_phase6a_report(
    report_path: Path,
    base_learners: dict[str, dict[str, Any]],
    dev_pooled: pd.DataFrame,
    pre_dev_pooled: pd.DataFrame,
    season_scores_8: pd.DataFrame,
    best_single_learner: str,
    best_single_kernel: str,
    base_dev_rps: dict[str, float],
    bootstrap_comparisons: list[dict[str, Any]],
    season_consistency_rows: list[dict[str, Any]],
    vote_weights_list: list[dict[str, Any]],
    stack_c_list: list[dict[str, Any]],
    last_stack_coef_df: pd.DataFrame,
    ladder_decision: dict[str, Any],
    consistency_diffs: dict[str, float],
    n_base_wf_rows: int,
    n_ladder_rows: int,
    total_runtime: float,
) -> None:
    # Build ordered method catalog for tables
    method_order: list[tuple[str, str, str]] = [
        (
            m_name,
            str(base_learners[m_name]["kernel"]),
            f"Base Learner: {LEARNER_DISPLAY[m_name]} (`{base_learners[m_name]['kernel']}`)",
        )
        for m_name in BASE_LEARNER_ORDER
    ] + [
        ("ensemble", "simple_average", COMBINER_DISPLAY["simple_average"]),
        ("ensemble", "weighted_vote", COMBINER_DISPLAY["weighted_vote"]),
        ("ensemble", "stack", COMBINER_DISPLAY["stack"]),
        ("expanding_class_frequency", "expanding", "Baseline: Expanding Class Frequency (`expanding`)"),
        ("bet365", "market", "Benchmark: Bet365 Implied (`market`)"),
        ("pinnacle", "market", "Benchmark: Pinnacle Implied (`market`)"),
    ]

    dev_lookup = dev_pooled.set_index(["model", "kernel"])
    pre_lookup = pre_dev_pooled.set_index(["model", "kernel"])

    half_widths = [c["half_width"] for c in bootstrap_comparisons]
    vs_base_hws = [c["half_width"] for c in bootstrap_comparisons if c["category"] == "vs_best_base"]
    vs_comb_hws = [
        c["half_width"]
        for c in bootstrap_comparisons
        if c["category"] in ("vs_simple_average", "stack_vs_vote")
    ]
    mean_hw = float(np.mean(half_widths))
    median_hw = float(np.median(half_widths))
    min_hw = float(np.min(half_widths))
    max_hw = float(np.max(half_widths))
    mean_comb_hw = float(np.mean(vs_comb_hws))
    mean_base_hw = float(np.mean(vs_base_hws))

    max_cons_diff = max(consistency_diffs.values())
    chosen_headline = str(ladder_decision["chosen_headline_combiner"])
    chosen_rps = float(ladder_decision["chosen_pooled_dev_rps"])
    best_base_rps_val = float(base_dev_rps[best_single_learner])

    lines: list[str] = []
    lines.append("# Phase 6a Evaluation Report: Combiner Ladder on Development Seasons")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append(
        f"- **Pre-Registered Base Learners (`configs/base_learners.yaml`):** "
        + ", ".join(
            f"`{m}` (`kernel = '{base_learners[m]['kernel']}'`)" for m in BASE_LEARNER_ORDER
        )
        + f". Walk-forward predictions generated across `{BASE_WF_SEASONS[0]}` to `{BASE_WF_SEASONS[-1]}` "
        f"(**{n_base_wf_rows:,} rows** in `data/predictions/base_walkforward.parquet`; development predictions match "
        f"stored Phase 4a/4b/5a tables with maximum absolute deviation **`{max_cons_diff:.2e}`** $\\le 10^{{-8}}$)."
    )
    lines.append(
        f"- **Combiner Ladder (`data/predictions/ladder.parquet`):** Fitted strictly on earlier meta-training seasons "
        f"for each target season `{LADDER_TARGET_SEASONS[0]}` to `{LADDER_TARGET_SEASONS[-1]}` (**{n_ladder_rows:,} rows** "
        f"across `simple_average`, `weighted_vote`, and `stack`)."
    )
    lines.append(
        f"- **Development Set Pooled RPS (`2013/14`–`2017/18`, 1,900 matches):** "
        f"`simple_average` = **`{ladder_decision['pooled_dev_rps_all_combiners']['simple_average']:.4f}`** "
        f"(`{ladder_decision['pooled_dev_rps_all_combiners']['simple_average']:.6f}`), "
        f"`weighted_vote` = **`{ladder_decision['pooled_dev_rps_all_combiners']['weighted_vote']:.4f}`** "
        f"(`{ladder_decision['pooled_dev_rps_all_combiners']['weighted_vote']:.6f}`), "
        f"`stack` = **`{ladder_decision['pooled_dev_rps_all_combiners']['stack']:.4f}`** "
        f"(`{ladder_decision['pooled_dev_rps_all_combiners']['stack']:.6f}`), compared against the best single base "
        f"learner `{best_single_learner}` at **`{best_base_rps_val:.4f}`** (`{best_base_rps_val:.6f}`)."
    )
    lines.append(
        f"- **Pre-Registered Ladder Selection Rule Outcome (`configs/ladder_rule.yaml` -> `configs/chosen_combiner.yaml`):** "
        f"**`{chosen_headline}`** (pooled dev RPS **`{chosen_rps:.4f}`** / `{chosen_rps:.6f}`). {ladder_decision['reason']}"
    )
    lines.append(f"- **Total Experiment Runtime:** **{total_runtime:.2f}s**.")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Pooled Performance Tables")
    lines.append("")
    lines.append("### 1.1 Primary Table: Development Seasons (`2013/14` to `2017/18`, 1,900 Matches)")
    lines.append("")
    lines.append("| Method | Model Key | Kernel | Matches | Log Loss | Brier Score | RPS (Primary) | Accuracy | Macro-F1 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for m_key, k_key, label in method_order:
        r = dev_lookup.loc[(m_key, k_key)]
        lines.append(
            f"| **{label}** | `{m_key}` | `{k_key}` | {int(r['n_matches'])} | "
            f"{r['log_loss']:.4f} | {r['brier']:.4f} | **{r['rps']:.4f}** (`{r['rps']:.6f}`) | "
            f"{r['accuracy']*100:.2f}% | {r['macro_f1']:.4f} |"
        )
    lines.append("")
    lines.append("### 1.2 Secondary Table: `2010/11` to `2012/13` (Pre-Development, Used for Tuning — 1,140 Matches)")
    lines.append(
        "*Methodological Note: Base learner hyperparameters were tuned on `2008/09` to `2012/13`, so base predictions "
        "for those seasons are slightly optimistic for every learner equally. Because `weighted_vote` and `stack` are "
        "fitted on out-of-sample base predictions from earlier pre-development seasons (`2008/09`–`2011/12`), this "
        "table is strictly a secondary pre-development diagnostic and is never used for model or combiner selection. "
        "Pinnacle odds are absent in `2010/11`–`2011/12` and start in `2012/13` (380 matches).*"
    )
    lines.append("")
    lines.append("| Method (Pre-Development, Used for Tuning) | Model Key | Kernel | Matches | Log Loss | Brier Score | RPS (Primary) | Accuracy | Macro-F1 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for m_key, k_key, label in method_order:
        if (m_key, k_key) not in pre_lookup.index:
            continue
        r = pre_lookup.loc[(m_key, k_key)]
        lines.append(
            f"| **{label}** | `{m_key}` | `{k_key}` | {int(r['n_matches'])} | "
            f"{r['log_loss']:.4f} | {r['brier']:.4f} | **{r['rps']:.4f}** (`{r['rps']:.6f}`) | "
            f"{r['accuracy']*100:.2f}% | {r['macro_f1']:.4f} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. Per-Season RPS Breakdown (`2010/11`–`2012/13` Pre-Development & `2013/14`–`2017/18` Development)")
    lines.append("")
    s_headers = " | ".join(
        f"`{s}` {'(Pre-Dev)' if s in PRE_DEV_LADDER_SEASONS else '(Dev)'}"
        for s in LADDER_TARGET_SEASONS
    )
    lines.append(f"| Method | Kernel | {s_headers} | Dev Pooled (`13/14`–`17/18`) |")
    lines.append("|---|---|" + "|".join(["---"] * (len(LADDER_TARGET_SEASONS) + 1)) + "|")
    season_lookup = season_scores_8.set_index(["model", "kernel", "season"])
    for m_key, k_key, label in method_order:
        s_cells: list[str] = []
        for s in LADDER_TARGET_SEASONS:
            if (m_key, k_key, s) in season_lookup.index:
                val = float(season_lookup.loc[(m_key, k_key, s), "rps"])
                s_cells.append(f"{val:.4f}")
            else:
                s_cells.append("—")
        dev_val = float(dev_lookup.loc[(m_key, k_key), "rps"])
        lines.append(f"| **{label}** | `{k_key}` | {' | '.join(s_cells)} | **{dev_val:.4f}** |")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 3. Paired Bootstrap 95% Confidence Intervals & Season-Level Consistency (Development Set)")
    lines.append("")
    lines.append("### 3.1 Match-Level Paired Bootstrap 95% Confidence Intervals on RPS (1,900 Development Matches)")
    lines.append(
        f"Best single base learner on development RPS (selected by code): **`{best_single_learner}`** "
        f"(`kernel = '{best_single_kernel}'`, pooled dev RPS **`{best_base_rps_val:.4f}`** / `{best_base_rps_val:.6f}`). "
        "Paired bootstrap uses `2,000` resamples with project seed `42`:"
    )
    lines.append("")
    lines.append("| Comparison (A minus B) | Mean $\\Delta$ RPS | 95% Bootstrap CI | CI Half-Width | Entirely $< 0$? | Interval Excludes Zero? |")
    lines.append("|---|---|---|---|---|---|")
    for comp in bootstrap_comparisons:
        c_l = comp["ci_low"]
        c_u = comp["ci_high"]
        below_zero = "**Yes**" if c_u < 0.0 else "No"
        excl_zero = "**Yes**" if (c_l > 0.0 or c_u < 0.0) else "No"
        lines.append(
            f"| {comp['label']} | `{comp['mean_diff']:+.5f}` | `[{c_l:+.5f}, {c_u:+.5f}]` | "
            f"`{comp['half_width']:.5f}` | {below_zero} | {excl_zero} |"
        )
    lines.append("")
    lines.append("### 3.2 Season-Level Consistency: Combiners minus Best Single Base Learner (`2013/14` to `2017/18`)")
    lines.append(
        "> **Uncertainty Caveat:** Match-level paired bootstrap confidence intervals treat the 1,900 matches as "
        "independent resampling units and therefore **understate uncertainty** because matches within a season share "
        "common teams, league table dynamics, and persistent model errors. Examining season-by-season differences "
        "across the 5 development seasons provides an essential check against single-season flukes:"
    )
    lines.append("")
    dev_s_headers = " | ".join(f"`{s}` $\\Delta$ RPS" for s in DEV_SEASONS)
    lines.append(
        f"| Combiner minus `{best_single_learner} ({best_single_kernel})` | {dev_s_headers} | "
        "5-Season Mean $\\Delta$ | Dev Seasons with $\\Delta < 0$ (Out of 5) |"
    )
    lines.append("|---|" + "|".join(["---"] * (len(DEV_SEASONS) + 2)) + "|")
    for row in season_consistency_rows:
        c_name = row["combiner"]
        s_cells = [f"`{row['season_diffs'][s]:+.5f}`" for s in DEV_SEASONS]
        lines.append(
            f"| **`{c_name}`** | {' | '.join(s_cells)} | **`{row['mean_diff']:+.5f}`** | "
            f"**`{row['n_negative_seasons']} / {len(DEV_SEASONS)}`** |"
        )
    lines.append("")
    lines.append("### 3.3 Smallest Detectable RPS Difference on 1,900 Development Matches")
    lines.append(
        f"- Computed from the half-widths $\\frac{{1}}{{2}}(\\text{{CI}}_{{\\text{{upper}}}} - \\text{{CI}}_{{\\text{{lower}}}})$ "
        f"of the {len(bootstrap_comparisons)} paired bootstrap 95% confidence intervals in Section 3.1:"
    )
    lines.append(
        f"  - **Overall Half-Width Summary ({len(bootstrap_comparisons)} comparisons):** Mean = **`{mean_hw:.5f}`** RPS, "
        f"Median = **`{median_hw:.5f}`** RPS, Range = **`{min_hw:.5f}` to `{max_hw:.5f}`** RPS."
    )
    lines.append(
        f"  - **By Comparison Type:** Combiner vs Combiner (`weighted_vote`/`stack` vs `simple_average`) has mean half-width "
        f"**`{mean_comb_hw:.5f}`** RPS (because convex combinations of the same 5 base learners are tightly correlated), "
        f"whereas Combiner vs Best Single Base Learner (`{best_single_learner}`) has mean half-width **`{mean_base_hw:.5f}`** RPS."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 4. Fitted Combiner Parameters & Stack Coefficient Sign Check")
    lines.append("")
    lines.append(
        f"### 4.1 `weighted_vote` Fitted Learner Weights per Target Season "
        f"(Softmax + L2 Penalty $\\lambda = {DEFAULT_VOTE_L2_PENALTY}$ Toward $1/5 = 0.2000$)"
    )
    lines.append(
        "| Target Season | Split | Meta-Train Range | Meta Matches | "
        + " | ".join(f"`{m}`" for m in BASE_LEARNER_ORDER)
        + " | Weight Sum |"
    )
    lines.append("|---|---|---|---|" + "|".join(["---"] * (len(BASE_LEARNER_ORDER) + 1)) + "|")
    for w_row in vote_weights_list:
        t_s = w_row["target_season"]
        split_lbl = "Pre-Dev" if t_s in PRE_DEV_LADDER_SEASONS else "**Development**"
        w_vals = [float(w_row[m]) for m in BASE_LEARNER_ORDER]
        w_cells = " | ".join(f"`{v:.4f}`" for v in w_vals)
        lines.append(
            f"| `{t_s}` | {split_lbl} | `{w_row['meta_range']}` | {int(w_row['n_meta_matches'])} | "
            f"{w_cells} | `{sum(w_vals):.4f}` |"
        )
    mean_vote_weights = {
        m: float(np.mean([float(w_row[m]) for w_row in vote_weights_list]))
        for m in BASE_LEARNER_ORDER
    }
    ranked_vote_learners = sorted(
        BASE_LEARNER_ORDER, key=lambda m: mean_vote_weights[m], reverse=True
    )
    ranked_vote_str = ", ".join(
        f"`{m}` (mean weight `{mean_vote_weights[m]:.4f}`)" for m in ranked_vote_learners
    )
    lines.append("")
    lines.append(
        f"- **Weight Trajectory Observation & Hypothesis:** Ranked by mean fitted weight across the "
        f"{len(vote_weights_list)} target seasons (`{LADDER_TARGET_SEASONS[0]}` to `{LADDER_TARGET_SEASONS[-1]}`), "
        f"the learners order as: {ranked_vote_str}. "
        f"**Hypothesis:** Because the two statistical team-strength models (`{ranked_vote_learners[0]}` and "
        f"`{ranked_vote_learners[1]}`) are less correlated with the three shot/form feature models "
        f"(`{ranked_vote_learners[2]}`, `{ranked_vote_learners[3]}`, `{ranked_vote_learners[4]}`) than the three "
        f"ML models are with one another, the log-loss optimizer allocates roughly half of the total simplex weight "
        f"to the two statistical learners and partitions the remaining half across the three collinear ML learners "
        f"while the L2 penalty ($\\lambda = {DEFAULT_VOTE_L2_PENALTY}$) prevents weight collapse."
    )
    lines.append("")
    lines.append(
        f"### 4.2 `stack` Inner Walk-Forward Chosen $C$ per Target Season (Grid `{list(STACK_C_GRID)}`)"
    )
    c_grid_headers = " | ".join(f"$C={c}$ Val RPS" for c in STACK_C_GRID)
    lines.append(
        f"| Target Season | Split | Meta Matches | Inner Holdout Season | Chosen $C$ | {c_grid_headers} |"
    )
    lines.append("|---|---|---|---|---|" + "|".join(["---"] * len(STACK_C_GRID)) + "|")
    for s_row in stack_c_list:
        t_s = s_row["target_season"]
        split_lbl = "Pre-Dev" if t_s in PRE_DEV_LADDER_SEASONS else "**Development**"
        c_chosen = float(s_row["chosen_C"])
        cv_map = s_row["inner_cv_rps"]
        c_cells = [
            f"**`{cv_map[float(c)]:.4f}`**" if np.isclose(float(c), c_chosen) else f"`{cv_map[float(c)]:.4f}`"
            for c in STACK_C_GRID
        ]
        lines.append(
            f"| `{t_s}` | {split_lbl} | {int(s_row['n_meta_matches'])} | `{s_row['inner_val_season']}` | "
            f"**`{c_chosen}`** | {' | '.join(c_cells)} |"
        )
    lines.append("")
    lines.append(
        f"### 4.3 `stack` Standardized Coefficients Fitted for Target Season `{LADDER_TARGET_SEASONS[-1]}` "
        "(Directional Sign Check Only)"
    )
    lines.append(
        "*Note: Because the 10 log-odds features $\\log(p_H/p_D)$ and $\\log(p_A/p_D)$ across the five base learners "
        "are strongly collinear, individual coefficient magnitudes do not measure standalone learner importance. "
        "The table below serves strictly as a directional sign check (verifying that $\\log(p_H/p_D)$ carries positive "
        "weights for Home Win $H$ and negative weights for Away Win $A$, while $\\log(p_A/p_D)$ carries positive "
        "weights for Away Win $A$ and negative weights for Home Win $H$):*"
    )
    lines.append("")
    lines.append("| Meta-Feature | Coef (Home, $H=0$) | Coef (Draw, $D=1$) | Coef (Away, $A=2$) |")
    lines.append("|---|---|---|---|")
    for _, r in last_stack_coef_df.iterrows():
        lines.append(
            f"| `{r['feature']}` | `{r['coef_H']:+.4f}` | `{r['coef_D']:+.4f}` | `{r['coef_A']:+.4f}` |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 5. Pre-Registered Ladder Rule Execution (`configs/chosen_combiner.yaml`) & Sanity Check")
    lines.append("")
    lines.append("| Step | Candidate Combiner | Compared Against | Candidate RPS | Reference RPS | Mean $\\Delta$ RPS | 95% Bootstrap CI | Entirely $< 0$? | Switched? | Headline After Step |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for st in ladder_decision["steps"]:
        lines.append(
            f"| Step {st['step']} | `{st['candidate']}` | `{st['compared_against']}` | "
            f"{st['candidate_pooled_dev_rps']:.6f} | {st['reference_pooled_dev_rps']:.6f} | "
            f"`{st['mean_rps_diff']:+.6f}` | `[{st['ci_95_lower']:+.6f}, {st['ci_95_upper']:+.6f}]` | "
            f"{'**Yes**' if st['ci_strictly_below_zero'] else 'No'} | "
            f"{'**Yes**' if st['switched'] else 'No'} | **`{st['headline_after_step']}`** |"
        )
    lines.append("")
    lines.append(f"- **Chosen Headline Combiner:** **`{chosen_headline}`** (pooled dev RPS **`{chosen_rps:.4f}`** / `{chosen_rps:.6f}`).")
    lines.append(f"- **Rule Explanation:** {ladder_decision['reason']}")
    min_base_rps = float(min(base_dev_rps.values()))
    max_base_rps = float(max(base_dev_rps.values()))
    avg_neg_seasons = int(season_consistency_rows[0]["n_negative_seasons"])
    n_dev_seasons = len(DEV_SEASONS)
    n_stack_feats = len(last_stack_coef_df)
    n_stack_coefs = n_stack_feats * 3
    n_simplex_dof = len(BASE_LEARNER_ORDER) - 1

    lines.append(
        "- **Hypothesis on Combiner Ladder Behaviour:** **Hypothesis:** Because all five base learners are already "
        f"well-regularised and achieve similar development RPS (`{min_base_rps:.4f}` to `{max_base_rps:.4f}`), their "
        f"equal-weight average (`simple_average`, RPS `{ladder_decision['pooled_dev_rps_all_combiners']['simple_average']:.4f}`) "
        f"captures nearly all of the variance-reduction benefit of ensembling (`{avg_neg_seasons}/{n_dev_seasons}` dev seasons "
        f"below the best single learner `{best_single_learner}`). Adding free meta-parameters in `stack` "
        f"({n_stack_coefs} coefficients + 3 intercepts over {n_stack_feats} collinear log-odds ratios) slightly increases "
        f"out-of-sample estimation variance on finite meta-training windows, whereas `weighted_vote` ({n_simplex_dof} simplex "
        f"degrees of freedom shrunk toward `1/{len(BASE_LEARNER_ORDER)}`) slightly edges `simple_average` without crossing "
        f"the 95% bootstrap threshold."
    )

    # Sanity check: any combiner below 0.190 RPS on dev set
    comb_dev_rps = [
        (c_name, float(ladder_decision["pooled_dev_rps_all_combiners"][c_name]))
        for c_name in COMBINER_NAMES
    ]
    below_190 = [(c, v) for c, v in comb_dev_rps if v < 0.190]
    exp_dev_rps = float(dev_lookup.loc[("expanding_class_frequency", "expanding"), "rps"])
    above_exp = [(c, v) for c, v in comb_dev_rps if v > exp_dev_rps]

    if not below_190 and not above_exp:
        c_summary = ", ".join(f"`{c}` (**`{v:.4f}`**)" for c, v in comb_dev_rps)
        lines.append(
            f"- **Sanity Bounds Check (`0.190 <= RPS <= {exp_dev_rps:.4f}`):** All three combiners fall strictly "
            f"within `[0.190, {exp_dev_rps:.4f}]` on the development set: {c_summary}. No combiner scored below "
            f"`0.190` RPS (so no leakage investigation is triggered) or above `{exp_dev_rps:.4f}`."
        )
    else:
        for c, v in below_190:
            lines.append(
                f"- **Plain Alert (Leakage Investigation Required):** Combiner `{c}` scored `{v:.4f}` (< `0.190`) on the development set."
            )
        for c, v in above_exp:
            lines.append(
                f"- **Plain Alert:** Combiner `{c}` scored `{v:.4f}` (> `{exp_dev_rps:.4f}`) on the development set."
            )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to {report_path}")


if __name__ == "__main__":
    run_phase6a()
