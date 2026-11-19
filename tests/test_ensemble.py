"""
Unit and consistency tests for Phase 6a ensemble combiners and walk-forward base predictions
(tests/test_ensemble.py).

Verifies:
1. Base walk-forward predictions on 2013/14 to 2017/18 equal the stored development predictions
   (dev_phase4a, dev_phase4b, dev_phase5a) within 1e-8, and all saved prediction tables pass
   validate_predictions.
2. All combiners (simple_average, weighted_vote, stack) return valid probabilities (shape (n, 3),
   no NaN, rows sum to 1 within 1e-6, values in [0, 1]).
3. Perturbing the outcomes of the target season (FTHG, FTAG, FTR) does not change any combiner's
   predictions for that season.
4. Meta-training seasons are always strictly earlier than the target season (temporal guard
   rejects any meta-training row with season >= target_season or Date >= target kickoff Date).
5. simple_average equals the manual mean; weighted_vote weights are non-negative and sum to 1;
   with a huge L2 penalty the vote weights approach 1/5.
6. Class-order test for the stack: on synthetic data where one base model is always right,
   the stack predicts the right class with the highest probability for H, D, and A.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.walkforward import validate_predictions
from src.experiments.run_phase6a import (
    BASE_WF_PATH,
    CORE_PATH,
    LADDER_PATH,
    LADDER_TARGET_SEASONS,
    verify_base_walkforward_consistency,
)
from src.models.ensemble import (
    BASE_LEARNER_ORDER,
    SimpleAverageCombiner,
    StackingCombiner,
    WeightedVoteCombiner,
    apply_ladder_rule,
    extract_learner_prob_tensor,
    verify_strict_meta_temporal_split,
)


def _make_synthetic_prob_tensor(n_matches: int, n_learners: int = 5, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.dirichlet(alpha=[2.0, 1.5, 1.8], size=(n_matches, n_learners))
    return raw.astype(np.float64)


def test_base_walkforward_dev_consistency_and_ladder_table_validity() -> None:
    """
    For 2013/14 to 2017/18, base_walkforward.parquet predictions equal the stored
    development predictions (dev_phase4a, dev_phase4b, dev_phase5a) within 1e-8,
    and both base_walkforward.parquet and ladder.parquet pass validate_predictions.
    """
    matches_core = pd.read_parquet(CORE_PATH)
    base_wf_df = pd.read_parquet(BASE_WF_PATH)
    ladder_df = pd.read_parquet(LADDER_PATH)

    validate_predictions(base_wf_df, matches_core=matches_core)
    validate_predictions(ladder_df, matches_core=matches_core)

    max_diffs = verify_base_walkforward_consistency(base_wf_df, tol=1e-8)
    for key, diff_val in max_diffs.items():
        assert diff_val <= 1e-8, f"Consistency check {key} exceeded 1e-8: {diff_val:.2e}"


def test_all_combiners_return_valid_probabilities() -> None:
    """
    All three combiners (simple_average, weighted_vote, stack) return valid probabilities:
    shape (n, 3), no NaN or Inf, probabilities in [0, 1], and rows sum to 1 within 1e-6.
    """
    rng = np.random.default_rng(42)
    meta_tensor = _make_synthetic_prob_tensor(160, n_learners=5, seed=42)
    test_tensor = _make_synthetic_prob_tensor(45, n_learners=5, seed=99)
    y_meta = rng.choice(["H", "D", "A"], size=160, p=[0.45, 0.25, 0.30])
    meta_seasons = np.array(["2008/09"] * 80 + ["2009/10"] * 80)

    combiners = [
        SimpleAverageCombiner().fit(meta_tensor, y_meta, meta_seasons=meta_seasons),
        WeightedVoteCombiner().fit(meta_tensor, y_meta, meta_seasons=meta_seasons),
        StackingCombiner().fit(meta_tensor, y_meta, meta_seasons_per_row=meta_seasons),
    ]

    for comb in combiners:
        probs = comb.predict_proba(test_tensor)
        assert probs.shape == (45, 3)
        assert not np.isnan(probs).any()
        assert not np.isinf(probs).any()
        assert np.all((probs >= 0.0) & (probs <= 1.0))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6, rtol=0.0)


def test_target_season_outcome_perturbation_invariance() -> None:
    """
    Perturbing the outcomes of the target season (FTHG, FTAG, FTR) does not change
    any combiner's predictions for that season.
    """
    matches_core = pd.read_parquet(CORE_PATH)
    base_wf_df = pd.read_parquet(BASE_WF_PATH)

    target_season = "2013/14"
    meta_seasons = ["2008/09", "2009/10", "2010/11", "2011/12", "2012/13"]

    meta_matches = matches_core[matches_core["season"].isin(meta_seasons)].copy()
    target_clean = matches_core[matches_core["season"] == target_season].copy()

    # Perturb FTHG, FTAG, FTR on all rows of the target season
    target_perturbed = target_clean.copy()
    ftr_flip = {"H": "A", "A": "D", "D": "H"}
    target_perturbed["FTHG"] = target_perturbed["FTAG"].to_numpy() + 4
    target_perturbed["FTAG"] = 0
    target_perturbed["FTR"] = target_perturbed["FTR"].map(ftr_flip).to_numpy()

    meta_preds = base_wf_df[base_wf_df["season"].isin(meta_seasons)]
    target_preds = base_wf_df[base_wf_df["season"] == target_season]

    meta_tensor = extract_learner_prob_tensor(meta_preds, meta_matches)
    target_tensor_clean = extract_learner_prob_tensor(target_preds, target_clean)
    target_tensor_pert = extract_learner_prob_tensor(target_preds, target_perturbed)

    y_meta = meta_matches["FTR"].to_numpy(dtype=str)
    meta_season_col = meta_matches["season"].to_numpy(dtype=str)

    for comb_cls, fit_kwargs in [
        (SimpleAverageCombiner, {"meta_seasons": meta_seasons}),
        (WeightedVoteCombiner, {"meta_seasons": meta_seasons}),
        (StackingCombiner, {"meta_seasons_per_row": meta_season_col}),
    ]:
        comb = comb_cls().fit(meta_tensor, y_meta, **fit_kwargs)
        p_clean = comb.predict_proba(target_tensor_clean)
        p_pert = comb.predict_proba(target_tensor_pert)
        np.testing.assert_allclose(
            p_clean,
            p_pert,
            atol=1e-15,
            rtol=0.0,
            err_msg=f"Target season outcome perturbation changed predictions of {comb_cls.__name__}",
        )


def test_meta_training_seasons_strictly_earlier_than_target_season() -> None:
    """
    Meta-training seasons are always strictly earlier than the target season across
    2010/11 to 2017/18, and verify_strict_meta_temporal_split raises ValueError if
    any meta-training match comes from a season >= target_season or Date >= target Date.
    """
    matches_core = pd.read_parquet(CORE_PATH)
    base_wf_df = pd.read_parquet(BASE_WF_PATH)
    available_base_seasons = sorted(str(s) for s in base_wf_df["season"].unique())

    for t_season in LADDER_TARGET_SEASONS:
        meta_seasons = [s for s in available_base_seasons if s < str(t_season)]
        assert len(meta_seasons) >= 2
        assert all(s < t_season for s in meta_seasons)

        meta_df = matches_core[matches_core["season"].isin(meta_seasons)]
        target_df = matches_core[matches_core["season"] == t_season]
        verified = verify_strict_meta_temporal_split(meta_df, target_df, target_season=t_season)
        assert verified == meta_seasons
        assert pd.to_datetime(meta_df["Date"].max()) < pd.to_datetime(target_df["Date"].min())

    # Contamination guard: including target season in meta_df must raise ValueError
    contaminated_meta = matches_core[matches_core["season"].isin(["2012/13", "2013/14"])]
    target_1314 = matches_core[matches_core["season"] == "2013/14"]
    with pytest.raises(ValueError, match="Temporal leakage guard"):
        verify_strict_meta_temporal_split(contaminated_meta, target_1314, target_season="2013/14")


def test_simple_average_and_weighted_vote_properties() -> None:
    """
    - simple_average equals the manual arithmetic mean across the 5 base learners.
    - weighted_vote weights are non-negative and sum to 1.
    - With a huge L2 penalty, weighted_vote weights approach 1/5 = 0.2.
    """
    meta_tensor = _make_synthetic_prob_tensor(200, n_learners=5, seed=7)
    test_tensor = _make_synthetic_prob_tensor(60, n_learners=5, seed=11)

    # Make learner 0 much more accurate on y_meta so unconstrained weights prefer learner 0
    y_idx = np.argmax(meta_tensor[:, 0, :], axis=1)
    idx_to_ftr = {0: "H", 1: "D", 2: "A"}
    y_meta = np.array([idx_to_ftr[i] for i in y_idx], dtype=str)

    # 1. simple_average equals manual mean
    avg_comb = SimpleAverageCombiner().fit(meta_tensor, y_meta)
    p_avg = avg_comb.predict_proba(test_tensor)
    manual_mean = np.mean(test_tensor, axis=1)
    np.testing.assert_allclose(p_avg, manual_mean, atol=1e-14, rtol=0.0)

    # 2. weighted_vote non-negative and sums to 1
    vote_default = WeightedVoteCombiner(l2_penalty=0.05).fit(meta_tensor, y_meta)
    assert vote_default.weights_.shape == (5,)
    assert np.all(vote_default.weights_ >= 0.0)
    np.testing.assert_allclose(np.sum(vote_default.weights_), 1.0, atol=1e-12, rtol=0.0)
    # Learner 0 (the oracle learner) should receive the largest weight under default penalty
    assert int(np.argmax(vote_default.weights_)) == 0

    # 3. With a huge L2 penalty, weights approach 1/5 = 0.2
    vote_huge = WeightedVoteCombiner(l2_penalty=1e6).fit(meta_tensor, y_meta)
    assert np.all(vote_huge.weights_ >= 0.0)
    np.testing.assert_allclose(np.sum(vote_huge.weights_), 1.0, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(
        vote_huge.weights_,
        np.full(5, 0.2, dtype=np.float64),
        atol=1e-4,
        rtol=0.0,
    )


def test_stack_class_order_h_d_a_and_ladder_rule() -> None:
    """
    Class-order test for the stack:
    On synthetic data where one base model is always right (giving high probability to
    the true outcome H, D, or A while the other four base models output noisy uniform-like
    probabilities), the stack predicts the right class with the highest probability for
    H (index 0), D (index 1), and A (index 2).
    Also verifies single-class degeneracy for always-H, always-D, and always-A datasets,
    and tests apply_ladder_rule.
    """
    rng = np.random.default_rng(42)
    n_train = 300
    n_test = 90
    meta_seasons = np.array(["2008/09"] * 150 + ["2009/10"] * 150)

    # 1. Mixed H, D, A dataset where base learner 2 (logistic_regression slot) is always right
    y_train = np.array(["H", "D", "A"] * (n_train // 3), dtype=str)
    y_test = np.array(["H", "D", "A"] * (n_test // 3), dtype=str)

    meta_tensor = rng.dirichlet([1.0, 1.0, 1.0], size=(n_train, 5))
    test_tensor = rng.dirichlet([1.0, 1.0, 1.0], size=(n_test, 5))

    oracle_probs = {
        "H": np.array([0.88, 0.07, 0.05]),
        "D": np.array([0.06, 0.88, 0.06]),
        "A": np.array([0.05, 0.07, 0.88]),
    }
    for i, label in enumerate(y_train):
        meta_tensor[i, 2, :] = oracle_probs[label]
    for i, label in enumerate(y_test):
        test_tensor[i, 2, :] = oracle_probs[label]

    stack = StackingCombiner().fit(meta_tensor, y_train, meta_seasons_per_row=meta_seasons)
    preds = stack.predict_proba(test_tensor)

    mask_H = y_test == "H"
    mask_D = y_test == "D"
    mask_A = y_test == "A"

    # Verify highest probability is assigned to col 0 for H, col 1 for D, col 2 for A
    assert np.all(np.argmax(preds[mask_H], axis=1) == 0)
    assert np.all(np.argmax(preds[mask_D], axis=1) == 1)
    assert np.all(np.argmax(preds[mask_A], axis=1) == 2)
    assert float(np.mean(preds[mask_H, 0])) > 0.70
    assert float(np.mean(preds[mask_D, 1])) > 0.70
    assert float(np.mean(preds[mask_A, 2])) > 0.70

    # 2. Single-class always-H, always-D, always-A class-index verification
    for target_cls, expected_col in [("H", 0), ("D", 1), ("A", 2)]:
        y_const = np.full(n_train, target_cls, dtype=str)
        st_const = StackingCombiner().fit(
            meta_tensor, y_const, meta_seasons_per_row=meta_seasons
        )
        p_const = st_const.predict_proba(test_tensor)
        assert np.all(np.argmax(p_const, axis=1) == expected_col)
        np.testing.assert_allclose(p_const[:, expected_col], 1.0, atol=1e-12)

    # 3. Verify apply_ladder_rule switching logic
    base_rps = np.full(1900, 0.200, dtype=np.float64)
    # Case A: noise only -> stays simple_average
    res_keep = apply_ladder_rule({
        "simple_average": base_rps,
        "weighted_vote": base_rps + 0.0001,
        "stack": base_rps + 0.0002,
    })
    assert res_keep["chosen_headline_combiner"] == "simple_average"

    # Case B: weighted_vote strictly better, stack not strictly better than weighted_vote
    res_vote = apply_ladder_rule({
        "simple_average": base_rps,
        "weighted_vote": base_rps - 0.005,
        "stack": base_rps - 0.004,
    })
    assert res_vote["chosen_headline_combiner"] == "weighted_vote"

    # Case C: stack strictly better than current headline
    res_stack = apply_ladder_rule({
        "simple_average": base_rps,
        "weighted_vote": base_rps - 0.003,
        "stack": base_rps - 0.008,
    })
    assert res_stack["chosen_headline_combiner"] == "stack"
