"""
Unit and consistency tests for Phase 5b multi-season decay experiment (tests/test_decay.py).

Verifies:
1. Horizon 1 frozen predictions equal the retrained walk-forward predictions (from
   data/predictions/dev_phase5a.parquet, and dev_phase4a.parquet / season-start frozen Elo
   for Elo) for the same season, model, and kernel within tolerance.
2. Every training row of a frozen model at cutoff season c has Date strictly earlier than
   the first match of season c+1.
3. For Dixon-Coles and Elo, perturbing the results (FTHG, FTAG, FTR) of all matches after
   the cutoff season c does not change any frozen prediction across horizons h = 1..5.
4. Horizon assignment is correct for every cutoff-target pair, the number of pairs per
   horizon is [5, 4, 3, 2, 1], and validate_decay_predictions enforces table integrity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

from src.config.splits import DEV_SEASONS
from src.experiments.run_phase5b import (
    CHOSEN_KERNELS_PATH,
    CORE_PATH,
    CUTOFF_SEASONS,
    DECAY_PREDICTIONS_PATH,
    EXPECTED_PAIRS_PER_HORIZON,
    MODELS_YAML,
    PHASE4A_PREDS_PATH,
    PHASE5A_PREDS_PATH,
    fit_frozen_model_at_cutoff,
    get_cutoff_training_data,
    get_valid_cutoff_target_pairs,
    validate_decay_predictions,
)
from src.models.elo import EloModel


def test_horizon_1_matches_retrained_walkforward_predictions() -> None:
    """
    Horizon 1 frozen predictions equal the retrained walk-forward predictions from
    data/predictions/dev_phase5a.parquet (and dev_phase4a.parquet / retrained season-start
    frozen Elo for Elo) for the same season, model, and kernel within tolerance.
    """
    matches_core = pd.read_parquet(CORE_PATH)
    decay_df = pd.read_parquet(DECAY_PREDICTIONS_PATH)
    p5a_df = pd.read_parquet(PHASE5A_PREDS_PATH)
    p4a_df = pd.read_parquet(PHASE4A_PREDS_PATH)

    h1_df = decay_df[decay_df["horizon"] == 1].copy()
    assert len(h1_df) > 0

    for (m_name, k_name), grp in h1_df.groupby(["model", "kernel"]):
        assert len(grp) == 1900, f"Expected 1,900 horizon-1 rows for ({m_name}, {k_name}), got {len(grp)}"

        if m_name != "elo":
            wf_sub = p5a_df[(p5a_df["model"] == m_name) & (p5a_df["kernel"] == k_name)].copy()
            assert len(wf_sub) == 1900
            merged = grp.merge(
                wf_sub,
                on=["season", "match_id", "model", "kernel"],
                suffixes=("_frozen", "_wf"),
            )
            assert len(merged) == 1900
            p_frozen = merged[["pH_frozen", "pD_frozen", "pA_frozen"]].to_numpy(dtype=np.float64)
            p_wf = merged[["pH_wf", "pD_wf", "pA_wf"]].to_numpy(dtype=np.float64)
            np.testing.assert_allclose(
                p_frozen,
                p_wf,
                atol=1e-10,
                rtol=0.0,
                err_msg=f"Horizon-1 frozen predictions for ({m_name}, {k_name}) do not match dev_phase5a.parquet",
            )
        else:
            # For Elo:
            # (a) Across all 1,900 horizon-1 matches, frozen Elo matches the retrained walk-forward
            #     EloModel(freeze_in_season=True) identically.
            # (b) On the opening matchday (Date == min(Date)) of every development season (before
            #     in-season matchday updates occur in dev_phase4a.parquet), frozen Elo matches
            #     dev_phase4a.parquet Elo predictions identically.
            elo_4a = p4a_df[p4a_df["model"] == "elo"].copy()
            assert len(elo_4a) == 1900

            for s in DEV_SEASONS:
                tr_df, _, _ = get_cutoff_training_data(
                    matches_core, CUTOFF_SEASONS[DEV_SEASONS.index(s)], "none"
                )
                te_df = matches_core[matches_core["season"] == s].copy()
                wf_frozen_elo = EloModel(freeze_in_season=True, config_path=MODELS_YAML).fit(tr_df)
                p_wf_frozen = wf_frozen_elo.predict_proba(te_df)

                grp_s = te_df[["match_id", "Date"]].merge(
                    grp[grp["season"] == s], on="match_id"
                )
                p_h1_s = grp_s[["pH", "pD", "pA"]].to_numpy(dtype=np.float64)
                np.testing.assert_allclose(
                    p_h1_s,
                    p_wf_frozen,
                    atol=1e-10,
                    rtol=0.0,
                    err_msg=f"Horizon-1 frozen Elo does not match retrained walk-forward frozen Elo on {s}",
                )

                # Opening matchday consistency with dev_phase4a.parquet
                elo_4a_s = te_df[["match_id", "Date"]].merge(
                    elo_4a[elo_4a["season"] == s], on="match_id"
                )
                first_date = pd.to_datetime(te_df["Date"]).min()
                open_mask = (pd.to_datetime(grp_s["Date"]) == first_date).to_numpy()
                assert np.any(open_mask)
                np.testing.assert_allclose(
                    p_h1_s[open_mask],
                    elo_4a_s[["pH", "pD", "pA"]].to_numpy(dtype=np.float64)[open_mask],
                    atol=1e-10,
                    rtol=0.0,
                    err_msg=f"Horizon-1 frozen Elo opening matchday does not match dev_phase4a.parquet on {s}",
                )


def test_frozen_training_rows_strictly_before_cutoff_plus_one() -> None:
    """
    Every training row of a frozen model trained at cutoff c has Date strictly earlier
    than the first match of season c+1.
    """
    matches_core = pd.read_parquet(CORE_PATH)
    with open(CHOSEN_KERNELS_PATH, "r", encoding="utf-8") as f:
        chosen_cfg = yaml.safe_load(f)

    dc_chosen_k = str(chosen_cfg["decisions"]["dixon_coles"]["chosen_kernel"])
    kernels_to_check = [dc_chosen_k, "full_uniform", "none"]

    for idx, c_season in enumerate(CUTOFF_SEASONS):
        expected_c_plus_1 = DEV_SEASONS[idx]
        first_c_plus_1_date = pd.to_datetime(
            matches_core.loc[matches_core["season"] == expected_c_plus_1, "Date"].min()
        )
        for k in kernels_to_check:
            train_df, c_plus_1, w_vec = get_cutoff_training_data(matches_core, c_season, k)
            assert c_plus_1 == expected_c_plus_1
            train_dates = pd.to_datetime(train_df["Date"])
            assert (train_dates < first_c_plus_1_date).all(), (
                f"Cutoff {c_season} training rows contain Date >= first match of {c_plus_1} ({first_c_plus_1_date})"
            )
            assert set(train_df["season"].unique()).issubset(
                set(s for s in matches_core["season"].unique() if str(s) <= c_season)
            )
            if w_vec is not None:
                assert len(w_vec) == len(train_df)
                assert np.all((w_vec >= 0.0) & (w_vec <= 1.0))


def test_dixon_coles_and_elo_post_cutoff_outcome_perturbation_invariance() -> None:
    """
    For Dixon-Coles and Elo, perturbing the results (FTHG, FTAG, FTR) of all matches
    after the cutoff season c does not change any frozen prediction across horizons h = 1..5.
    """
    matches_core = pd.read_parquet(CORE_PATH)
    with open(MODELS_YAML, "r", encoding="utf-8") as f:
        models_cfg = yaml.safe_load(f)
    with open(CHOSEN_KERNELS_PATH, "r", encoding="utf-8") as f:
        chosen_cfg = yaml.safe_load(f)

    dc_chosen_k = str(chosen_cfg["decisions"]["dixon_coles"]["chosen_kernel"])
    c_season = "2012/13"  # Covers all 5 horizons h = 1..5 (2013/14 to 2017/18)

    # Create a copy of matches_core where EVERY match after cutoff c_season (all of 2013/14..2025/26)
    # has inverted/perturbed FTHG, FTAG, and FTR.
    perturbed_core = matches_core.copy()
    post_cutoff_mask = perturbed_core["season"] > c_season
    assert int(post_cutoff_mask.sum()) == len(DEV_SEASONS) * 380 + 8 * 380

    ftr_flip = {"H": "A", "A": "D", "D": "H"}
    perturbed_core.loc[post_cutoff_mask, "FTHG"] = (
        perturbed_core.loc[post_cutoff_mask, "FTAG"].to_numpy() + 3
    )
    perturbed_core.loc[post_cutoff_mask, "FTAG"] = 0
    perturbed_core.loc[post_cutoff_mask, "FTR"] = (
        perturbed_core.loc[post_cutoff_mask, "FTR"].map(ftr_flip).to_numpy()
    )

    for m_name, k_name in [
        ("dixon_coles", dc_chosen_k),
        ("dixon_coles", "full_uniform"),
        ("elo", "none"),
    ]:
        tr_clean, _, w_clean = get_cutoff_training_data(matches_core, c_season, k_name)
        tr_pert, _, w_pert = get_cutoff_training_data(perturbed_core, c_season, k_name)

        if w_clean is not None and w_pert is not None:
            np.testing.assert_allclose(w_clean, w_pert, atol=1e-15, rtol=0.0)

        model_clean = fit_frozen_model_at_cutoff(
            m_name, k_name, tr_clean, w_clean, models_cfg=models_cfg
        )
        model_pert = fit_frozen_model_at_cutoff(
            m_name, k_name, tr_pert, w_pert, models_cfg=models_cfg
        )

        for t_season in DEV_SEASONS:
            te_clean = matches_core[matches_core["season"] == t_season].copy()
            te_pert = perturbed_core[perturbed_core["season"] == t_season].copy()

            p_clean = model_clean.predict_proba(te_clean)
            p_pert = model_pert.predict_proba(te_pert)

            np.testing.assert_allclose(
                p_clean,
                p_pert,
                atol=1e-12,
                rtol=0.0,
                err_msg=(
                    f"Post-cutoff outcome perturbation changed frozen predictions for "
                    f"({m_name}, {k_name}) at cutoff {c_season} predicting {t_season}"
                ),
            )


def test_horizon_assignment_and_pair_counts_and_validator() -> None:
    """
    Horizon assignment is correct for every cutoff-target pair, the number of pairs per
    horizon is 5, 4, 3, 2, 1, and validate_decay_predictions validates the saved table
    and rejects malformed tables.
    """
    matches_core = pd.read_parquet(CORE_PATH)
    decay_df = pd.read_parquet(DECAY_PREDICTIONS_PATH)

    # 1. Validator accepts the genuine table
    validate_decay_predictions(decay_df, matches_core=matches_core)

    # 2. Check valid pairs helper and pair counts per horizon: 5, 4, 3, 2, 1
    valid_pairs = get_valid_cutoff_target_pairs()
    assert len(valid_pairs) == 15
    pair_counts_by_h: dict[int, int] = {}
    for _, _, h in valid_pairs:
        pair_counts_by_h[h] = pair_counts_by_h.get(h, 0) + 1
    assert pair_counts_by_h == EXPECTED_PAIRS_PER_HORIZON == {1: 5, 2: 4, 3: 3, 4: 2, 5: 1}

    timeline = ["2012/13"] + list(DEV_SEASONS)
    for (m_name, k_name), mk_grp in decay_df.groupby(["model", "kernel"]):
        for h_val, expected_n_pairs in EXPECTED_PAIRS_PER_HORIZON.items():
            h_sub = mk_grp[mk_grp["horizon"] == h_val]
            observed_pairs = set(zip(h_sub["cutoff_season"], h_sub["season"]))
            assert len(observed_pairs) == expected_n_pairs, (
                f"Expected {expected_n_pairs} pairs at horizon {h_val} for ({m_name}, {k_name}), "
                f"got {len(observed_pairs)}"
            )
            assert len(h_sub) == expected_n_pairs * 380
            for c_s, t_s in observed_pairs:
                assert timeline.index(t_s) - timeline.index(c_s) == h_val

    # 3. Validator rejects corrupted tables
    bad_sum = decay_df.copy()
    bad_sum.loc[0, "pH"] += 0.05
    with pytest.raises(ValueError, match="sum to 1"):
        validate_decay_predictions(bad_sum, matches_core=matches_core)

    bad_horizon = decay_df.copy()
    bad_horizon.loc[0, "horizon"] = 5
    with pytest.raises(ValueError, match="Horizon mismatch"):
        validate_decay_predictions(bad_horizon, matches_core=matches_core)

    missing_row = decay_df.iloc[1:].copy()
    with pytest.raises(ValueError, match="Incomplete season coverage"):
        validate_decay_predictions(missing_row, matches_core=matches_core)
