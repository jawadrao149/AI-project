"""
Unit, consistency, guard, and anti-leakage tests for Phase 7a Final-Test Protocol
(tests/test_final_protocol.py).

Verifies:
1. Dry-run base predictions, ladder, and temperature-scaled predictions equal the stored
   development predictions (dev_phase4a, dev_phase4b, dev_phase5a, base_walkforward,
   ladder, ladder_calibrated) within 1e-8; dry-run decay rows for cutoff 2012/13 equal
   the stored Phase 5b rows within 1e-8.
2. Pre-execution guards: running on final seasons without ALLOW_FINAL_TEST=1, with a
   dirty git working tree, off the final-test-freeze tag, with a SHA-256 manifest hash
   mismatch, or with existing final_*.parquet outputs each aborts BEFORE reading any
   final-season outcome (verified with mocks/temp copies without running a real final fit).
3. Hypothesis status decision rule: synthetic intervals produce supported, contradicted,
   and inconclusive correctly for both negative and positive directions (as well as
   contains_zero and not_negative).
4. Target-season outcome perturbation invariance: no code path in run_final.py reads
   outcomes of the target season when fitting models/combiners/calibration or producing
   that season's predictions.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import yaml

from src.config.splits import DEV_SEASONS, FINAL_TEST_SEASONS
from src.experiments.report_final import evaluate_hypothesis_status
from src.experiments.run_final import (
    CORE_PATH,
    FINAL_FREEZE_TAG,
    MANIFEST_YAML,
    run_final_pipeline,
    verify_final_test_guards,
    verify_final_test_manifest,
)


def test_dryrun_predictions_match_stored_development_artifacts() -> None:
    """
    Dry-run base predictions, ladder, and temperature-scaled predictions equal the stored
    development predictions (dev_phase4a, 4b, 5a, base_walkforward, ladder,
    ladder_calibrated) within 1e-8; dry-run decay rows for cutoff 2012/13 equal the
    stored Phase 5b rows within 1e-8.
    """
    pred_dir = Path("data/predictions")
    dry_base = pd.read_parquet(pred_dir / "dryrun_base.parquet")
    dry_ladder = pd.read_parquet(pred_dir / "dryrun_ladder.parquet")
    dry_cal = pd.read_parquet(pred_dir / "dryrun_calibrated.parquet")
    dry_decay = pd.read_parquet(pred_dir / "dryrun_decay.parquet")

    dev_4a = pd.read_parquet(pred_dir / "dev_phase4a.parquet")
    dev_4b = pd.read_parquet(pred_dir / "dev_phase4b.parquet")
    dev_5a = pd.read_parquet(pred_dir / "dev_phase5a.parquet")
    dev_5b = pd.read_parquet(pred_dir / "dev_phase5b_decay.parquet")
    base_wf = pd.read_parquet(pred_dir / "base_walkforward.parquet")
    ladder_hist = pd.read_parquet(pred_dir / "ladder.parquet")
    cal_hist = pd.read_parquet(pred_dir / "ladder_calibrated.parquet")

    # 1. All 9 (model, kernel) pairs in dryrun_base match dev_phase5a.parquet within 1e-8
    for (m_name, k_name), grp in dry_base.groupby(["model", "kernel"]):
        assert len(grp) == 1900
        ref_5a = dev_5a[(dev_5a["model"] == m_name) & (dev_5a["kernel"] == k_name)]
        assert len(ref_5a) == 1900
        merged = grp.merge(
            ref_5a, on=["season", "match_id", "model", "kernel"], suffixes=("_dry", "_ref")
        )
        assert len(merged) == 1900
        np.testing.assert_allclose(
            merged[["pH_dry", "pD_dry", "pA_dry"]].to_numpy(),
            merged[["pH_ref", "pD_ref", "pA_ref"]].to_numpy(),
            atol=1e-8,
            rtol=0.0,
            err_msg=f"dryrun_base mismatch vs dev_phase5a for ({m_name}, {k_name})",
        )

    # 2. The 5 locked base learners match base_walkforward.parquet on DEV_SEASONS within 1e-8
    base_wf_dev = base_wf[base_wf["season"].isin(DEV_SEASONS)]
    for (m_name, k_name), ref_grp in base_wf_dev.groupby(["model", "kernel"]):
        sub_dry = dry_base[(dry_base["model"] == m_name) & (dry_base["kernel"] == k_name)]
        merged = sub_dry.merge(
            ref_grp, on=["season", "match_id", "model", "kernel"], suffixes=("_dry", "_wf")
        )
        assert len(merged) == 1900
        np.testing.assert_allclose(
            merged[["pH_dry", "pD_dry", "pA_dry"]].to_numpy(),
            merged[["pH_wf", "pD_wf", "pA_wf"]].to_numpy(),
            atol=1e-8,
            rtol=0.0,
        )

    # 3. Elo matches dev_phase4a.parquet within 1e-8, and ML full_uniform models match dev_phase4b.parquet
    elo_dry = dry_base[dry_base["model"] == "elo"]
    elo_4a = dev_4a[dev_4a["model"] == "elo"]
    m_elo = elo_dry.merge(elo_4a, on=["season", "match_id", "model"], suffixes=("_dry", "_4a"))
    assert len(m_elo) == 1900
    np.testing.assert_allclose(
        m_elo[["pH_dry", "pD_dry", "pA_dry"]].to_numpy(),
        m_elo[["pH_4a", "pD_4a", "pA_4a"]].to_numpy(),
        atol=1e-8,
        rtol=0.0,
    )

    for m_ml in ("logistic_regression", "random_forest", "lightgbm"):
        ml_dry = dry_base[(dry_base["model"] == m_ml) & (dry_base["kernel"] == "full_uniform")]
        ml_4b = dev_4b[(dev_4b["model"] == m_ml) & (dev_4b["kernel"] == "full_uniform")]
        m_join = ml_dry.merge(
            ml_4b, on=["season", "match_id", "model", "kernel"], suffixes=("_dry", "_4b")
        )
        assert len(m_join) == 1900
        np.testing.assert_allclose(
            m_join[["pH_dry", "pD_dry", "pA_dry"]].to_numpy(),
            m_join[["pH_4b", "pD_4b", "pA_4b"]].to_numpy(),
            atol=1e-8,
            rtol=0.0,
        )

    # 4. dryrun_ladder matches ladder.parquet on DEV_SEASONS within 1e-8
    ladder_dev = ladder_hist[ladder_hist["season"].isin(DEV_SEASONS)]
    m_lad = dry_ladder.merge(
        ladder_dev, on=["season", "match_id", "model", "kernel"], suffixes=("_dry", "_ref")
    )
    assert len(m_lad) == 3 * 1900
    np.testing.assert_allclose(
        m_lad[["pH_dry", "pD_dry", "pA_dry"]].to_numpy(),
        m_lad[["pH_ref", "pD_ref", "pA_ref"]].to_numpy(),
        atol=1e-8,
        rtol=0.0,
    )

    # 5. dryrun_calibrated matches ladder_calibrated.parquet on DEV_SEASONS within 1e-8
    cal_dev = cal_hist[cal_hist["season"].isin(DEV_SEASONS)]
    m_cal = dry_cal.merge(
        cal_dev, on=["season", "match_id", "model", "kernel"], suffixes=("_dry", "_ref")
    )
    assert len(m_cal) == 1900
    np.testing.assert_allclose(
        m_cal[["pH_dry", "pD_dry", "pA_dry", "temperature_dry"]].to_numpy(),
        m_cal[["pH_ref", "pD_ref", "pA_ref", "temperature_ref"]].to_numpy(),
        atol=1e-8,
        rtol=0.0,
    )

    # 6. dryrun_decay matches dev_phase5b_decay.parquet (cutoff 2012/13) within 1e-8
    ref_decay_1213 = dev_5b[dev_5b["cutoff_season"] == "2012/13"]
    m_dec = dry_decay.merge(
        ref_decay_1213,
        on=["season", "match_id", "model", "kernel", "cutoff_season", "horizon"],
        suffixes=("_dry", "_ref"),
    )
    assert len(m_dec) == 6 * 1900
    np.testing.assert_allclose(
        m_dec[["pH_dry", "pD_dry", "pA_dry"]].to_numpy(),
        m_dec[["pH_ref", "pD_ref", "pA_ref"]].to_numpy(),
        atol=1e-8,
        rtol=0.0,
    )


def test_final_test_guards_abort_before_reading_any_final_outcome(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    Running on FINAL_TEST_SEASONS without ALLOW_FINAL_TEST=1, with existing final_*.parquet
    outputs, with a dirty working tree, off the final-test-freeze tag, or with a SHA-256
    hash mismatch each aborts inside verify_final_test_guards BEFORE pd.read_parquet is
    ever called on matches_core.parquet.
    """
    # Poison pd.read_parquet so any attempt to read data before aborting fails the test immediately
    def _forbidden_read_parquet(*args: object, **kwargs: object) -> None:
        pytest.fail("run_final_pipeline attempted to read parquet data before pre-execution guard aborted!")

    monkeypatch.setattr(pd, "read_parquet", _forbidden_read_parquet)

    # 1. Missing ALLOW_FINAL_TEST=1
    monkeypatch.delenv("ALLOW_FINAL_TEST", raising=False)
    with pytest.raises(RuntimeError, match="ALLOW_FINAL_TEST=1"):
        run_final_pipeline(target_seasons=FINAL_TEST_SEASONS, dry_run=False, predictions_dir=tmp_path)

    # Enable ALLOW_FINAL_TEST=1 for testing the remaining 4 guards
    monkeypatch.setenv("ALLOW_FINAL_TEST", "1")

    # 2. Existing final_*.parquet output without --rerun-after-bug
    dummy_final = tmp_path / "final_base.parquet"
    dummy_final.write_bytes(b"dummy")
    with pytest.raises(RuntimeError, match="existing final prediction files found"):
        run_final_pipeline(
            target_seasons=FINAL_TEST_SEASONS,
            dry_run=False,
            rerun_after_bug=False,
            predictions_dir=tmp_path,
        )
    dummy_final.unlink()

    # 3. Dirty git working tree (git status --porcelain non-empty)
    def _mock_git_dirty(args: list[str], cwd: object = ".") -> str:
        if args[:2] == ["status", "--porcelain"]:
            return " M configs/models.yaml"
        return "deadbeef"

    monkeypatch.setattr("src.experiments.run_final._run_git_cmd", _mock_git_dirty)
    with pytest.raises(RuntimeError, match="working tree is dirty"):
        run_final_pipeline(
            target_seasons=FINAL_TEST_SEASONS,
            dry_run=False,
            predictions_dir=tmp_path,
        )

    # 4. Off the required git tag `final-test-freeze`
    def _mock_git_off_tag(args: list[str], cwd: object = ".") -> str:
        if args[:2] == ["status", "--porcelain"]:
            return ""
        if args == ["rev-parse", "HEAD"]:
            return "1111111111111111111111111111111111111111"
        if args == ["rev-parse", f"{FINAL_FREEZE_TAG}^{{commit}}"]:
            return "2222222222222222222222222222222222222222"
        return ""

    monkeypatch.setattr("src.experiments.run_final._run_git_cmd", _mock_git_off_tag)
    with pytest.raises(RuntimeError, match="is not at tag"):
        run_final_pipeline(
            target_seasons=FINAL_TEST_SEASONS,
            dry_run=False,
            predictions_dir=tmp_path,
        )

    # 5. SHA-256 hash mismatch in configs/final_test_manifest.yaml
    def _mock_git_on_tag(args: list[str], cwd: object = ".") -> str:
        if args[:2] == ["status", "--porcelain"]:
            return ""
        return "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"

    monkeypatch.setattr("src.experiments.run_final._run_git_cmd", _mock_git_on_tag)
    corrupted_manifest = tmp_path / "corrupted_manifest.yaml"
    with open(MANIFEST_YAML, "r", encoding="utf-8") as f:
        m_payload = yaml.safe_load(f)
    first_key = next(iter(m_payload["files"]))
    m_payload["files"][first_key] = "0" * 64
    with open(corrupted_manifest, "w", encoding="utf-8") as f:
        yaml.dump(m_payload, f)

    with pytest.raises(RuntimeError, match="SHA-256 manifest verification failed"):
        run_final_pipeline(
            target_seasons=FINAL_TEST_SEASONS,
            dry_run=False,
            manifest_path=corrupted_manifest,
            predictions_dir=tmp_path,
        )


def test_hypothesis_status_rule_all_directions_and_outcomes() -> None:
    """
    Synthetic intervals produce supported, contradicted, and inconclusive correctly
    for both negative and positive directions, as well as contains_zero and not_negative.
    """
    # Negative direction (predicted < 0)
    assert evaluate_hypothesis_status(-0.005, -0.001, "negative") == "supported"
    assert evaluate_hypothesis_status(+0.001, +0.005, "negative") == "contradicted"
    assert evaluate_hypothesis_status(-0.002, +0.001, "negative") == "inconclusive"
    assert evaluate_hypothesis_status(-0.002, 0.0, "negative") == "inconclusive"

    # Positive direction (predicted > 0)
    assert evaluate_hypothesis_status(+0.001, +0.005, "positive") == "supported"
    assert evaluate_hypothesis_status(-0.005, -0.001, "positive") == "contradicted"
    assert evaluate_hypothesis_status(-0.001, +0.002, "positive") == "inconclusive"
    assert evaluate_hypothesis_status(0.0, +0.002, "positive") == "inconclusive"

    # Contains zero (null/equivalence prediction)
    assert evaluate_hypothesis_status(-0.002, +0.002, "contains_zero") == "supported"
    assert evaluate_hypothesis_status(0.0, +0.002, "contains_zero") == "supported"
    assert evaluate_hypothesis_status(+0.001, +0.004, "contains_zero") == "contradicted"
    assert evaluate_hypothesis_status(-0.004, -0.001, "contains_zero") == "contradicted"

    # Not negative (CI not entirely below zero)
    assert evaluate_hypothesis_status(-0.001, +0.002, "not_negative") == "supported"
    assert evaluate_hypothesis_status(+0.001, +0.003, "not_negative") == "supported"
    assert evaluate_hypothesis_status(-0.004, -0.001, "not_negative") == "contradicted"


def test_run_final_target_season_outcome_perturbation_invariance(tmp_path: Path) -> None:
    """
    Perturbation test on dry-run season 2013/14: perturbing the outcomes (FTHG, FTAG, FTR)
    of all matches in target season 2013/14 does not change:
    - Any of the 8 non-Elo base model predictions across all 380 matches of 2013/14.
    - Any of the 6 frozen-cutoff decay model predictions (including Frozen Elo) across all
      380 matches of 2013/14.
    - The fitted combiner weights (weighted_vote), chosen stack C, or fitted temperature T
      for 2013/14.
    - Any prediction of Elo, the 3 combiners, or the temperature-scaled ensemble on the
      opening matchday of 2013/14 (before in-season sequential Elo updates use earlier
      matchdays of 2013/14).
    """
    matches_core = pd.read_parquet(CORE_PATH)
    perturbed_core = matches_core.copy()

    mask_1314 = perturbed_core["season"] == "2013/14"
    ftr_flip = {"H": "A", "A": "D", "D": "H"}
    perturbed_core.loc[mask_1314, "FTHG"] = perturbed_core.loc[mask_1314, "FTAG"].to_numpy() + 3
    perturbed_core.loc[mask_1314, "FTAG"] = 0
    perturbed_core.loc[mask_1314, "FTR"] = perturbed_core.loc[mask_1314, "FTR"].map(ftr_flip).to_numpy()

    clean_core_path = tmp_path / "clean_core.parquet"
    pert_core_path = tmp_path / "pert_core.parquet"
    matches_core.to_parquet(clean_core_path, index=False)
    perturbed_core.to_parquet(pert_core_path, index=False)

    dir_clean = tmp_path / "preds_clean"
    dir_pert = tmp_path / "preds_pert"

    res_clean = run_final_pipeline(
        target_seasons=["2013/14"],
        dry_run=True,
        core_path=clean_core_path,
        predictions_dir=dir_clean,
    )
    res_pert = run_final_pipeline(
        target_seasons=["2013/14"],
        dry_run=True,
        core_path=pert_core_path,
        predictions_dir=dir_pert,
    )

    # 1. Meta-fitted parameters (vote weights, stack C, temperature T) for 2013/14 are identical
    assert res_clean["vote_weights_by_season"] == res_pert["vote_weights_by_season"]
    assert res_clean["stack_c_by_season"] == res_pert["stack_c_by_season"]
    assert res_clean["temp_by_season"] == res_pert["temp_by_season"]

    # 2. All 8 non-Elo base series are identical across all 380 matches of 2013/14
    b_clean = pd.read_parquet(res_clean["base_path"])
    b_pert = pd.read_parquet(res_pert["base_path"])
    b_non_elo_c = b_clean[b_clean["model"] != "elo"].sort_values(["model", "kernel", "match_id"])
    b_non_elo_p = b_pert[b_pert["model"] != "elo"].sort_values(["model", "kernel", "match_id"])
    np.testing.assert_allclose(
        b_non_elo_c[["pH", "pD", "pA"]].to_numpy(),
        b_non_elo_p[["pH", "pD", "pA"]].to_numpy(),
        atol=1e-12,
        rtol=0.0,
    )

    # 3. All 6 frozen-cutoff decay series (including Elo) are identical across all 380 matches
    d_clean = pd.read_parquet(res_clean["decay_path"]).sort_values(["model", "kernel", "match_id"])
    d_pert = pd.read_parquet(res_pert["decay_path"]).sort_values(["model", "kernel", "match_id"])
    np.testing.assert_allclose(
        d_clean[["pH", "pD", "pA"]].to_numpy(),
        d_pert[["pH", "pD", "pA"]].to_numpy(),
        atol=1e-12,
        rtol=0.0,
    )

    # 4. Opening matchday of 2013/14 is identical for Elo, all 3 combiners, and calibrated headline
    s1314 = matches_core[matches_core["season"] == "2013/14"]
    first_date = pd.to_datetime(s1314["Date"]).min()
    open_ids = set(s1314.loc[pd.to_datetime(s1314["Date"]) == first_date, "match_id"])
    assert len(open_ids) > 0

    for key_path in ("base_path", "ladder_path", "calibrated_path"):
        df_c = pd.read_parquet(res_clean[key_path])
        df_p = pd.read_parquet(res_pert[key_path])
        sub_c = df_c[df_c["match_id"].isin(open_ids)].sort_values(["model", "kernel", "match_id"])
        sub_p = df_p[df_p["match_id"].isin(open_ids)].sort_values(["model", "kernel", "match_id"])
        np.testing.assert_allclose(
            sub_c[["pH", "pD", "pA"]].to_numpy(),
            sub_p[["pH", "pD", "pA"]].to_numpy(),
            atol=1e-12,
            rtol=0.0,
        )
