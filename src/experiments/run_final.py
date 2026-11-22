"""
Phase 7a Final-Test & Dry-Run Execution Script (`python -m src.experiments.run_final`).

Responsibilities:
1. Pre-execution security & protocol guards for final-test runs (without `--dry-run`):
   - Requires `ALLOW_FINAL_TEST=1` environment variable.
   - Requires a clean git working tree (`git status --porcelain` empty).
   - Requires `HEAD` to be at the exact commit of git tag `final-test-freeze`.
   - Verifies SHA-256 hashes of all locked data and configuration files against
     `configs/final_test_manifest.yaml`.
   - Refuses to run if any `data/predictions/final_*.parquet` already exists unless
     `--rerun-after-bug` is passed.
   All guards execute BEFORE reading any final-season outcome or fitting any model.
2. Produces validated walk-forward and frozen-cutoff predictions for the target season range
   (`2013/14`–`2017/18` with cutoff `2012/13` for `--dry-run`; `2018/19`–`2025/26` with cutoff
   `2017/18` for the final test):
   - `{prefix}_base.parquet`: the 5 locked base learners with their chosen kernels, plus
     `dixon_coles (full_uniform)`, and `logistic_regression`, `random_forest`, `lightgbm`
     with `exp_h1` (using each kernel's tuned hyperparameters from `configs/models.yaml`).
   - `{prefix}_ladder.parquet`: the 3 combiners (`simple_average`, `weighted_vote`, `stack`)
     meta-trained strictly on earlier seasons from `2008/09` up to `t - 1`.
   - `{prefix}_calibrated.parquet`: temperature-scaled headline (`simple_average_temp`) with
     temperature T fitted strictly on earlier seasons from `2010/11` up to `t - 1`.
   - `{prefix}_decay.parquet`: frozen-cutoff decay predictions from the cutoff season across
     all horizons h = 1..H without retraining for all 5 base learners and both Dixon-Coles
     kernels (`exp_h1` and `full_uniform`).
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Sequence
import numpy as np
import pandas as pd
import yaml

from src.config.splits import DEV_SEASONS, FINAL_TEST_SEASONS, assert_selection_allowed
from src.evaluation.walkforward import train_indices, validate_predictions
from src.experiments.run_phase5b import DECAY_REQUIRED_COLS, fit_frozen_model_at_cutoff
from src.experiments.run_phase6a import fit_and_predict_base_learner
from src.kernels import compute_kernel_weights
from src.models.calibration import TemperatureScaler
from src.models.ensemble import (
    BASE_LEARNER_ORDER,
    BASE_LEARNERS_YAML,
    CHOSEN_KERNELS_YAML,
    DEFAULT_VOTE_L2_PENALTY,
    STACK_C_GRID,
    SimpleAverageCombiner,
    StackingCombiner,
    WeightedVoteCombiner,
    extract_learner_prob_tensor,
    load_base_learners_config,
    verify_strict_meta_temporal_split,
)
from src.models.ml_utils import FEATURES_PATH, MODELS_YAML

CORE_PATH = Path("data/interim/matches_core.parquet")
ODDS_PATH = Path("data/interim/odds.parquet")
BASE_WF_HIST_PATH = Path("data/predictions/base_walkforward.parquet")
LADDER_HIST_PATH = Path("data/predictions/ladder.parquet")

PROTOCOL_YAML = Path("configs/final_test_protocol.yaml")
MANIFEST_YAML = Path("configs/final_test_manifest.yaml")
FINAL_FREEZE_TAG = "final-test-freeze"

ALL_TIMELINE_SEASONS: tuple[str, ...] = (
    "2000/01",
    "2001/02",
    "2002/03",
    "2003/04",
    "2004/05",
    "2005/06",
    "2006/07",
    "2007/08",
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
    "2018/19",
    "2019/20",
    "2020/21",
    "2021/22",
    "2022/23",
    "2023/24",
    "2024/25",
    "2025/26",
)


def compute_file_sha256(file_path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    p = Path(file_path)
    if not p.exists():
        raise FileNotFoundError(f"Cannot hash missing file: {p}")
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_locked_manifest_file_list(
    repo_root: str | Path = ".",
    manifest_rel_path: str = "configs/final_test_manifest.yaml",
) -> list[str]:
    """
    Return the canonical sorted list of relative paths locked by configs/final_test_manifest.yaml:
    - data/interim/matches_core.parquet
    - data/interim/odds.parquet
    - data/processed/features.parquet
    - all files under configs/ (excluding configs/final_test_manifest.yaml itself).
    """
    root = Path(repo_root)
    locked = [
        "data/interim/matches_core.parquet",
        "data/interim/odds.parquet",
        "data/processed/features.parquet",
    ]
    configs_dir = root / "configs"
    if configs_dir.exists():
        for cfg_file in sorted(configs_dir.glob("*")):
            if cfg_file.is_file():
                rel = cfg_file.relative_to(root).as_posix()
                if rel != manifest_rel_path:
                    locked.append(rel)
    return sorted(set(locked))


def build_final_test_manifest(
    repo_root: str | Path = ".",
    manifest_path: str | Path = MANIFEST_YAML,
) -> dict[str, Any]:
    """
    Compute SHA-256 hashes of all locked data and config files and write
    configs/final_test_manifest.yaml.
    """
    root = Path(repo_root)
    out_p = Path(manifest_path)
    try:
        rel_manifest = out_p.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel_manifest = "configs/final_test_manifest.yaml"

    locked_files = get_locked_manifest_file_list(root, manifest_rel_path=rel_manifest)
    file_hashes: dict[str, str] = {}
    for rel_path in locked_files:
        file_hashes[rel_path] = compute_file_sha256(root / rel_path)

    combined_hasher = hashlib.sha256()
    for rel_path in sorted(file_hashes.keys()):
        combined_hasher.update(f"{rel_path}:{file_hashes[rel_path]}\n".encode("utf-8"))
    manifest_sha256 = combined_hasher.hexdigest()

    payload = {
        "description": (
            "Locked SHA-256 manifest of data and configuration files frozen prior to "
            "running the Phase 7 final test."
        ),
        "required_git_tag": FINAL_FREEZE_TAG,
        "n_locked_files": len(file_hashes),
        "manifest_sha256": manifest_sha256,
        "files": file_hashes,
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        yaml.dump(payload, f, default_flow_style=False, sort_keys=False)
    return payload


def verify_final_test_manifest(
    repo_root: str | Path = ".",
    manifest_path: str | Path = MANIFEST_YAML,
) -> str:
    """
    Verify that every locked file listed in configs/final_test_manifest.yaml exists and
    its SHA-256 matches the recorded digest, and that no extra unrecorded file exists
    under configs/. Returns the verified `manifest_sha256`.
    """
    root = Path(repo_root)
    mp = Path(manifest_path)
    if not mp.exists():
        raise RuntimeError(f"Final-test manifest file not found: {mp}")

    with open(mp, "r", encoding="utf-8") as f:
        manifest = yaml.safe_load(f) or {}

    recorded_files: dict[str, str] = manifest.get("files", {})
    if not recorded_files:
        raise RuntimeError(f"Final-test manifest at {mp} contains no locked files.")

    try:
        rel_manifest = mp.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel_manifest = "configs/final_test_manifest.yaml"
    expected_locked = set(get_locked_manifest_file_list(root, manifest_rel_path=rel_manifest))
    recorded_set = set(recorded_files.keys())

    missing_from_manifest = expected_locked - recorded_set
    if missing_from_manifest:
        raise RuntimeError(
            f"Locked files missing from manifest {mp}: {sorted(missing_from_manifest)}"
        )

    mismatches: list[str] = []
    for rel_path, expected_sha in sorted(recorded_files.items()):
        target_p = root / rel_path
        if not target_p.exists():
            mismatches.append(f"{rel_path} (file missing)")
            continue
        actual_sha = compute_file_sha256(target_p)
        if actual_sha != expected_sha:
            mismatches.append(
                f"{rel_path} (expected {expected_sha[:12]}..., got {actual_sha[:12]}...)"
            )

    if mismatches:
        raise RuntimeError(
            f"SHA-256 manifest verification failed for {len(mismatches)} file(s): "
            + "; ".join(mismatches)
        )

    combined_hasher = hashlib.sha256()
    for rel_path in sorted(recorded_files.keys()):
        combined_hasher.update(f"{rel_path}:{recorded_files[rel_path]}\n".encode("utf-8"))
    computed_manifest_sha = combined_hasher.hexdigest()

    recorded_manifest_sha = str(manifest.get("manifest_sha256", ""))
    if recorded_manifest_sha and computed_manifest_sha != recorded_manifest_sha:
        raise RuntimeError(
            f"Manifest self-hash mismatch: expected {recorded_manifest_sha}, got {computed_manifest_sha}"
        )

    return computed_manifest_sha


def _run_git_cmd(args: Sequence[str], cwd: str | Path = ".") -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Git command 'git {' '.join(args)}' failed (exit {res.returncode}): {res.stderr.strip()}"
        )
    return res.stdout.strip()


def verify_final_test_guards(
    target_seasons: Sequence[str],
    dry_run: bool = False,
    rerun_after_bug: bool = False,
    repo_root: str | Path = ".",
    manifest_path: str | Path = MANIFEST_YAML,
    predictions_dir: str | Path = "data/predictions",
    required_tag: str = FINAL_FREEZE_TAG,
) -> dict[str, str]:
    """
    Enforce all pre-execution guards BEFORE reading any final-season outcome or fitting any model.
    When `dry_run=False` (or if any season in `target_seasons` is in `FINAL_TEST_SEASONS`):
      1. `ALLOW_FINAL_TEST=1` must be set (checked via `assert_selection_allowed` and explicit check).
      2. Existing `final_*.parquet` outputs must not exist unless `rerun_after_bug=True`.
      3. Git working tree must be completely clean (`git status --porcelain` empty).
      4. Git `HEAD` must equal the commit of tag `final-test-freeze`.
      5. SHA-256 hashes of all locked data and config files must match `configs/final_test_manifest.yaml`.
    """
    touches_final = bool(set(target_seasons).intersection(set(FINAL_TEST_SEASONS)))
    if dry_run and touches_final:
        raise RuntimeError("A --dry-run cannot target FINAL_TEST_SEASONS.")

    if not dry_run or touches_final:
        # 1. Check ALLOW_FINAL_TEST=1
        if os.environ.get("ALLOW_FINAL_TEST") != "1":
            raise RuntimeError(
                "Final test aborted: ALLOW_FINAL_TEST=1 environment variable is required."
            )
        assert_selection_allowed(target_seasons)

        # 2. Check existing final_*.parquet outputs before doing anything else
        pred_dir = Path(predictions_dir)
        existing_final_files = sorted(pred_dir.glob("final_*.parquet")) if pred_dir.exists() else []
        if existing_final_files and not rerun_after_bug:
            names = ", ".join(p.name for p in existing_final_files)
            raise RuntimeError(
                f"Final test aborted: existing final prediction files found ({names}). "
                "Pass --rerun-after-bug only if recovering from a documented post-run bug."
            )

        # 3. Check clean git working tree
        porcelain = _run_git_cmd(["status", "--porcelain"], cwd=repo_root)
        if porcelain:
            raise RuntimeError(
                f"Final test aborted: working tree is dirty (git status --porcelain non-empty):\n{porcelain}"
            )

        # 4. Check HEAD is exactly at required git tag `final-test-freeze`
        head_commit = _run_git_cmd(["rev-parse", "HEAD"], cwd=repo_root)
        try:
            tag_commit = _run_git_cmd(["rev-parse", f"{required_tag}^{{commit}}"], cwd=repo_root)
        except RuntimeError as exc:
            raise RuntimeError(
                f"Final test aborted: required git tag '{required_tag}' does not exist."
            ) from exc

        if head_commit != tag_commit:
            raise RuntimeError(
                f"Final test aborted: HEAD ({head_commit[:12]}) is not at tag "
                f"'{required_tag}' ({tag_commit[:12]})."
            )

        # 5. Verify SHA-256 manifest hashes
        manifest_sha = verify_final_test_manifest(repo_root=repo_root, manifest_path=manifest_path)
        return {
            "git_commit": head_commit,
            "git_tag": required_tag,
            "manifest_sha256": manifest_sha,
        }

    # Dry-run mode on non-final seasons
    assert_selection_allowed(target_seasons)
    try:
        head_commit = _run_git_cmd(["rev-parse", "HEAD"], cwd=repo_root)
    except Exception:
        head_commit = "unknown"
    manifest_sha = "dryrun_unverified"
    if Path(manifest_path).exists():
        try:
            manifest_sha = verify_final_test_manifest(repo_root=repo_root, manifest_path=manifest_path)
        except Exception:
            manifest_sha = "dryrun_unverified"
    return {
        "git_commit": head_commit,
        "git_tag": "dry-run",
        "manifest_sha256": manifest_sha,
    }


def validate_single_cutoff_decay_predictions(
    decay_df: pd.DataFrame,
    matches_core: pd.DataFrame,
    cutoff_season: str,
    target_seasons: Sequence[str],
) -> None:
    """
    Validate a single-cutoff multi-horizon decay prediction table (for either the
    dry-run cutoff 2012/13 across 2013/14..2017/18 or the final-test cutoff 2017/18
    across 2018/19..2025/26).
    """
    missing = [c for c in DECAY_REQUIRED_COLS if c not in decay_df.columns]
    if missing:
        raise ValueError(f"Decay table is missing required columns: {missing}")
    if decay_df.empty:
        raise ValueError("Decay table cannot be empty.")
    if decay_df[list(DECAY_REQUIRED_COLS)].isna().any().any():
        raise ValueError("Decay table contains NaN/null values in required columns.")

    probs = decay_df[["pH", "pD", "pA"]].to_numpy(dtype=np.float64)
    if np.isnan(probs).any() or np.isinf(probs).any():
        raise ValueError("Decay probabilities contain NaN or Inf.")
    if (probs < 0.0).any() or (probs > 1.0).any():
        raise ValueError("Decay probabilities must lie in [0, 1].")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-6, rtol=0.0):
        raise ValueError("Decay probability rows do not sum to 1 within 1e-6.")

    if set(decay_df["cutoff_season"].unique()) != {str(cutoff_season)}:
        raise ValueError(
            f"Expected unique cutoff_season '{cutoff_season}', got {decay_df['cutoff_season'].unique().tolist()}"
        )
    if set(decay_df["season"].unique()) != set(target_seasons):
        raise ValueError(
            f"Decay target seasons {sorted(decay_df['season'].unique())} != expected {list(target_seasons)}"
        )

    c_idx = ALL_TIMELINE_SEASONS.index(str(cutoff_season))
    expected_ids_by_season = {
        str(s): set(grp["match_id"])
        for s, grp in matches_core[matches_core["season"].isin(target_seasons)].groupby("season")
    }

    for (m_name, k_name), mk_grp in decay_df.groupby(["model", "kernel"]):
        if set(mk_grp["season"].unique()) != set(target_seasons):
            raise ValueError(f"Decay series ({m_name}, {k_name}) does not cover all target seasons.")
        for t_s in target_seasons:
            s_grp = mk_grp[mk_grp["season"] == t_s]
            exp_h = ALL_TIMELINE_SEASONS.index(str(t_s)) - c_idx
            h_vals = s_grp["horizon"].unique()
            if len(h_vals) != 1 or int(h_vals[0]) != exp_h:
                raise ValueError(
                    f"Horizon mismatch for ({m_name}, {k_name}) on {t_s}: got {h_vals.tolist()}, expected [{exp_h}]"
                )
            if s_grp["match_id"].duplicated().any():
                raise ValueError(f"Duplicate match_ids in decay series ({m_name}, {k_name}) on {t_s}.")
            if set(s_grp["match_id"]) != expected_ids_by_season[str(t_s)]:
                raise ValueError(f"Incomplete match coverage in decay series ({m_name}, {k_name}) on {t_s}.")


def resolve_season_range(
    start_season: str | None,
    end_season: str | None,
    dry_run: bool,
) -> tuple[list[str], str]:
    """
    Resolve the ordered target season list and the immediately preceding decay cutoff season.
    """
    if start_season is None and end_season is None:
        seasons = list(DEV_SEASONS) if dry_run else list(FINAL_TEST_SEASONS)
    else:
        s_start = start_season or (DEV_SEASONS[0] if dry_run else FINAL_TEST_SEASONS[0])
        s_end = end_season or (DEV_SEASONS[-1] if dry_run else FINAL_TEST_SEASONS[-1])
        if s_start not in ALL_TIMELINE_SEASONS or s_end not in ALL_TIMELINE_SEASONS:
            raise ValueError(f"Unknown season in range [{s_start}, {s_end}].")
        i0 = ALL_TIMELINE_SEASONS.index(s_start)
        i1 = ALL_TIMELINE_SEASONS.index(s_end)
        if i0 > i1 or i0 == 0:
            raise ValueError(f"Invalid season range [{s_start}, {s_end}].")
        seasons = list(ALL_TIMELINE_SEASONS[i0 : i1 + 1])

    first_idx = ALL_TIMELINE_SEASONS.index(seasons[0])
    cutoff_season = ALL_TIMELINE_SEASONS[first_idx - 1]
    return seasons, cutoff_season


def run_final_pipeline(
    target_seasons: Sequence[str] | None = None,
    dry_run: bool = False,
    rerun_after_bug: bool = False,
    core_path: str | Path = CORE_PATH,
    features_path: str | Path = FEATURES_PATH,
    models_config_path: str | Path = MODELS_YAML,
    base_learners_path: str | Path = BASE_LEARNERS_YAML,
    chosen_kernels_path: str | Path = CHOSEN_KERNELS_YAML,
    base_wf_hist_path: str | Path = BASE_WF_HIST_PATH,
    ladder_hist_path: str | Path = LADDER_HIST_PATH,
    manifest_path: str | Path = MANIFEST_YAML,
    predictions_dir: str | Path = "data/predictions",
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    """
    Execute the complete Phase 7 walk-forward and frozen-decay prediction pipeline on
    `target_seasons` (either dry-run development seasons or locked final-test seasons).
    """
    t0_total = time.perf_counter()

    if target_seasons is None:
        seasons_list, cutoff_season = resolve_season_range(None, None, dry_run=dry_run)
    else:
        seasons_list = list(target_seasons)
        first_idx = ALL_TIMELINE_SEASONS.index(seasons_list[0])
        cutoff_season = ALL_TIMELINE_SEASONS[first_idx - 1]

    # Step 1: Enforce all pre-execution guards BEFORE reading any data
    guard_meta = verify_final_test_guards(
        target_seasons=seasons_list,
        dry_run=dry_run,
        rerun_after_bug=rerun_after_bug,
        repo_root=repo_root,
        manifest_path=manifest_path,
        predictions_dir=predictions_dir,
    )

    prefix = "dryrun" if dry_run else "final"
    pred_dir = Path(predictions_dir)
    pred_dir.mkdir(parents=True, exist_ok=True)

    base_out_path = pred_dir / f"{prefix}_base.parquet"
    ladder_out_path = pred_dir / f"{prefix}_ladder.parquet"
    cal_out_path = pred_dir / f"{prefix}_calibrated.parquet"
    decay_out_path = pred_dir / f"{prefix}_decay.parquet"

    matches_core = pd.read_parquet(core_path)
    features_df = pd.read_parquet(features_path)
    with open(models_config_path, "r", encoding="utf-8") as f:
        models_cfg = yaml.safe_load(f)

    base_learners = load_base_learners_config(
        base_learners_path=base_learners_path,
        chosen_kernels_path=chosen_kernels_path,
        models_path=models_config_path,
    )

    # Build the 9 (model, kernel, hyperparameters) specifications required by Step 2:
    # - 5 locked base learners with their chosen kernels
    # - Dixon-Coles with full_uniform (for H3 & H5a)
    # - Logistic Regression, Random Forest, LightGBM with exp_h1 (for H4)
    base_specs: list[tuple[str, str, dict[str, Any]]] = []
    for m_name in BASE_LEARNER_ORDER:
        spec = base_learners[m_name]
        base_specs.append((m_name, str(spec["kernel"]), dict(spec["hyperparameters"])))

    extra_kernel_models = [
        ("dixon_coles", "full_uniform"),
        ("logistic_regression", "exp_h1"),
        ("random_forest", "exp_h1"),
        ("lightgbm", "exp_h1"),
    ]
    existing_mk = {(m, k) for m, k, _ in base_specs}
    for m_name, k_name in extra_kernel_models:
        if (m_name, k_name) not in existing_mk:
            raw_hp = models_cfg[m_name]["by_kernel"][k_name]
            clean_hp = {k: v for k, v in raw_hp.items() if not k.startswith("best_pre_dev_")}
            base_specs.append((m_name, k_name, clean_hp))
            existing_mk.add((m_name, k_name))

    # 1. Produce walk-forward base predictions for all 9 (model, kernel) series across target_seasons.
    # Crucial anti-leakage guarantee: before passing `test_df` of target season `s` into any model,
    # strip outcome columns (FTHG, FTAG, FTR) for all models except sequential Date-grouped Elo,
    # and for Elo mask each Date group inside EloModel._run_elo_sequence.
    print(f"[{prefix.upper()}] Step 1: Generating walk-forward base predictions for {seasons_list}...")
    base_frames: list[pd.DataFrame] = []
    for s in seasons_list:
        tr_idx = train_indices(matches_core, s)
        train_df = matches_core.iloc[tr_idx].copy()
        test_df_full = matches_core[matches_core["season"] == s].copy()
        # Strip FTHG, FTAG, FTR for non-Elo models so target outcomes cannot even be accessed
        test_df_no_outcomes = test_df_full.drop(columns=["FTHG", "FTAG", "FTR"]).copy()

        for m_name, k_name, hp in base_specs:
            te_input = test_df_full if m_name == "elo" else test_df_no_outcomes
            probs = fit_and_predict_base_learner(
                model_name=m_name,
                kernel=k_name,
                hyperparameters=hp,
                train_df=train_df,
                test_df=te_input,
                target_season=s,
                matches_core=matches_core,
                features_df=features_df,
                models_config_path=models_config_path,
            )
            base_frames.append(pd.DataFrame({
                "season": test_df_full["season"].to_numpy(),
                "match_id": test_df_full["match_id"].to_numpy(),
                "model": m_name,
                "kernel": k_name,
                "pH": probs[:, 0],
                "pD": probs[:, 1],
                "pA": probs[:, 2],
            }))

    base_df = pd.concat(base_frames, ignore_index=True)
    validate_predictions(base_df, matches_core=matches_core)
    base_df.to_parquet(base_out_path, index=False)

    # 2. Produce combiner ladder predictions (simple_average, weighted_vote, stack)
    # Meta-training for target season t uses all earlier seasons from 2008/09 up to t-1.
    print(f"[{prefix.upper()}] Step 2: Running combiner ladder across {seasons_list}...")
    hist_base_wf = pd.read_parquet(base_wf_hist_path)

    # Extract only the 5 locked base learners from the newly generated base_df
    locked_mk_set = {(m, str(base_learners[m]["kernel"])) for m in BASE_LEARNER_ORDER}
    current_locked_base = base_df[
        base_df.apply(lambda r: (r["model"], r["kernel"]) in locked_mk_set, axis=1)
    ].copy()

    # Combine historical pre-target seasons (from base_walkforward.parquet) with current run's base predictions
    prior_hist_base = hist_base_wf[~hist_base_wf["season"].isin(seasons_list)].copy()
    combined_base_pool = pd.concat([prior_hist_base, current_locked_base], ignore_index=True)

    ladder_frames: list[pd.DataFrame] = []
    vote_weights_by_season: list[dict[str, Any]] = []
    stack_c_by_season: list[dict[str, Any]] = []

    avail_base_seasons = sorted(str(s) for s in combined_base_pool["season"].unique())
    for t_season in seasons_list:
        meta_seasons = [s for s in avail_base_seasons if "2008/09" <= s < str(t_season)]
        meta_matches = matches_core[matches_core["season"].isin(meta_seasons)].copy()
        target_matches_no_outcomes = (
            matches_core[matches_core["season"] == t_season]
            .drop(columns=["FTHG", "FTAG", "FTR"])
            .copy()
        )
        verified_meta_seasons = verify_strict_meta_temporal_split(
            meta_matches, target_matches_no_outcomes, target_season=t_season
        )

        meta_preds = combined_base_pool[combined_base_pool["season"].isin(verified_meta_seasons)]
        target_preds = current_locked_base[current_locked_base["season"] == t_season]

        meta_tensor = extract_learner_prob_tensor(meta_preds, meta_matches)
        target_tensor = extract_learner_prob_tensor(target_preds, target_matches_no_outcomes)
        y_meta = meta_matches["FTR"].to_numpy(dtype=str)
        meta_season_col = meta_matches["season"].to_numpy(dtype=str)

        # a) simple_average
        avg_comb = SimpleAverageCombiner().fit(meta_tensor, y_meta, meta_seasons=verified_meta_seasons)
        p_avg = avg_comb.predict_proba(target_tensor)
        ladder_frames.append(pd.DataFrame({
            "season": target_matches_no_outcomes["season"].to_numpy(),
            "match_id": target_matches_no_outcomes["match_id"].to_numpy(),
            "model": "ensemble",
            "kernel": "simple_average",
            "pH": p_avg[:, 0],
            "pD": p_avg[:, 1],
            "pA": p_avg[:, 2],
        }))

        # b) weighted_vote
        vote_comb = WeightedVoteCombiner(l2_penalty=DEFAULT_VOTE_L2_PENALTY).fit(
            meta_tensor, y_meta, meta_seasons=verified_meta_seasons
        )
        p_vote = vote_comb.predict_proba(target_tensor)
        ladder_frames.append(pd.DataFrame({
            "season": target_matches_no_outcomes["season"].to_numpy(),
            "match_id": target_matches_no_outcomes["match_id"].to_numpy(),
            "model": "ensemble",
            "kernel": "weighted_vote",
            "pH": p_vote[:, 0],
            "pD": p_vote[:, 1],
            "pA": p_vote[:, 2],
        }))
        w_rec: dict[str, Any] = {
            "target_season": t_season,
            "meta_range": f"{verified_meta_seasons[0]}–{verified_meta_seasons[-1]}",
            "n_meta_matches": len(meta_matches),
        }
        for m_name in BASE_LEARNER_ORDER:
            w_rec[m_name] = float(vote_comb.weights_dict_[m_name])
        vote_weights_by_season.append(w_rec)

        # c) stack
        stack_comb = StackingCombiner(c_grid=STACK_C_GRID).fit(
            meta_tensor, y_meta, meta_seasons_per_row=meta_season_col
        )
        p_stack = stack_comb.predict_proba(target_tensor)
        ladder_frames.append(pd.DataFrame({
            "season": target_matches_no_outcomes["season"].to_numpy(),
            "match_id": target_matches_no_outcomes["match_id"].to_numpy(),
            "model": "ensemble",
            "kernel": "stack",
            "pH": p_stack[:, 0],
            "pD": p_stack[:, 1],
            "pA": p_stack[:, 2],
        }))
        stack_c_by_season.append({
            "target_season": t_season,
            "inner_val_season": verified_meta_seasons[-1],
            "n_meta_matches": len(meta_matches),
            "chosen_C": float(stack_comb.chosen_C_),
        })

    ladder_df = pd.concat(ladder_frames, ignore_index=True)
    validate_predictions(ladder_df, matches_core=matches_core)
    ladder_df.to_parquet(ladder_out_path, index=False)

    # 3. Produce temperature-scaled headline predictions (meta-training from 2010/11 up to t-1)
    print(f"[{prefix.upper()}] Step 3: Fitting walk-forward temperature scaling across {seasons_list}...")
    hist_ladder = pd.read_parquet(ladder_hist_path)
    hist_headline = hist_ladder[
        (hist_ladder["model"] == "ensemble")
        & (hist_ladder["kernel"] == "simple_average")
        & (~hist_ladder["season"].isin(seasons_list))
    ].copy()
    curr_headline = ladder_df[
        (ladder_df["model"] == "ensemble") & (ladder_df["kernel"] == "simple_average")
    ].copy()
    combined_headline_pool = pd.concat([hist_headline, curr_headline], ignore_index=True)
    avail_cal_seasons = sorted(str(s) for s in combined_headline_pool["season"].unique())

    cal_frames: list[pd.DataFrame] = []
    temp_by_season: list[dict[str, Any]] = []
    for t_season in seasons_list:
        cal_prior_seasons = [s for s in avail_cal_seasons if "2010/11" <= s < str(t_season)]
        meta_matches = matches_core[matches_core["season"].isin(cal_prior_seasons)].copy()
        target_matches_no_outcomes = (
            matches_core[matches_core["season"] == t_season]
            .drop(columns=["FTHG", "FTAG", "FTR"])
            .copy()
        )
        verified_cal_prior = verify_strict_meta_temporal_split(
            meta_matches, target_matches_no_outcomes, target_season=t_season
        )

        meta_h_preds = meta_matches[["match_id", "season", "FTR"]].merge(
            combined_headline_pool[combined_headline_pool["season"].isin(verified_cal_prior)][
                ["match_id", "pH", "pD", "pA"]
            ],
            on="match_id",
        )
        target_h_preds = target_matches_no_outcomes[["match_id", "season"]].merge(
            curr_headline[curr_headline["season"] == t_season][["match_id", "pH", "pD", "pA"]],
            on="match_id",
        )

        scaler = TemperatureScaler().fit(
            meta_h_preds[["pH", "pD", "pA"]].to_numpy(dtype=np.float64),
            meta_h_preds["FTR"].to_numpy(dtype=str),
            meta_seasons=verified_cal_prior,
        )
        p_cal = scaler.predict_proba(
            target_h_preds[["pH", "pD", "pA"]].to_numpy(dtype=np.float64)
        )
        cal_frames.append(pd.DataFrame({
            "season": target_h_preds["season"].to_numpy(),
            "match_id": target_h_preds["match_id"].to_numpy(),
            "model": "ensemble",
            "kernel": "simple_average_temp",
            "pH": p_cal[:, 0],
            "pD": p_cal[:, 1],
            "pA": p_cal[:, 2],
            "temperature": float(scaler.temperature_),
        }))
        temp_by_season.append({
            "target_season": t_season,
            "meta_seasons_range": f"{verified_cal_prior[0]}–{verified_cal_prior[-1]}",
            "n_meta_matches": len(meta_h_preds),
            "temperature": round(float(scaler.temperature_), 6),
        })

    cal_df = pd.concat(cal_frames, ignore_index=True)
    validate_predictions(cal_df, matches_core=matches_core)
    cal_df.to_parquet(cal_out_path, index=False)

    # 4. Produce frozen-cutoff decay predictions from `cutoff_season` across horizons h = 1..len(seasons_list)
    # for all 5 base learners and both Dixon-Coles kernels (exp_h1 and full_uniform).
    print(f"[{prefix.upper()}] Step 4: Running frozen-cutoff decay from {cutoff_season} across {seasons_list}...")
    decay_model_specs: list[tuple[str, str]] = [
        ("dixon_coles", str(base_learners["dixon_coles"]["kernel"])),
        ("dixon_coles", "full_uniform"),
        ("elo", "none"),
        ("logistic_regression", str(base_learners["logistic_regression"]["kernel"])),
        ("random_forest", str(base_learners["random_forest"]["kernel"])),
        ("lightgbm", str(base_learners["lightgbm"]["kernel"])),
    ]

    first_target_season = seasons_list[0]
    tr_cutoff_idx = train_indices(matches_core, first_target_season)
    cutoff_train_df = matches_core.iloc[tr_cutoff_idx].copy()
    c_idx_timeline = ALL_TIMELINE_SEASONS.index(cutoff_season)

    decay_frames: list[pd.DataFrame] = []
    for m_name, k_name in decay_model_specs:
        w_cutoff = (
            None
            if k_name == "none"
            else compute_kernel_weights(
                cutoff_train_df, first_target_season, k_name, full_df=matches_core
            )
        )
        frozen_model = fit_frozen_model_at_cutoff(
            model_name=m_name,
            kernel=k_name,
            train_df=cutoff_train_df,
            sample_weight=w_cutoff,
            models_cfg=models_cfg,
            features_df=features_df,
            models_config_path=models_config_path,
        )

        for t_season in seasons_list:
            horizon = ALL_TIMELINE_SEASONS.index(t_season) - c_idx_timeline
            # Strip FTHG, FTAG, FTR completely so frozen models never see post-cutoff outcomes
            te_no_outcomes = (
                matches_core[matches_core["season"] == t_season]
                .drop(columns=["FTHG", "FTAG", "FTR"])
                .copy()
            )
            p_dec = frozen_model.predict_proba(te_no_outcomes)
            decay_frames.append(pd.DataFrame({
                "season": te_no_outcomes["season"].to_numpy(),
                "match_id": te_no_outcomes["match_id"].to_numpy(),
                "model": m_name,
                "kernel": k_name,
                "cutoff_season": cutoff_season,
                "horizon": int(horizon),
                "pH": p_dec[:, 0],
                "pD": p_dec[:, 1],
                "pA": p_dec[:, 2],
            }))

    decay_df = pd.concat(decay_frames, ignore_index=True)
    validate_single_cutoff_decay_predictions(
        decay_df,
        matches_core=matches_core,
        cutoff_season=cutoff_season,
        target_seasons=seasons_list,
    )
    decay_df.to_parquet(decay_out_path, index=False)

    total_runtime = time.perf_counter() - t0_total
    print(
        f"[{prefix.upper()}] Completed in {total_runtime:.2f}s:\n"
        f"  base:       {base_out_path} ({len(base_df):,} rows)\n"
        f"  ladder:     {ladder_out_path} ({len(ladder_df):,} rows)\n"
        f"  calibrated: {cal_out_path} ({len(cal_df):,} rows)\n"
        f"  decay:      {decay_out_path} ({len(decay_df):,} rows)"
    )

    return {
        "prefix": prefix,
        "dry_run": dry_run,
        "target_seasons": seasons_list,
        "cutoff_season": cutoff_season,
        "guard_meta": guard_meta,
        "base_path": base_out_path,
        "ladder_path": ladder_out_path,
        "calibrated_path": cal_out_path,
        "decay_path": decay_out_path,
        "vote_weights_by_season": vote_weights_by_season,
        "stack_c_by_season": stack_c_by_season,
        "temp_by_season": temp_by_season,
        "total_runtime": total_runtime,
    }


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Run Phase 7 final-test or dry-run evaluation pipeline."
    )
    parser.add_argument(
        "--start-season",
        type=str,
        default=None,
        help="First target season (default: 2013/14 for --dry-run, 2018/19 for final test).",
    )
    parser.add_argument(
        "--end-season",
        type=str,
        default=None,
        help="Last target season (default: 2017/18 for --dry-run, 2025/26 for final test).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run on development seasons (2013/14 to 2017/18) writing dryrun_*.parquet.",
    )
    parser.add_argument(
        "--rerun-after-bug",
        action="store_true",
        help="Allow overwriting final_*.parquet only when repeating after a documented bug.",
    )
    args = parser.parse_args(argv)

    seasons_list, _ = resolve_season_range(
        args.start_season, args.end_season, dry_run=bool(args.dry_run)
    )
    return run_final_pipeline(
        target_seasons=seasons_list,
        dry_run=bool(args.dry_run),
        rerun_after_bug=bool(args.rerun_after_bug),
    )


if __name__ == "__main__":
    main()
