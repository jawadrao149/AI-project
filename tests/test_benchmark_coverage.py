"""
Synthetic unit tests for benchmark coverage handling, strict vs partial missingness rules,
post-2019/20 season eligibility, SHA-256 final-prediction hash verification, and the
"Deviations from Protocol" report section (`tests/test_benchmark_coverage.py`).

All tests use purely synthetic in-memory DataFrames and temporary files in `tmp_path`
without touching real final-test outcomes or `data/predictions/final_*.parquet`.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.evaluation.benchmarks import (
    BOOKMAKER_COLUMNS,
    get_bookmaker_benchmark,
)
from src.experiments.report_final import (
    FINAL_PREDICTION_FILENAMES,
    get_eligible_benchmark_seasons,
    render_deviations_from_protocol_section,
    verify_final_prediction_hashes,
)
from src.experiments.run_final import compute_file_sha256


def _make_synthetic_benchmark_df() -> pd.DataFrame:
    """
    Build a synthetic 12-match dataset spanning 3 seasons (`2018/19`, `2019/20`, `2025/26`,
    4 matches per season) with valid positive decimal odds for Bet365, Pinnacle, Market_Avg,
    Market_Avg_Closing, Bet365_Closing, and Betbrain_Avg.
    """
    seasons = ["2018/19"] * 4 + ["2019/20"] * 4 + ["2025/26"] * 4
    match_ids = [f"SYNTH_{i:02d}" for i in range(len(seasons))]
    df = pd.DataFrame({
        "match_id": match_ids,
        "season": seasons,
        "B365H": 2.10,
        "B365D": 3.40,
        "B365A": 3.50,
        "PSH": 2.15,
        "PSD": 3.45,
        "PSA": 3.55,
        "AvgH": 2.12,
        "AvgD": 3.42,
        "AvgA": 3.52,
        "AvgCH": 2.08,
        "AvgCD": 3.44,
        "AvgCA": 3.58,
        "B365CH": 2.05,
        "B365CD": 3.40,
        "B365CA": 3.60,
        "BbAvH": 2.11,
        "BbAvD": 3.41,
        "BbAvA": 3.51,
    })
    # Market_Avg, Market_Avg_Closing, and Bet365_Closing are absent in 2018/19
    mask_1819 = df["season"] == "2018/19"
    for col in ("AvgH", "AvgD", "AvgA", "AvgCH", "AvgCD", "AvgCA", "B365CH", "B365CD", "B365CA"):
        df.loc[mask_1819, col] = np.nan
    # Pinnacle is missing 2 of the 4 matches in 2025/26
    df.loc[df["match_id"].isin(["SYNTH_10", "SYNTH_11"]), ["PSH", "PSD", "PSA"]] = np.nan
    return df


def test_partial_pinnacle_coverage_handled_by_intersection_with_correct_counts() -> None:
    """
    Partial Pinnacle coverage is handled by intersection when `allow_missing=True`,
    returning only the covered matches with accurate total and per-season counts,
    while strict mode (`allow_missing=False`) raises ValueError.
    """
    df = _make_synthetic_benchmark_df()
    target_seasons = ["2018/19", "2019/20", "2025/26"]

    # Default strict call raises ValueError on the 2 missing 2025/26 rows
    with pytest.raises(ValueError, match="missing odds rows"):
        get_bookmaker_benchmark("Pinnacle", seasons=target_seasons, df=df)

    # Partial-allowed call returns the exact 10 covered matches (4 + 4 + 2)
    pin_df = get_bookmaker_benchmark("Pinnacle", seasons=target_seasons, df=df, allow_missing=True)
    assert len(pin_df) == 10
    counts_by_season = pin_df.groupby("season").size().to_dict()
    assert counts_by_season == {"2018/19": 4, "2019/20": 4, "2025/26": 2}
    assert "SYNTH_10" not in set(pin_df["match_id"])
    assert "SYNTH_11" not in set(pin_df["match_id"])
    np.testing.assert_allclose(
        pin_df[["pH", "pD", "pA"]].sum(axis=1).to_numpy(),
        np.ones(len(pin_df)),
        atol=1e-12,
    )


def test_bet365_with_one_missing_row_always_raises() -> None:
    """
    Bet365 pre-match stays strict: a single missing odds value raises ValueError
    both by default and even if `allow_missing=True` is passed.
    """
    df = _make_synthetic_benchmark_df()
    df.loc[0, "B365D"] = np.nan

    with pytest.raises(ValueError, match="missing odds rows"):
        get_bookmaker_benchmark("Bet365", seasons=["2018/19", "2019/20"], df=df)

    with pytest.raises(ValueError, match="missing odds rows"):
        get_bookmaker_benchmark("Bet365", seasons=["2018/19", "2019/20"], df=df, allow_missing=True)


def test_zero_or_negative_odds_raise_for_every_benchmark() -> None:
    """
    Zero or negative odds in any present row raise ValueError for every benchmark in
    BOOKMAKER_COLUMNS, regardless of whether `allow_missing` is False or True.
    """
    base_df = _make_synthetic_benchmark_df()
    # Make all rows non-null so we can test each benchmark cleanly
    for col_tuple in BOOKMAKER_COLUMNS.values():
        for c in col_tuple:
            base_df[c] = 2.50

    for bm_name, (h_col, d_col, a_col) in BOOKMAKER_COLUMNS.items():
        # Test zero odds
        df_zero = base_df.copy()
        df_zero.loc[3, h_col] = 0.0
        with pytest.raises(ValueError, match="positive"):
            get_bookmaker_benchmark(bm_name, df=df_zero, allow_missing=False)
        with pytest.raises(ValueError, match="positive"):
            get_bookmaker_benchmark(bm_name, df=df_zero, allow_missing=True)

        # Test negative odds (even when another row has NaN and allow_missing=True)
        df_neg = base_df.copy()
        df_neg.loc[1, d_col] = np.nan
        df_neg.loc[5, a_col] = -1.50
        with pytest.raises(ValueError, match="positive"):
            get_bookmaker_benchmark(bm_name, df=df_neg, allow_missing=True)


def test_market_avg_and_closing_not_requested_for_2018_19() -> None:
    """
    Market_Avg, Market_Avg_Closing, and Bet365_Closing apply from 2019/20 onward only
    and are excluded from `2018/19` by `get_eligible_benchmark_seasons`. If any row from
    `2019/20` onward is incomplete, `allow_missing=True` filters to the covered intersection
    and reports the exact covered count.
    """
    target_seasons = ["2018/19", "2019/20", "2025/26"]
    for bm_name in ("Market_Avg", "Market_Avg_Closing", "Bet365_Closing"):
        eligible = get_eligible_benchmark_seasons(bm_name, target_seasons)
        assert "2018/19" not in eligible
        assert eligible == ["2019/20", "2025/26"]

    df = _make_synthetic_benchmark_df()
    # Also drop one 2025/26 row from Market_Avg to verify intersection handling from 2019/20+
    df.loc[df["match_id"] == "SYNTH_09", "AvgA"] = np.nan
    eligible_ma = get_eligible_benchmark_seasons("Market_Avg", target_seasons)
    ma_preds = get_bookmaker_benchmark("Market_Avg", seasons=eligible_ma, df=df, allow_missing=True)
    assert "2018/19" not in set(ma_preds["season"])
    assert len(ma_preds) == 7  # 4 in 2019/20 + 3 in 2025/26


def test_hash_check_detects_modified_file_and_deviations_section_contains_comparison(
    tmp_path: Path,
) -> None:
    """
    `verify_final_prediction_hashes` verifies all 4 prediction files when unmodified,
    detects a modified temporary prediction file (`all_identical=False`), and
    `render_deviations_from_protocol_section` includes the recorded vs recomputed hash
    comparison and required protocol-deviation statements.
    """
    pred_dir = tmp_path / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    hash_lines: list[str] = []
    for idx, fname in enumerate(FINAL_PREDICTION_FILENAMES):
        fpath = pred_dir / fname
        fpath.write_bytes(f"synthetic_parquet_payload_{idx}_{fname}".encode("utf-8"))
        digest = compute_file_sha256(fpath)
        hash_lines.append(f"{digest}  data/predictions/{fname}")

    hashes_file = tmp_path / "final_prediction_hashes.txt"
    hashes_file.write_text("\n".join(hash_lines) + "\n", encoding="utf-8")

    # 1. Unmodified files: all_identical is True
    res_ok = verify_final_prediction_hashes(
        hashes_path=hashes_file,
        predictions_dir=pred_dir,
    )
    assert res_ok["all_identical"] is True
    assert len(res_ok["files"]) == 4
    assert all(f["identical"] is True for f in res_ok["files"])

    sec_ok_text = "\n".join(
        render_deviations_from_protocol_section(
            hash_verification=res_ok,
            pinnacle_n_covered=2870,
            pinnacle_n_total=3040,
        )
    )
    assert "Deviations from Protocol" in sec_ok_text
    assert "originally stopped on partial Pinnacle coverage" in sec_ok_text
    assert "dry run" in sec_ok_text
    assert "IDENTICAL" in sec_ok_text
    for f in res_ok["files"]:
        assert f["recorded_sha256"] in sec_ok_text
        assert f["recomputed_sha256"] in sec_ok_text

    # 2. Modify one temporary file (`final_ladder.parquet`) -> detected as mismatch
    (pred_dir / "final_ladder.parquet").write_bytes(b"TAMPERED_BYTES")
    res_tampered = verify_final_prediction_hashes(
        hashes_path=hashes_file,
        predictions_dir=pred_dir,
    )
    assert res_tampered["all_identical"] is False
    by_name = {f["filename"]: f for f in res_tampered["files"]}
    assert by_name["final_ladder.parquet"]["identical"] is False
    assert by_name["final_ladder.parquet"]["recorded_sha256"] != by_name["final_ladder.parquet"]["recomputed_sha256"]
    assert by_name["final_base.parquet"]["identical"] is True
    assert by_name["final_calibrated.parquet"]["identical"] is True
    assert by_name["final_decay.parquet"]["identical"] is True

    sec_tampered_text = "\n".join(
        render_deviations_from_protocol_section(
            hash_verification=res_tampered,
            pinnacle_n_covered=2870,
            pinnacle_n_total=3040,
        )
    )
    assert "NOT IDENTICAL (MISMATCH DETECTED)" in sec_tampered_text
    assert "**No (Mismatch)**" in sec_tampered_text
