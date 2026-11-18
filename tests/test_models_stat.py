"""
Unit, parameter-recovery, weighting, unseen-team, and anti-leakage tests for Phase 4a
statistical base models (Dixon-Coles and Elo with Ordered Logit).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy.special import gammaln
import yaml

from src.evaluation.walkforward import train_indices
from src.models.base import validate_predicted_probabilities
from src.models.dixon_coles import DixonColesModel
from src.models.elo import EloModel

CORE_PATH = Path("data/interim/matches_core.parquet")
SEED_PATH = Path("configs/seed.yaml")


@pytest.fixture(scope="session")
def seed() -> int:
    with open(SEED_PATH, "r", encoding="utf-8") as f:
        return int(yaml.safe_load(f)["seed"])


@pytest.fixture(scope="session")
def matches_core() -> pd.DataFrame:
    assert CORE_PATH.exists(), f"Missing {CORE_PATH}"
    return pd.read_parquet(CORE_PATH)


def test_output_shape_no_nan_and_simplex(matches_core: pd.DataFrame):
    """
    Verify both DixonColesModel and EloModel output (n, 3) probability arrays
    with no NaNs, values in [0, 1], and rows summing to 1.0.
    Also verify validate_predicted_probabilities rejects bad inputs.
    """
    # Use 2 seasons of training data and 1 target season for fast test execution
    tr_df = matches_core[matches_core["season"].isin(["2011/12", "2012/13"])]
    te_df = matches_core[matches_core["season"] == "2013/14"]

    for model in [DixonColesModel(), EloModel()]:
        model.fit(tr_df)
        probs = model.predict_proba(te_df)

        assert isinstance(probs, np.ndarray)
        assert probs.shape == (len(te_df), 3)
        assert not np.isnan(probs).any()
        assert not np.isinf(probs).any()
        assert (probs >= 0.0).all() and (probs <= 1.0).all()
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    # Helper validation checks
    with pytest.raises(ValueError, match="shape"):
        validate_predicted_probabilities(np.array([[0.5, 0.5]]))
    with pytest.raises(ValueError, match="NaN or Inf"):
        validate_predicted_probabilities(np.array([[np.nan, 0.5, 0.5]]))
    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_predicted_probabilities(np.array([[0.5, 0.5, 0.5]]))


def test_dixon_coles_parameter_recovery(seed: int):
    """
    Simulate 4,000 matches from known attack/defence strengths for 10 teams,
    fit Dixon-Coles, and assert recovered attack and defence strengths correlate
    above 0.9 with true parameters and home advantage gamma is within tolerance.
    """
    rng = np.random.default_rng(seed)
    n_teams = 10
    teams = [f"Club_{i:02d}" for i in range(n_teams)]

    true_a = np.linspace(-0.45, 0.45, n_teams)
    true_a = true_a - np.mean(true_a)
    true_d = rng.uniform(-0.35, 0.35, size=n_teams)
    true_d = true_d - np.mean(true_d)
    true_gamma = 0.28
    true_rho = -0.06

    n_matches = 4000
    max_g = 10
    goals = np.arange(max_g + 1, dtype=np.float64)
    log_fact = gammaln(goals + 1.0)

    records = []
    base_date = pd.Timestamp("2010-08-01")

    for m in range(n_matches):
        h_i = int(rng.integers(0, n_teams))
        a_i = int((h_i + rng.integers(1, n_teams)) % n_teams)

        lam_h = np.exp(true_gamma + true_a[h_i] - true_d[a_i])
        lam_a = np.exp(true_a[a_i] - true_d[h_i])

        pmf_h = np.exp(goals * np.log(lam_h) - lam_h - log_fact)
        pmf_a = np.exp(goals * np.log(lam_a) - lam_a - log_fact)
        grid = np.outer(pmf_h, pmf_a)
        grid[0, 0] *= 1.0 - lam_h * lam_a * true_rho
        grid[1, 0] *= 1.0 + lam_a * true_rho
        grid[0, 1] *= 1.0 + lam_h * true_rho
        grid[1, 1] *= 1.0 - true_rho
        grid = np.maximum(grid, 0.0)
        grid /= grid.sum()

        flat_idx = int(rng.choice(grid.size, p=grid.ravel()))
        hg, ag = divmod(flat_idx, max_g + 1)
        ftr = "H" if hg > ag else ("D" if hg == ag else "A")

        records.append({
            "match_id": f"SIM_{m:05d}",
            "season": "2010/11" if m < 2000 else "2011/12",
            "Date": base_date + pd.Timedelta(days=m // 5),
            "HomeTeam": teams[h_i],
            "AwayTeam": teams[a_i],
            "FTHG": hg,
            "FTAG": ag,
            "FTR": ftr,
        })

    sim_df = pd.DataFrame(records)
    model = DixonColesModel(l2_penalty=0.05).fit(sim_df)

    est_a = np.array([model.attack_[t] for t in teams])
    est_d = np.array([model.defence_[t] for t in teams])

    corr_a = float(np.corrcoef(true_a, est_a)[0, 1])
    corr_d = float(np.corrcoef(true_d, est_d)[0, 1])

    assert corr_a > 0.90, f"Attack strength correlation {corr_a:.4f} <= 0.90"
    assert corr_d > 0.90, f"Defence strength correlation {corr_d:.4f} <= 0.90"
    assert abs(model.gamma_ - true_gamma) < 0.08, (
        f"Recovered gamma {model.gamma_:.4f} too far from true {true_gamma:.4f}"
    )
    assert abs(np.mean(est_a)) < 1e-7, "Mean of attack strengths must be constrained to 0"


def test_models_leakage_invariance(matches_core: pd.DataFrame, seed: int):
    """
    Leakage test across 3 target seasons (2013/14, 2014/15, 2015/16):
    1. Perturb FTHG, FTAG, FTR of every match in the target season:
       - Dixon-Coles predictions for the entire season must be unchanged.
       - Elo predictions for the first match (and all opening-Date matches) must be unchanged.
    2. For Elo, pick target matches across the season (including multi-match dates) and
       perturb FTHG, FTAG, FTR of ALL matches with Date >= target match Date (including other
       matches on the same Date). Assert the prediction for the target match (and all matches
       on that Date) is strictly unchanged.
    """
    rng = np.random.default_rng(seed + 7)
    target_seasons = ["2013/14", "2014/15", "2015/16"]

    for s in target_seasons:
        # Use last 3 seasons before s for fast training
        tr_idx = train_indices(matches_core, s, window_seasons=3)
        tr_df = matches_core.iloc[tr_idx].copy()
        te_df = matches_core[matches_core["season"] == s].copy().reset_index(drop=True)

        dc = DixonColesModel().fit(tr_df)
        elo = EloModel().fit(tr_df)

        dc_orig = dc.predict_proba(te_df)
        elo_orig = elo.predict_proba(te_df)

        # 1. Perturb EVERY match in the target season
        te_all_pert = te_df.copy()
        n_te = len(te_all_pert)
        te_all_pert["FTHG"] = rng.integers(5, 20, size=n_te)
        te_all_pert["FTAG"] = rng.integers(5, 20, size=n_te)
        te_all_pert["FTR"] = rng.choice(["H", "D", "A"], size=n_te)

        dc_pert = dc.predict_proba(te_all_pert)
        assert np.allclose(dc_orig, dc_pert, atol=1e-12), (
            f"Dixon-Coles leaked target season outcomes in {s}"
        )

        elo_all_pert = elo.predict_proba(te_all_pert)
        first_date = te_df["Date"].min()
        first_date_mask = (te_df["Date"] == first_date).to_numpy()
        assert np.allclose(elo_orig[0], elo_all_pert[0], atol=1e-12), (
            f"Elo first match prediction changed in {s} when target season was perturbed"
        )
        assert np.allclose(elo_orig[first_date_mask], elo_all_pert[first_date_mask], atol=1e-12), (
            f"Elo opening-date predictions changed in {s} when target season was perturbed"
        )

        # 2. Extended Elo same-date and future-date perturbation test
        # Pick 5 distinct dates in the season (including multi-match Saturdays)
        date_counts = te_df["Date"].value_counts()
        multi_match_dates = sorted(date_counts[date_counts >= 5].index.tolist())
        sample_dates = [
            multi_match_dates[0],
            multi_match_dates[len(multi_match_dates) // 3],
            multi_match_dates[2 * len(multi_match_dates) // 3],
            multi_match_dates[-1],
            te_df["Date"].max(),
        ]

        for target_date in sample_dates:
            te_cut_pert = te_df.copy()
            # Perturb ALL matches with Date >= target_date (including all matches on target_date!)
            ge_mask = te_cut_pert["Date"] >= target_date
            n_ge = int(ge_mask.sum())
            te_cut_pert.loc[ge_mask, "FTHG"] = rng.integers(7, 25, size=n_ge)
            te_cut_pert.loc[ge_mask, "FTAG"] = rng.integers(7, 25, size=n_ge)
            te_cut_pert.loc[ge_mask, "FTR"] = rng.choice(["H", "D", "A"], size=n_ge)

            elo_cut_pert = elo.predict_proba(te_cut_pert)

            # Every match with Date <= target_date (including all matches on target_date)
            # must have strictly unchanged predictions!
            le_mask = (te_df["Date"] <= target_date).to_numpy()
            assert np.allclose(elo_orig[le_mask], elo_cut_pert[le_mask], atol=1e-12), (
                f"Elo leaked same-date or future outcomes on Date {target_date} in season {s}"
            )


def test_dixon_coles_sample_weighting(matches_core: pd.DataFrame):
    """
    Weighting test:
    1. Dixon-Coles with all weights equal to 1 gives the exact same result as sample_weight=None.
    2. A model fitted with weights that zero out old seasons matches a model fitted only on recent seasons.
    """
    four_seasons = ["2009/10", "2010/11", "2011/12", "2012/13"]
    recent_two = ["2011/12", "2012/13"]

    df_four = matches_core[matches_core["season"].isin(four_seasons)].copy().reset_index(drop=True)
    df_recent = matches_core[matches_core["season"].isin(recent_two)].copy().reset_index(drop=True)
    te_df = matches_core[matches_core["season"] == "2013/14"].copy()

    # 1. All weights = 1 vs sample_weight = None
    m_none = DixonColesModel().fit(df_recent, sample_weight=None)
    m_ones = DixonColesModel().fit(df_recent, sample_weight=np.ones(len(df_recent)))

    p_none = m_none.predict_proba(te_df)
    p_ones = m_ones.predict_proba(te_df)

    assert np.allclose(p_none, p_ones, atol=1e-10)
    assert np.isclose(m_none.gamma_, m_ones.gamma_, atol=1e-8)
    assert np.isclose(m_none.rho_, m_ones.rho_, atol=1e-8)

    # 2. Zeroing out old seasons (2009/10 and 2010/11) vs fitting only on 2011/12 and 2012/13
    w_zero_old = df_four["season"].isin(recent_two).astype(np.float64).to_numpy()
    m_zeroed = DixonColesModel().fit(df_four, sample_weight=w_zero_old)
    p_zeroed = m_zeroed.predict_proba(te_df)

    assert np.allclose(p_none, p_zeroed, atol=1e-10)
    assert np.isclose(m_none.gamma_, m_zeroed.gamma_, atol=1e-8)
    assert np.isclose(m_none.rho_, m_zeroed.rho_, atol=1e-8)
    assert set(m_none.teams_) == set(m_zeroed.teams_)


def test_unseen_team_handling(matches_core: pd.DataFrame):
    """
    Unseen team test: a team absent from training does not crash prediction and returns valid probabilities.
    """
    tr_df = matches_core[matches_core["season"].isin(["2011/12", "2012/13"])].copy()
    future_date = tr_df["Date"].max() + pd.Timedelta(days=30)

    synthetic_matches = pd.DataFrame([
        {
            "match_id": "SYN_1",
            "season": "2013/14",
            "Date": future_date,
            "HomeTeam": "Unseen_Promoted_FC",
            "AwayTeam": "Arsenal",
            "FTHG": 0,
            "FTAG": 0,
            "FTR": "D",
        },
        {
            "match_id": "SYN_2",
            "season": "2013/14",
            "Date": future_date,
            "HomeTeam": "Chelsea",
            "AwayTeam": "Another_New_Club_United",
            "FTHG": 0,
            "FTAG": 0,
            "FTR": "D",
        },
        {
            "match_id": "SYN_3",
            "season": "2013/14",
            "Date": future_date + pd.Timedelta(days=7),
            "HomeTeam": "Unseen_Promoted_FC",
            "AwayTeam": "Another_New_Club_United",
            "FTHG": 0,
            "FTAG": 0,
            "FTR": "D",
        },
    ])

    for model in [DixonColesModel(), EloModel()]:
        model.fit(tr_df)
        probs = model.predict_proba(synthetic_matches)
        assert probs.shape == (3, 3)
        assert not np.isnan(probs).any()
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
        assert (probs > 0.0).all() and (probs < 1.0).all()
