"""
Elo rating system paired with an Ordered Logit outcome probability mapping.

Model specification:
- Initial rating: 1500.0 for teams in the inaugural training season. For unseen (newly promoted)
  teams appearing in subsequent seasons, their initial rating is the average rating of the three
  lowest-rated teams from the preceding season (derived strictly from earlier dates).
- Between-season regression: at the start of each new season, existing team ratings are regressed
  toward the league mean rating by fraction `season_regression` in [0, 1]:
      R_team <- (1 - season_regression) * R_team + season_regression * mean(R)
- Sequential date-grouped updating:
  Matches are processed in chronological `Date` groups. Every match on a given `Date` is predicted
  using strictly pre-Date ratings BEFORE any match outcome from that `Date` updates ratings.
  After all pre-match rating differences on `Date` D are computed:
      d = (R_home - R_away) + home_advantage
      E_home = 1 / (1 + 10 ** (-d / 400))
      R_home <- R_home + K * (S_home - E_home)
      R_away <- R_away - K * (S_home - E_home)
  where S_home is 1.0 (home win), 0.5 (draw), or 0.0 (away win).
- Ordered logit probability mapping:
      P(Away)         = sigmoid(theta1 - beta * d)
      P(Away or Draw) = sigmoid(theta2 - beta * d),  with theta1 < theta2
      P(Home)         = 1 - P(Away or Draw)
  Fitted by maximum likelihood on training matches' pre-match rating differences and kept fixed
  throughout the target prediction season.
- Note on sample weights: per project locked decisions, Elo is tuned through its K-factor and
  has no sample-weight kernel; `sample_weight` in `fit()` is ignored.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
import yaml

from src.config.splits import DEV_SEASONS, FINAL_TEST_SEASONS, assert_selection_allowed
from src.evaluation.metrics import ranked_probability_score
from src.evaluation.walkforward import train_indices
from src.models.base import MatchModel, validate_predicted_probabilities

MODELS_CONFIG_PATH = Path("configs/models.yaml")
PRE_DEV_TUNE_SEASONS: tuple[str, ...] = (
    "2008/09",
    "2009/10",
    "2010/11",
    "2011/12",
    "2012/13",
)


def load_elo_config(config_path: str | Path = MODELS_CONFIG_PATH) -> dict[str, float]:
    """
    Load tuned Elo hyperparameters from configs/models.yaml if available,
    otherwise return sensible defaults.
    """
    p = Path(config_path)
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        elo_cfg = data.get("elo", {})
        if all(k in elo_cfg for k in ("k_factor", "home_advantage", "season_regression")):
            return {
                "k_factor": float(elo_cfg["k_factor"]),
                "home_advantage": float(elo_cfg["home_advantage"]),
                "season_regression": float(elo_cfg["season_regression"]),
            }
    return {
        "k_factor": 20.0,
        "home_advantage": 70.0,
        "season_regression": 0.2,
    }


class EloModel(MatchModel):
    """
    Elo rating model with ordered logit probability mapping.

    Note: Elo has no sample-weight kernel. The `sample_weight` argument in `fit()`
    is accepted for interface compatibility and ignored.
    """

    name: str = "elo"

    def __init__(
        self,
        k_factor: float | None = None,
        home_advantage: float | None = None,
        season_regression: float | None = None,
        initial_rating: float = 1500.0,
        freeze_in_season: bool = False,
        config_path: str | Path = MODELS_CONFIG_PATH,
    ) -> None:
        cfg = load_elo_config(config_path)
        self.k_factor = float(cfg["k_factor"] if k_factor is None else k_factor)
        self.home_advantage = float(
            cfg["home_advantage"] if home_advantage is None else home_advantage
        )
        self.season_regression = float(
            cfg["season_regression"] if season_regression is None else season_regression
        )
        self.initial_rating = float(initial_rating)
        self.freeze_in_season = bool(freeze_in_season)
        if self.freeze_in_season:
            self.name = "elo_frozen"

        self.ratings_: dict[str, float] = {}
        self.last_season_: str | None = None
        self.last_season_teams_: set[str] = set()
        self.fallback_rating_: float = self.initial_rating
        self.beta_: float = 0.005
        self.theta1_: float = -0.9
        self.theta2_: float = 0.2
        self.max_train_date_: pd.Timestamp | None = None
        self.is_fitted_: bool = False

    @staticmethod
    def _compute_fallback_from_ratings(
        ratings: dict[str, float],
        reference_teams: set[str],
        default_val: float,
    ) -> float:
        """
        Compute fallback rating for newly promoted / unseen teams as the mean rating
        of the three lowest-rated clubs from the reference team set.
        """
        pool = [ratings[t] for t in reference_teams if t in ratings]
        if not pool:
            pool = list(ratings.values())
        if not pool:
            return default_val
        pool_sorted = sorted(pool)
        k = min(3, len(pool_sorted))
        return float(np.mean(pool_sorted[:k]))

    @staticmethod
    def _regress_ratings(
        ratings: dict[str, float],
        alpha: float,
        default_mean: float = 1500.0,
    ) -> dict[str, float]:
        """
        Regress ratings toward the current mean rating across known clubs by fraction alpha.
        """
        if not ratings or alpha <= 0.0:
            return dict(ratings)
        mean_r = float(np.mean(list(ratings.values()))) if ratings else default_mean
        return {
            t: float((1.0 - alpha) * r + alpha * mean_r)
            for t, r in ratings.items()
        }

    @staticmethod
    def _outcome_score(row_ftr: Any, row_fthg: Any, row_ftag: Any) -> float:
        """
        Return S_home in {1.0, 0.5, 0.0} from match result.
        """
        if isinstance(row_ftr, str) and row_ftr in ("H", "D", "A"):
            return 1.0 if row_ftr == "H" else (0.5 if row_ftr == "D" else 0.0)
        hg = float(row_fthg)
        ag = float(row_ftag)
        if np.isnan(hg) or np.isnan(ag):
            raise ValueError("Cannot update Elo rating from NaN match result.")
        return 1.0 if hg > ag else (0.5 if hg == ag else 0.0)

    def _run_elo_sequence(
        self,
        df: pd.DataFrame,
        ratings: dict[str, float],
        current_season: str | None,
        current_season_teams: set[str],
        fallback_rating: float,
        require_outcomes_on_last_date: bool = True,
        update_ratings: bool = True,
    ) -> tuple[
        np.ndarray,
        dict[str, float],
        str | None,
        set[str],
        float,
    ]:
        """
        Process matches in strict chronological Date groups.
        For each Date group:
          1. If season changed from the previous Date group, apply between-season regression
             and update fallback_rating from the 3 lowest-rated teams of the completed season.
          2. Compute pre-match rating difference d = (R_home - R_away) + home_advantage for
             every match on that Date before any outcome on that Date is read.
          3. Update ratings from all matches on that Date (skipped on the final Date group when
             require_outcomes_on_last_date is False, so final-date outcomes are never even read).

        Returns pre-match rating differences aligned to `df`'s row order, plus updated state.
        """
        n = len(df)
        diffs = np.empty(n, dtype=np.float64)
        if n == 0:
            return diffs, ratings, current_season, current_season_teams, fallback_rating

        work = df.copy()
        work["_orig_pos"] = np.arange(n)
        work["_dt"] = pd.to_datetime(work["Date"])
        work = work.sort_values(["_dt", "_orig_pos"], kind="mergesort").reset_index(drop=True)

        ratings = dict(ratings)
        current_season_teams = set(current_season_teams)

        # Group by exact Date timestamp in chronological order
        date_groups = list(work.groupby("_dt", sort=True))
        n_groups = len(date_groups)

        has_ftr = "FTR" in work.columns
        has_goals = ("FTHG" in work.columns) and ("FTAG" in work.columns)
        frozen_transition_done = False

        for g_idx, (_, grp) in enumerate(date_groups):
            # Check for season transition at the start of this date group.
            # When update_ratings is False (frozen Elo), at most one transition out of the
            # cutoff training season is applied; no further season regression is applied
            # across later future seasons (c+2, c+3, ...).
            grp_season = str(grp["season"].iloc[0]) if "season" in grp.columns else current_season
            if current_season is not None and grp_season != current_season:
                if update_ratings or not frozen_transition_done:
                    if ratings:
                        ratings = self._regress_ratings(
                            ratings, self.season_regression, self.initial_rating
                        )
                        fallback_rating = self._compute_fallback_from_ratings(
                            ratings, current_season_teams, self.initial_rating
                        )
                    frozen_transition_done = True
                    current_season_teams = set()
                current_season = grp_season
            elif current_season is None:
                current_season = grp_season

            # Step 1: Compute pre-match rating differences for ALL matches on this Date
            orig_positions = grp["_orig_pos"].to_numpy(dtype=np.int64)
            h_teams = grp["HomeTeam"].to_numpy()
            a_teams = grp["AwayTeam"].to_numpy()

            r_h = np.array([ratings.get(t, fallback_rating) for t in h_teams], dtype=np.float64)
            r_a = np.array([ratings.get(t, fallback_rating) for t in a_teams], dtype=np.float64)
            d_grp = (r_h - r_a) + self.home_advantage
            diffs[orig_positions] = d_grp

            # Step 2: Update ratings using outcomes on this Date (if needed for subsequent dates)
            if not update_ratings:
                continue
            is_last_group = g_idx == (n_groups - 1)
            if is_last_group and not require_outcomes_on_last_date:
                continue

            ftrs = grp["FTR"].to_numpy() if has_ftr else [None] * len(grp)
            fthgs = grp["FTHG"].to_numpy() if has_goals else [np.nan] * len(grp)
            ftags = grp["FTAG"].to_numpy() if has_goals else [np.nan] * len(grp)

            delta_by_team: dict[str, float] = {}
            for i in range(len(grp)):
                ht = str(h_teams[i])
                at = str(a_teams[i])
                if ht not in ratings:
                    ratings[ht] = fallback_rating
                if at not in ratings:
                    ratings[at] = fallback_rating
                current_season_teams.add(ht)
                current_season_teams.add(at)

                s_home = self._outcome_score(ftrs[i], fthgs[i], ftags[i])
                e_home = 1.0 / (1.0 + 10.0 ** (-d_grp[i] / 400.0))
                delta = self.k_factor * (s_home - e_home)

                delta_by_team[ht] = delta_by_team.get(ht, 0.0) + delta
                delta_by_team[at] = delta_by_team.get(at, 0.0) - delta

            for t, delta_val in delta_by_team.items():
                ratings[t] += delta_val

        return diffs, ratings, current_season, current_season_teams, fallback_rating

    @staticmethod
    def _fit_ordered_logit(
        diffs: np.ndarray,
        y_ftr: np.ndarray,
    ) -> tuple[float, float, float]:
        """
        Fit ordered logit parameters (beta, theta1, theta2) with theta1 < theta2
        by maximum likelihood on pre-match rating differences:
            P(A)      = sigmoid(theta1 - beta * d)
            P(A or D) = sigmoid(theta2 - beta * d)
            P(H)      = 1 - sigmoid(theta2 - beta * d)
        """
        # Scale d by 1/400 internally for well-conditioned optimization
        d_scaled = diffs / 400.0
        is_A = y_ftr == "A"
        is_D = y_ftr == "D"
        is_H = y_ftr == "H"

        def nll(params: np.ndarray) -> float:
            beta_s, theta1, log_gap = params
            theta2 = theta1 + np.exp(log_gap)

            z1 = theta1 - beta_s * d_scaled
            z2 = theta2 - beta_s * d_scaled

            c1 = expit(z1)
            c2 = expit(z2)

            pA = np.clip(c1, 1e-12, 1.0)
            pD = np.clip(c2 - c1, 1e-12, 1.0)
            pH = np.clip(1.0 - c2, 1e-12, 1.0)

            ll = (
                np.sum(np.log(pA[is_A]))
                + np.sum(np.log(pD[is_D]))
                + np.sum(np.log(pH[is_H]))
            )
            # Tiny L2 regularization on beta_s for degenerate tiny-sample stability
            return -float(ll) + 1e-4 * float(beta_s**2)

        x0 = np.array([2.2, -0.95, np.log(1.15)], dtype=np.float64)
        res = minimize(
            nll,
            x0=x0,
            method="BFGS",
            options={"gtol": 1e-6, "maxiter": 300},
        )
        beta_s, theta1, log_gap = res.x
        theta2 = float(theta1 + np.exp(log_gap))
        beta = float(beta_s / 400.0)
        return beta, float(theta1), theta2

    def fit(
        self,
        train_matches: pd.DataFrame,
        sample_weight: np.ndarray | None = None,
    ) -> EloModel:
        """
        Fit Elo ratings across training matches and estimate ordered-logit mapping parameters.

        Note: Elo has no sample-weight kernel; `sample_weight` is ignored.
        """
        _ = sample_weight  # Explicitly ignored per specification
        required_cols = {"Date", "season", "HomeTeam", "AwayTeam", "FTR"}
        missing = required_cols - set(train_matches.columns)
        if missing:
            raise ValueError(f"train_matches is missing required columns: {missing}")

        if train_matches.empty:
            raise ValueError("train_matches cannot be empty")

        self.max_train_date_ = pd.to_datetime(train_matches["Date"].max())

        diffs, ratings, last_season, last_teams, fallback = self._run_elo_sequence(
            df=train_matches,
            ratings={},
            current_season=None,
            current_season_teams=set(),
            fallback_rating=self.initial_rating,
            require_outcomes_on_last_date=True,
        )

        y_ftr = train_matches["FTR"].to_numpy(dtype=str)
        self.beta_, self.theta1_, self.theta2_ = self._fit_ordered_logit(diffs, y_ftr)

        self.ratings_ = ratings
        self.last_season_ = last_season
        self.last_season_teams_ = last_teams
        self.fallback_rating_ = self._compute_fallback_from_ratings(
            ratings, last_teams, self.initial_rating
        )
        self.is_fitted_ = True
        return self

    def predict_proba(self, matches: pd.DataFrame) -> np.ndarray:
        """
        Predict [pH, pD, pA] for `matches` by processing fixtures in chronological Date groups.
        Every match on Date D is predicted using only ratings from matches with Date < D
        before any result on Date D updates ratings.
        """
        if not self.is_fitted_:
            raise RuntimeError("EloModel must be fitted before calling predict_proba.")

        required_cols = {"Date", "HomeTeam", "AwayTeam"}
        missing = required_cols - set(matches.columns)
        if missing:
            raise ValueError(f"matches is missing required columns: {missing}")

        if matches.empty:
            return np.empty((0, 3), dtype=np.float64)

        min_pred_date = pd.to_datetime(matches["Date"].min())
        if self.max_train_date_ is not None and min_pred_date <= self.max_train_date_:
            raise ValueError(
                f"Temporal leakage guard: prediction match Date ({min_pred_date}) "
                f"is not strictly after max training Date ({self.max_train_date_})."
            )

        diffs, _, _, _, _ = self._run_elo_sequence(
            df=matches,
            ratings=self.ratings_,
            current_season=self.last_season_,
            current_season_teams=self.last_season_teams_,
            fallback_rating=self.fallback_rating_,
            require_outcomes_on_last_date=False,
            update_ratings=not self.freeze_in_season,
        )

        # Ordered logit transformation:
        # P(away) = sigmoid(theta1 - beta * d)
        # P(away or draw) = sigmoid(theta2 - beta * d)
        z1 = self.theta1_ - self.beta_ * diffs
        z2 = self.theta2_ - self.beta_ * diffs

        pA = expit(z1)
        pAD = expit(z2)
        pD = np.maximum(pAD - pA, 0.0)
        pH = np.maximum(1.0 - pAD, 0.0)

        probs = np.column_stack([pH, pD, pA])
        return validate_predicted_probabilities(probs, n_expected=len(matches))


def tune_elo_hyperparameters(
    matches_core: pd.DataFrame,
    tune_seasons: Sequence[str] = PRE_DEV_TUNE_SEASONS,
    k_grid: Sequence[float] = (4.0, 6.0, 8.0, 10.0, 14.0, 20.0),
    home_adv_grid: Sequence[float] = (0.0, 20.0, 40.0, 60.0),
    regression_grid: Sequence[float] = (0.1, 0.2, 0.3),
    config_path: str | Path = MODELS_CONFIG_PATH,
) -> dict[str, Any]:
    """
    Tune Elo hyperparameters (K, home_advantage, season_regression) via expanding walk-forward
    strictly on pre-development seasons (2008/09 to 2012/13), selecting by mean RPS.
    Writes the chosen hyperparameters to configs/models.yaml.
    """
    assert_selection_allowed(tune_seasons)
    forbidden_dev_or_test = set(tune_seasons).intersection(
        set(DEV_SEASONS).union(set(FINAL_TEST_SEASONS))
    )
    if forbidden_dev_or_test:
        raise ValueError(
            f"Elo hyperparameter tuning must use pre-development seasons only; "
            f"forbidden seasons passed: {sorted(forbidden_dev_or_test)}"
        )

    grid_results: list[dict[str, Any]] = []
    best_rps = float("inf")
    best_cfg: dict[str, Any] = {}

    for k_val in k_grid:
        for h_adv in home_adv_grid:
            for reg in regression_grid:
                season_rps: dict[str, float] = {}
                all_probs = []
                all_labels = []

                for s in tune_seasons:
                    tr_idx = train_indices(matches_core, s)
                    tr_df = matches_core.iloc[tr_idx]
                    te_df = matches_core[matches_core["season"] == s]

                    model = EloModel(
                        k_factor=k_val,
                        home_advantage=h_adv,
                        season_regression=reg,
                    )
                    model.fit(tr_df)
                    probs = model.predict_proba(te_df)
                    y_true = te_df["FTR"].to_numpy()

                    s_rps = float(ranked_probability_score(probs, y_true))
                    season_rps[s] = s_rps
                    all_probs.append(probs)
                    all_labels.append(y_true)

                mean_rps = float(np.mean(list(season_rps.values())))
                entry = {
                    "k_factor": float(k_val),
                    "home_advantage": float(h_adv),
                    "season_regression": float(reg),
                    "mean_rps": round(mean_rps, 6),
                    "season_rps": {k: round(v, 6) for k, v in season_rps.items()},
                }
                grid_results.append(entry)

                if mean_rps < best_rps:
                    best_rps = mean_rps
                    best_cfg = entry

    out_path = Path(config_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "elo": {
            "k_factor": best_cfg["k_factor"],
            "home_advantage": best_cfg["home_advantage"],
            "season_regression": best_cfg["season_regression"],
            "tuned_on_seasons": list(tune_seasons),
            "selection_metric": "rps",
            "best_pre_dev_mean_rps": best_cfg["mean_rps"],
            "best_pre_dev_season_rps": best_cfg["season_rps"],
            "grid_search_space": {
                "k_factor": [float(x) for x in k_grid],
                "home_advantage": [float(x) for x in home_adv_grid],
                "season_regression": [float(x) for x in regression_grid],
            },
        },
        "dixon_coles": {
            "l2_penalty": 0.1,
            "max_goals": 10,
        },
    }
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.dump(payload, f, default_flow_style=False, sort_keys=False)

    return payload
