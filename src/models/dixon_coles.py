"""
Dixon-Coles (1997) bivariate Poisson match outcome prediction model.

Model specification:
- Home goals X ~ Poisson(lambda_h), Away goals Y ~ Poisson(lambda_a)
- log(lambda_h) = gamma + a_home - d_away
- log(lambda_a) = a_away - d_home
  where a_i is team i's attack strength, d_i is team i's defence strength,
  and gamma is the home advantage parameter.
- Low-score dependence correction tau(x, y; lambda_h, lambda_a, rho) applied to
  scorelines (0,0), (1,0), (0,1), and (1,1):
    tau(0, 0) = 1 - lambda_h * lambda_a * rho
    tau(1, 0) = 1 + lambda_a * rho
    tau(0, 1) = 1 + lambda_h * rho
    tau(1, 1) = 1 - rho
    tau(x, y) = 1 otherwise.
- Identifiability: mean(a) = 0 enforced via centering reparameterization, plus
  an L2 penalty on attack and defence parameters (default l2_penalty=0.1) so clubs
  with limited match history remain well-conditioned.
- Unseen (newly promoted) teams at prediction time receive the average attack and
  defence strength of the three clubs with the fewest points in the final training
  season (a documented simplification).
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

from src.models.base import MatchModel, validate_predicted_probabilities


class DixonColesModel(MatchModel):
    """
    Vectorized Dixon-Coles Poisson model with analytic gradient and L2 regularization.
    """

    name: str = "dixon_coles"

    def __init__(
        self,
        l2_penalty: float = 0.1,
        max_goals: int = 10,
        max_iter: int = 500,
    ) -> None:
        if l2_penalty < 0.0:
            raise ValueError(f"l2_penalty must be non-negative, got {l2_penalty}")
        if max_goals < 2:
            raise ValueError(f"max_goals must be >= 2, got {max_goals}")
        self.l2_penalty = float(l2_penalty)
        self.max_goals = int(max_goals)
        self.max_iter = int(max_iter)

        self.teams_: list[str] = []
        self.team_to_idx_: dict[str, int] = {}
        self.attack_: dict[str, float] = {}
        self.defence_: dict[str, float] = {}
        self.gamma_: float = 0.25
        self.rho_: float = -0.05
        self.default_attack_: float = 0.0
        self.default_defence_: float = 0.0
        self.bottom_three_teams_: list[str] = []
        self.max_train_date_: pd.Timestamp | None = None
        self.is_fitted_: bool = False

    @staticmethod
    def _loss_and_grad(
        params: np.ndarray,
        n_teams: int,
        home_idx: np.ndarray,
        away_idx: np.ndarray,
        home_goals: np.ndarray,
        away_goals: np.ndarray,
        weights: np.ndarray,
        mask_00: np.ndarray,
        mask_10: np.ndarray,
        mask_01: np.ndarray,
        mask_11: np.ndarray,
        l2_penalty: float,
    ) -> tuple[float, np.ndarray]:
        """
        Compute the regularized negative weighted log-likelihood and its exact analytic gradient.
        Zero Python loops over matches.
        """
        a_raw = params[:n_teams]
        d = params[n_teams : 2 * n_teams]
        gamma = params[2 * n_teams]
        rho = params[2 * n_teams + 1]

        # Enforce identifiability: mean(a) == 0
        a_mean = np.mean(a_raw)
        a = a_raw - a_mean

        log_lam_h = gamma + a[home_idx] - d[away_idx]
        log_lam_a = a[away_idx] - d[home_idx]

        # Prevent exponential overflow during line search
        log_lam_h_clip = np.clip(log_lam_h, -15.0, 5.0)
        log_lam_a_clip = np.clip(log_lam_a, -15.0, 5.0)
        lam_h = np.exp(log_lam_h_clip)
        lam_a = np.exp(log_lam_a_clip)

        # Compute tau and partial derivatives of log(tau) w.r.t. log_lam_h, log_lam_a, rho
        tau = np.ones_like(lam_h)
        if np.any(mask_00):
            tau[mask_00] = 1.0 - lam_h[mask_00] * lam_a[mask_00] * rho
        if np.any(mask_10):
            tau[mask_10] = 1.0 + lam_a[mask_10] * rho
        if np.any(mask_01):
            tau[mask_01] = 1.0 + lam_h[mask_01] * rho
        if np.any(mask_11):
            tau[mask_11] = 1.0 - rho

        # Guard against non-positive tau during aggressive line search steps
        eps = 1e-9
        tau_safe = np.maximum(tau, eps)
        active_tau = tau > eps

        # Match log-likelihood (dropping constant log(x!) + log(y!) terms for speed;
        # kept clean and proportional)
        ll = (
            home_goals * log_lam_h_clip
            - lam_h
            + away_goals * log_lam_a_clip
            - lam_a
            + np.log(tau_safe)
        )

        # Penalize any violated tau <= eps smoothly so L-BFGS-B steps back inside domain
        if not np.all(active_tau):
            bad = ~active_tau
            ll[bad] -= 1e4 * (eps - tau[bad]) ** 2

        nll = -float(np.sum(weights * ll))

        # L2 penalty on centered attack and defence parameters, plus tiny centering anchor on a_raw
        reg_loss = l2_penalty * float(np.sum(a**2) + np.sum(d**2)) + 0.5 * float(n_teams) * (a_mean**2)
        total_loss = nll + reg_loss

        # Analytic gradients of log(tau_safe) w.r.t. log_lam_h, log_lam_a, rho
        dlntau_dlogh = np.zeros_like(lam_h)
        dlntau_dloga = np.zeros_like(lam_a)
        dlntau_drho = np.zeros_like(lam_h)

        m00 = mask_00 & active_tau
        if np.any(m00):
            prod = lam_h[m00] * lam_a[m00]
            inv_t = 1.0 / tau_safe[m00]
            dlntau_dlogh[m00] = -prod * rho * inv_t
            dlntau_dloga[m00] = -prod * rho * inv_t
            dlntau_drho[m00] = -prod * inv_t

        m10 = mask_10 & active_tau
        if np.any(m10):
            la = lam_a[m10]
            inv_t = 1.0 / tau_safe[m10]
            dlntau_dloga[m10] = la * rho * inv_t
            dlntau_drho[m10] = la * inv_t

        m01 = mask_01 & active_tau
        if np.any(m01):
            lh = lam_h[m01]
            inv_t = 1.0 / tau_safe[m01]
            dlntau_dlogh[m01] = lh * rho * inv_t
            dlntau_drho[m01] = lh * inv_t

        m11 = mask_11 & active_tau
        if np.any(m11):
            dlntau_drho[m11] = -1.0 / tau_safe[m11]

        # Per-match derivatives of NLL w.r.t. log_lam_h and log_lam_a
        u_h = -weights * (home_goals - lam_h + dlntau_dlogh)
        u_a = -weights * (away_goals - lam_a + dlntau_dloga)

        grad_a = (
            np.bincount(home_idx, weights=u_h, minlength=n_teams)
            + np.bincount(away_idx, weights=u_a, minlength=n_teams)
            + 2.0 * l2_penalty * a
        )
        # Project gradient through centering transformation a = a_raw - mean(a_raw)
        grad_a_raw = (grad_a - np.mean(grad_a)) + a_mean

        grad_d = (
            -np.bincount(away_idx, weights=u_h, minlength=n_teams)
            - np.bincount(home_idx, weights=u_a, minlength=n_teams)
            + 2.0 * l2_penalty * d
        )

        grad_gamma = float(np.sum(u_h))
        grad_rho = float(-np.sum(weights * dlntau_drho))

        grad = np.empty_like(params)
        grad[:n_teams] = grad_a_raw
        grad[n_teams : 2 * n_teams] = grad_d
        grad[2 * n_teams] = grad_gamma
        grad[2 * n_teams + 1] = grad_rho

        return total_loss, grad

    def _compute_fallback_strengths(self, active_df: pd.DataFrame) -> None:
        """
        Compute fallback attack and defence strengths for unseen (newly promoted) teams
        as the average attack and defence strength of the three teams with the fewest
        points in the last training season.
        """
        seasons = sorted(active_df["season"].unique())
        last_season = seasons[-1]
        last_df = active_df[active_df["season"] == last_season]

        # Compute league table points, goal difference, goals scored in last training season
        stats: dict[str, list[int]] = {}
        for t in set(last_df["HomeTeam"]).union(set(last_df["AwayTeam"])):
            stats[t] = [0, 0, 0]  # [points, goal_diff, goals_for]

        h_teams = last_df["HomeTeam"].to_numpy()
        a_teams = last_df["AwayTeam"].to_numpy()
        fthg = last_df["FTHG"].to_numpy(dtype=int)
        ftag = last_df["FTAG"].to_numpy(dtype=int)

        for ht, at, hg, ag in zip(h_teams, a_teams, fthg, ftag):
            if hg > ag:
                stats[ht][0] += 3
            elif hg == ag:
                stats[ht][0] += 1
                stats[at][0] += 1
            else:
                stats[at][0] += 3

            stats[ht][1] += hg - ag
            stats[ht][2] += hg
            stats[at][1] += ag - hg
            stats[at][2] += ag

        # Sort ascending by points, then goal_diff, then goals_for, then team name
        ranked_teams = sorted(
            stats.keys(),
            key=lambda t: (stats[t][0], stats[t][1], stats[t][2], t),
        )
        k = min(3, len(ranked_teams))
        bottom_teams = ranked_teams[:k]
        self.bottom_three_teams_ = bottom_teams

        self.default_attack_ = float(np.mean([self.attack_[t] for t in bottom_teams]))
        self.default_defence_ = float(np.mean([self.defence_[t] for t in bottom_teams]))

    def fit(
        self,
        train_matches: pd.DataFrame,
        sample_weight: np.ndarray | None = None,
    ) -> DixonColesModel:
        """
        Fit Dixon-Coles parameters by weighted maximum likelihood.
        """
        required_cols = {"Date", "season", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}
        missing = required_cols - set(train_matches.columns)
        if missing:
            raise ValueError(f"train_matches is missing required columns: {missing}")

        if train_matches.empty:
            raise ValueError("train_matches cannot be empty")

        n_rows = len(train_matches)
        if sample_weight is None:
            weights = np.ones(n_rows, dtype=np.float64)
        else:
            weights = np.asarray(sample_weight, dtype=np.float64)
            if weights.ndim != 1 or len(weights) != n_rows:
                raise ValueError(
                    f"sample_weight must be a 1D array of length {n_rows}, got shape {weights.shape}"
                )
            if np.isnan(weights).any() or np.isinf(weights).any():
                raise ValueError("sample_weight contains NaN or Inf values")
            if (weights < 0.0).any():
                raise ValueError("sample_weight must be non-negative")

        # Filter out zero-weight rows so zeroing out historical seasons is exact
        pos_mask = weights > 0.0
        if not np.any(pos_mask):
            raise ValueError("sample_weight must have at least one strictly positive entry")

        active_df = train_matches.loc[pos_mask].reset_index(drop=True)
        active_weights = weights[pos_mask]

        self.max_train_date_ = pd.to_datetime(active_df["Date"].max())

        teams = sorted(set(active_df["HomeTeam"]).union(set(active_df["AwayTeam"])))
        n_teams = len(teams)
        if n_teams < 2:
            raise ValueError(f"Need at least 2 distinct teams to fit Dixon-Coles, got {n_teams}")

        self.teams_ = teams
        self.team_to_idx_ = {t: i for i, t in enumerate(teams)}

        home_idx = np.array([self.team_to_idx_[t] for t in active_df["HomeTeam"]], dtype=np.int64)
        away_idx = np.array([self.team_to_idx_[t] for t in active_df["AwayTeam"]], dtype=np.int64)
        home_goals = active_df["FTHG"].to_numpy(dtype=np.float64)
        away_goals = active_df["FTAG"].to_numpy(dtype=np.float64)

        mask_00 = (home_goals == 0) & (away_goals == 0)
        mask_10 = (home_goals == 1) & (away_goals == 0)
        mask_01 = (home_goals == 0) & (away_goals == 1)
        mask_11 = (home_goals == 1) & (away_goals == 1)

        # Initial parameter vector: [a_0..a_{T-1}, d_0..d_{T-1}, gamma, rho]
        x0 = np.zeros(2 * n_teams + 2, dtype=np.float64)
        x0[2 * n_teams] = 0.25      # initial home advantage gamma
        x0[2 * n_teams + 1] = -0.05  # initial low-score correlation rho

        bounds: list[tuple[float | None, float | None]] = (
            [(-3.0, 3.0)] * (2 * n_teams)
            + [(-2.0, 2.0)]
            + [(-0.65, 0.65)]
        )

        res = minimize(
            fun=self._loss_and_grad,
            x0=x0,
            args=(
                n_teams,
                home_idx,
                away_idx,
                home_goals,
                away_goals,
                active_weights,
                mask_00,
                mask_10,
                mask_01,
                mask_11,
                self.l2_penalty,
            ),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": self.max_iter, "ftol": 1e-11, "gtol": 1e-7},
        )

        if not res.success:
            warnings.warn(
                f"Dixon-Coles optimizer did not report full convergence: {res.message}",
                RuntimeWarning,
            )
            if np.isnan(res.x).any():
                raise RuntimeError(f"Dixon-Coles optimization failed with NaNs: {res.message}")

        opt_params = res.x
        a_opt = opt_params[:n_teams]
        a_opt = a_opt - np.mean(a_opt)
        d_opt = opt_params[n_teams : 2 * n_teams]
        gamma_opt = float(opt_params[2 * n_teams])
        rho_opt = float(opt_params[2 * n_teams + 1])

        self.attack_ = {t: float(a_opt[i]) for i, t in enumerate(teams)}
        self.defence_ = {t: float(d_opt[i]) for i, t in enumerate(teams)}
        self.gamma_ = gamma_opt
        self.rho_ = rho_opt

        self._compute_fallback_strengths(active_df)
        self.is_fitted_ = True
        return self

    def predict_proba(self, matches: pd.DataFrame) -> np.ndarray:
        """
        Predict [pH, pD, pA] outcome probabilities for each match in `matches`.
        Never reads FTHG, FTAG, or FTR from `matches`.
        """
        if not self.is_fitted_:
            raise RuntimeError("DixonColesModel must be fitted before calling predict_proba.")

        required_cols = {"HomeTeam", "AwayTeam"}
        missing = required_cols - set(matches.columns)
        if missing:
            raise ValueError(f"matches is missing required columns: {missing}")

        if matches.empty:
            return np.empty((0, 3), dtype=np.float64)

        if "Date" in matches.columns and self.max_train_date_ is not None:
            min_pred_date = pd.to_datetime(matches["Date"].min())
            if min_pred_date <= self.max_train_date_:
                raise ValueError(
                    f"Temporal leakage guard: prediction match Date ({min_pred_date}) "
                    f"is not strictly after max training Date ({self.max_train_date_})."
                )

        # Strictly extract only team identities (never FTHG, FTAG, FTR)
        home_teams = matches["HomeTeam"].to_numpy()
        away_teams = matches["AwayTeam"].to_numpy()

        a_h = np.array([self.attack_.get(t, self.default_attack_) for t in home_teams], dtype=np.float64)
        d_h = np.array([self.defence_.get(t, self.default_defence_) for t in home_teams], dtype=np.float64)
        a_a = np.array([self.attack_.get(t, self.default_attack_) for t in away_teams], dtype=np.float64)
        d_a = np.array([self.defence_.get(t, self.default_defence_) for t in away_teams], dtype=np.float64)

        lam_h = np.exp(self.gamma_ + a_h - d_a)
        lam_a = np.exp(a_a - d_h)

        # Build score grid 0..max_goals for all matches simultaneously: shape (n, G, G)
        goals = np.arange(self.max_goals + 1, dtype=np.float64)
        log_fact = gammaln(goals + 1.0)

        # log P(X = k) = k * log(lam) - lam - log(k!)
        log_pmf_h = goals[None, :] * np.log(lam_h)[:, None] - lam_h[:, None] - log_fact[None, :]
        log_pmf_a = goals[None, :] * np.log(lam_a)[:, None] - lam_a[:, None] - log_fact[None, :]

        pmf_h = np.exp(log_pmf_h)  # (n, G)
        pmf_a = np.exp(log_pmf_a)  # (n, G)

        # Joint independent score grid: grid[m, i, j] = P(home=i, away=j)
        grid = pmf_h[:, :, None] * pmf_a[:, None, :]

        # Apply Dixon-Coles low-score dependence correction tau
        rho = self.rho_
        grid[:, 0, 0] *= 1.0 - lam_h * lam_a * rho
        grid[:, 1, 0] *= 1.0 + lam_a * rho
        grid[:, 0, 1] *= 1.0 + lam_h * rho
        grid[:, 1, 1] *= 1.0 - rho

        # Ensure non-negativity and renormalise over the (max_goals+1)x(max_goals+1) grid
        grid = np.maximum(grid, 0.0)
        grid_sums = grid.sum(axis=(1, 2), keepdims=True)
        grid = grid / grid_sums

        # Home win: home goals (row i) > away goals (col j) -> strict lower triangle (k=-1)
        pH = np.sum(np.tril(grid, k=-1), axis=(1, 2))
        # Draw: home goals == away goals -> diagonal
        pD = np.trace(grid, axis1=1, axis2=2)
        # Away win: home goals < away goals -> strict upper triangle (k=1)
        pA = np.sum(np.triu(grid, k=1), axis=(1, 2))

        probs = np.column_stack([pH, pD, pA])
        return validate_predicted_probabilities(probs, n_expected=len(matches))
