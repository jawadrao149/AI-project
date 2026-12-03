"""
Phase 9 Stage 1: EPL Match Outcome Prediction Dashboard (`app/streamlit_app.py`).

Read-only presentation layer over pre-exported static snapshots in `app/data/` and
`app/evidence_numbers.json`. Never trains or fits models, never reads raw odds as
model inputs, and never requires git history at run time.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("EPL_APP_DATA_DIR", str(APP_DIR / "data")))
EVIDENCE_PATH = APP_DIR / "evidence_numbers.json"

BANNER_TEXT = "Exploratory research project. Not betting advice."

BASE_LEARNERS: list[tuple[str, str]] = [
    ("dixon_coles", "Dixon-Coles (exp_h1)"),
    ("elo", "Elo + Ordered Logit (none)"),
    ("logistic_regression", "Logistic Regression (full_uniform)"),
    ("random_forest", "Random Forest (full_uniform)"),
    ("lightgbm", "LightGBM (full_uniform)"),
]

TRACK_RECORD_METHODS: list[tuple[str, str]] = [
    ("headline", "Headline Ensemble (simple_average, Uncalibrated)"),
    ("dixon_coles", "Dixon-Coles (exp_h1)"),
    ("elo", "Elo + Ordered Logit (none)"),
    ("logistic_regression", "Logistic Regression (full_uniform)"),
    ("random_forest", "Random Forest (full_uniform)"),
    ("lightgbm", "LightGBM (full_uniform)"),
    ("bet365", "Bet365 Implied (Captured Pre-Match Odds)"),
    ("always_home", "Always Home ([1, 0, 0])"),
    ("expanding_class_frequency", "Historical Frequencies (Expanding)"),
]


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _load_upcoming_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _fmt_pct(val: float | None, decimals: int = 1) -> str:
    if val is None or pd.isna(val):
        return "—"
    return f"{float(val) * 100:.{decimals}f}%"


def _fmt_metric(val: float | None, decimals: int = 4) -> str:
    if val is None or pd.isna(val):
        return "—"
    return f"{float(val):.{decimals}f}"


def _fmt_wilson(m: dict[str, Any]) -> str:
    n = int(m.get("n_matches") or 0)
    if n == 0 or m.get("wilson_low") is None or m.get("wilson_high") is None:
        return "—"
    return f"[{float(m['wilson_low']) * 100:.1f}%, {float(m['wilson_high']) * 100:.1f}%]"


def _fmt_acc_with_counts(m: dict[str, Any]) -> str:
    n = int(m.get("n_matches") or 0)
    if n == 0 or m.get("accuracy") is None:
        return "—"
    k = int(m.get("n_correct") or 0)
    return f"{float(m['accuracy']) * 100:.2f}% ({k}/{n})"


def _most_likely_display(code: str, home_team: str, away_team: str) -> str:
    if code == "H":
        return f"Home Win ({home_team})"
    if code == "A":
        return f"Away Win ({away_team})"
    return "Draw"


def _prob_bar_markdown(p_h: float, p_d: float, p_a: float) -> str:
    """Plain-text + visual block bar showing [H, D, A] probabilities cleanly."""
    blocks = 20
    n_h = max(0, int(round(p_h * blocks)))
    n_d = max(0, int(round(p_d * blocks)))
    n_a = max(0, blocks - n_h - n_d)
    bar = ("H" * n_h) + ("D" * n_d) + ("A" * n_a)
    return f"`[{bar}]`  Home **{p_h * 100:.1f}%** | Draw **{p_d * 100:.1f}%** | Away **{p_a * 100:.1f}%**"


def render_upcoming_tab(meta: dict[str, Any], upcoming_df: pd.DataFrame) -> None:
    st.header("Upcoming Predictions")

    as_of = meta.get("as_of_utc") or "Unknown"
    terciles = meta.get("confidence_terciles") or {}
    low_upper = terciles.get("low_upper")
    high_lower = terciles.get("high_lower")
    n_ref = terciles.get("n_matches")

    if low_upper is not None and high_lower is not None:
        st.caption(
            f"Snapshot exported (as of): {as_of}  |  "
            f"Confidence labels from final-test headline max_prob terciles "
            f"(N = {n_ref:,} matches): "
            f"Low (< {low_upper * 100:.1f}%), "
            f"Medium ({low_upper * 100:.1f}% to < {high_lower * 100:.1f}%), "
            f"High (>= {high_lower * 100:.1f}%)."
        )
    else:
        st.caption(f"Snapshot exported (as of): {as_of}")

    if upcoming_df.empty or not meta.get("latest_batch_id"):
        st.info(
            "There is currently no upcoming prediction batch available. "
            "New batches are published ahead of Premier League matchweeks once fixtures are released."
        )
        return

    batch_id = str(meta.get("latest_batch_id", "Unknown"))
    generated_at = str(meta.get("generated_at") or "Unknown")
    commit_hash = str(meta.get("commit_hash") or "Unknown")
    first_git_hash = meta.get("latest_batch_git_commit_hash")
    verified = meta.get("latest_batch_verified")
    status_label = "Verified (committed before kickoff)" if verified else "Unverified"
    reason = str(meta.get("latest_batch_reason") or "")
    n_unplayed = int(meta.get("latest_batch_n_unplayed") or 0)
    n_fixtures = int(meta.get("latest_batch_n_fixtures") or len(upcoming_df))

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Latest Batch", batch_id)
    col2.metric("Generated At (UTC)", generated_at)
    col3.metric("Model Commit", commit_hash[:10] if commit_hash != "Unknown" else "Unknown")
    col4.metric("Verification Status", "Verified" if verified else "Unverified")

    provenance_parts = [
        f"**Batch ID:** `{batch_id}`",
        f"**Generated at (UTC):** `{generated_at}`",
        f"**Batch commit hash:** `{commit_hash}`",
        f"**Verification status:** **{status_label}**",
    ]
    if first_git_hash:
        provenance_parts.append(f"**Batch git commit:** `{first_git_hash}`")
    st.markdown("  \n".join(provenance_parts))
    if reason:
        st.caption(reason)

    if n_unplayed == 0:
        st.info(
            f"Note: All {n_fixtures} fixture(s) in the latest saved batch (`{batch_id}`) "
            "have already kicked off or been played. No newer upcoming fixtures batch is currently published."
        )

    st.subheader("Fixture Forecast Summary")

    summary_rows: list[dict[str, Any]] = []
    for _, row in upcoming_df.iterrows():
        home = str(row["home_team"])
        away = str(row["away_team"])
        kickoff_uk = str(row.get("kickoff_uk") or f"{row['date']} {row.get('time', '')} (UK time)").strip()
        p_h, p_d, p_a = float(row["pH"]), float(row["pD"]), float(row["pA"])
        max_prob = float(row.get("max_prob", max(p_h, p_d, p_a)))
        most_likely_code = str(row.get("most_likely") or ("H", "D", "A")[int(pd.Series([p_h, p_d, p_a]).idxmax())])
        most_likely_text = _most_likely_display(most_likely_code, home, away)
        conf_label = str(row.get("confidence_label") or "Unknown")

        b_h, b_d, b_a = row.get("b365_pH"), row.get("b365_pD"), row.get("b365_pA")
        if pd.notna(b_h) and pd.notna(b_d) and pd.notna(b_a):
            b365_str = f"H {float(b_h)*100:.1f}% / D {float(b_d)*100:.1f}% / A {float(b_a)*100:.1f}%"
        else:
            b365_str = "Not posted"

        summary_rows.append({
            "Kickoff (UK time)": kickoff_uk,
            "Fixture": f"{home} vs {away}",
            "Home P(H)": _fmt_pct(p_h),
            "Draw P(D)": _fmt_pct(p_d),
            "Away P(A)": _fmt_pct(p_a),
            "Most Likely": most_likely_text,
            "Confidence": f"{conf_label} ({max_prob * 100:.1f}%)",
            "Bet365 Implied (H / D / A)": b365_str,
        })

    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

    st.subheader("Match-by-Match Breakdown")
    for _, row in upcoming_df.iterrows():
        home = str(row["home_team"])
        away = str(row["away_team"])
        kickoff_uk = str(row.get("kickoff_uk") or f"{row['date']} {row.get('time', '')} (UK time)").strip()
        p_h, p_d, p_a = float(row["pH"]), float(row["pD"]), float(row["pA"])
        max_prob = float(row.get("max_prob", max(p_h, p_d, p_a)))
        most_likely_code = str(row.get("most_likely") or ("H", "D", "A")[int(pd.Series([p_h, p_d, p_a]).idxmax())])
        most_likely_text = _most_likely_display(most_likely_code, home, away)
        conf_label = str(row.get("confidence_label") or "Unknown")

        b_h, b_d, b_a = row.get("b365_pH"), row.get("b365_pD"), row.get("b365_pA")
        has_b365 = pd.notna(b_h) and pd.notna(b_d) and pd.notna(b_a)

        with st.container(border=True):
            st.markdown(f"### {home} vs {away}")
            st.markdown(
                f"**Kickoff:** {kickoff_uk}  |  "
                f"**Most likely:** {most_likely_text}  |  "
                f"**Confidence:** {conf_label} (`max_prob = {max_prob * 100:.1f}%`)"
            )

            left_col, right_col = st.columns(2)
            with left_col:
                st.markdown("**Model Headline Probabilities (Simple Average)**")
                st.markdown(_prob_bar_markdown(p_h, p_d, p_a))
                st.progress(min(max(p_h, 0.0), 1.0), text=f"Home Win ({home}): {p_h * 100:.1f}%")
                st.progress(min(max(p_d, 0.0), 1.0), text=f"Draw: {p_d * 100:.1f}%")
                st.progress(min(max(p_a, 0.0), 1.0), text=f"Away Win ({away}): {p_a * 100:.1f}%")

            with right_col:
                st.markdown("**Bet365 Implied Probabilities (Benchmark Only)**")
                if has_b365:
                    q_h, q_d, q_a = float(b_h), float(b_d), float(b_a)
                    st.markdown(_prob_bar_markdown(q_h, q_d, q_a))
                    st.progress(min(max(q_h, 0.0), 1.0), text=f"Home Win ({home}): {q_h * 100:.1f}%")
                    st.progress(min(max(q_d, 0.0), 1.0), text=f"Draw: {q_d * 100:.1f}%")
                    st.progress(min(max(q_a, 0.0), 1.0), text=f"Away Win ({away}): {q_a * 100:.1f}%")
                else:
                    st.markdown("Pre-match Bet365 odds were not posted when this batch was generated.")

            with st.expander(f"Five base learners for {home} vs {away}"):
                learner_rows: list[dict[str, str]] = []
                for key, label in BASE_LEARNERS:
                    lp_h = float(row[f"{key}_pH"])
                    lp_d = float(row[f"{key}_pD"])
                    lp_a = float(row[f"{key}_pA"])
                    learner_rows.append({
                        "Base Learner": label,
                        "Home P(H)": _fmt_pct(lp_h),
                        "Draw P(D)": _fmt_pct(lp_d),
                        "Away P(A)": _fmt_pct(lp_a),
                    })
                st.dataframe(pd.DataFrame(learner_rows), width="stretch", hide_index=True)


def render_track_record_tab(scores: dict[str, Any]) -> None:
    st.header("Forward-Test Track Record (2026/27)")

    n_scored = int(scores.get("n_verified_matches_scored") or 0)
    n_verified_batches = int(scores.get("n_verified_batches") or 0)
    n_unverified_batches = int(scores.get("n_unverified_batches") or 0)
    n_season_played = int(scores.get("n_total_played_season") or 0)
    as_of = scores.get("as_of_utc") or "Unknown"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Verified Matches Scored", str(n_scored))
    c2.metric("Verified Batches", str(n_verified_batches))
    c3.metric("Unverified Batches Excluded", str(n_unverified_batches))
    c4.metric("Total 2026/27 Played Matches", str(n_season_played))

    st.warning(
        "A small sample cannot show accuracy. Individual football match outcomes carry "
        "large sampling variance, and this live 2026/27 forward test is strictly exploratory."
    )
    st.caption(f"Scored snapshot as of: {as_of}")

    st.subheader(f"Cumulative Verified Performance (N = {n_scored} matches)")
    cum_metrics = scores.get("cumulative_metrics") or {}
    cum_rows: list[dict[str, Any]] = []
    for m_key, m_label in TRACK_RECORD_METHODS:
        m = cum_metrics.get(m_key) or {}
        cum_rows.append({
            "Method": m_label,
            "Matches (N)": int(m.get("n_matches") or 0),
            "RPS (Primary)": _fmt_metric(m.get("rps")),
            "Log Loss": _fmt_metric(m.get("log_loss")),
            "Accuracy": _fmt_acc_with_counts(m),
            "95% Wilson CI": _fmt_wilson(m),
        })
    st.dataframe(pd.DataFrame(cum_rows), width="stretch", hide_index=True)

    b365_cmp = (scores.get("bet365_comparison") or {}).get("bootstrap_headline_minus_bet365_rps") or {}
    n_paired = int(b365_cmp.get("n_paired_matches") or 0)
    ci_msg = str(b365_cmp.get("message") or "sample too small for an interval")
    st.markdown(
        f"**Bet365 Comparison (Headline minus Bet365 RPS, N = {n_paired} paired verified matches):** `{ci_msg}`"
    )

    st.subheader("Verified Pre-Kickoff Batches")
    verified_batches = scores.get("verified_batches") or []
    if not verified_batches:
        st.info("No verified pre-kickoff batches have been scored yet.")
    else:
        vb_rows: list[dict[str, Any]] = []
        for vb in verified_batches:
            b_metrics = vb.get("metrics") or {}
            head_m = b_metrics.get("headline") or {}
            b365_m = b_metrics.get("bet365") or {}
            vb_rows.append({
                "Batch ID": vb.get("batch_id"),
                "Fixtures": int(vb.get("n_fixtures") or 0),
                "Played & Scored": int(vb.get("n_played") or 0),
                "First Commit (UTC)": vb.get("first_commit_utc") or "—",
                "Earliest Kickoff (UTC)": vb.get("earliest_kickoff_utc") or "—",
                "Headline RPS": _fmt_metric(head_m.get("rps")),
                "Headline Log Loss": _fmt_metric(head_m.get("log_loss")),
                "Headline Accuracy": _fmt_acc_with_counts(head_m),
                "95% Wilson CI": _fmt_wilson(head_m),
                "Bet365 RPS": _fmt_metric(b365_m.get("rps")),
            })
        st.dataframe(pd.DataFrame(vb_rows), width="stretch", hide_index=True)

    st.subheader("Unverified Batches (Excluded from Scoring)")
    st.caption(
        "A batch counts as verified only if its earliest git commit timestamp is strictly "
        "before the earliest kickoff in that batch. Unverified batches are listed below "
        "for transparency and excluded from all performance tables."
    )
    unverified_batches = scores.get("unverified_batches") or []
    if not unverified_batches:
        st.write("No unverified batches.")
    else:
        ub_rows: list[dict[str, Any]] = []
        for ub in unverified_batches:
            ub_rows.append({
                "Batch ID": ub.get("batch_id"),
                "Fixtures": int(ub.get("n_fixtures") or 0),
                "First Commit (UTC)": ub.get("first_commit_utc") or "(uncommitted)",
                "Earliest Kickoff (UTC)": ub.get("earliest_kickoff_utc") or "—",
                "Reason Excluded": ub.get("reason") or "Unverified",
            })
        st.dataframe(pd.DataFrame(ub_rows), width="stretch", hide_index=True)


def render_evidence_tab(evidence: dict[str, Any]) -> None:
    st.header("Final-Test Evidence")

    scope = evidence.get("scope") or {}
    findings = evidence.get("findings") or {}
    table_rows = evidence.get("final_test_table") or []

    st.markdown(
        f"Evaluated once on the locked held-out final test set covering "
        f"**{scope['seasons_start']} to {scope['seasons_end']}** "
        f"(**{scope['n_seasons']} seasons, {scope['n_matches_formatted']} matches**), "
        f"using frozen hyperparameters, recency kernels, combiner, and calibration rules. "
        f"Across **{scope['hypotheses_tested']}** pre-registered confirmatory items, "
        f"**{scope['hypotheses_supported']}** were supported, "
        f"**{scope['hypotheses_inconclusive']}** inconclusive, and "
        f"**{scope['hypotheses_contradicted']}** contradicted."
    )

    st.subheader(
        f"Final-Test Performance ({scope['seasons_start']}–{scope['seasons_end']}, "
        f"{scope['n_matches_formatted']} Matches)"
    )
    display_rows = [
        {
            "Method": r["method"],
            "Role": r["role"],
            "Kernel": r["kernel"],
            "Matches": r["matches"],
            "RPS (Primary)": r["rps"],
            "Log Loss": r["log_loss"],
            "Accuracy": r["accuracy"],
        }
        for r in table_rows
    ]
    st.dataframe(pd.DataFrame(display_rows), width="stretch", hide_index=True)

    st.subheader("Plain-Language Findings")
    f_ens_elo = findings["ensemble_vs_elo"]
    f_ens_b365 = findings["ensemble_vs_bet365"]
    f_rec_dc = findings["recency_dixon_coles"]
    f_rec_ml = findings["recency_ml_degradation"]
    f_decay = findings["frozen_decay"]
    f_cal = findings["calibration"]
    f_conf = findings["confidence"]

    st.markdown(
        f"- **Simple averaging improves on the best single base learner:** The uncalibrated "
        f"equal-weight average of the five models beat Elo by `{f_ens_elo['rps_diff']}` RPS "
        f"(95% CI `{f_ens_elo['ci_95']}`, improving in `{f_ens_elo['seasons_matching']}` seasons).\n"
        f"- **The model remains behind the bookmakers:** Bet365 pre-match implied probabilities "
        f"outperformed the headline ensemble by `{f_ens_b365['rps_diff']}` RPS "
        f"(95% CI `{f_ens_b365['ci_95']}`, ahead in `{f_ens_b365['seasons_matching']}` seasons). "
        f"Bookmakers incorporate team news, injuries, lineups, and market liquidity that match "
        f"results and team shots cannot see.\n"
        f"- **Recency weighting helps static team ratings, but hurts feature-based ML models:** "
        f"Exponential decay (`exp_h1`) improved Dixon-Coles by `{f_rec_dc['rps_diff']}` RPS "
        f"(95% CI `{f_rec_dc['ci_95']}`, `{f_rec_dc['seasons_matching']}` seasons), whereas the "
        f"same kernel degraded Logistic Regression (`{f_rec_ml['logistic_regression_rps_diff']}`), "
        f"Random Forest (`{f_rec_ml['random_forest_rps_diff']}`), and LightGBM "
        f"(`{f_rec_ml['lightgbm_rps_diff']}`), which already receive recent rolling/EWM form "
        f"as input features.\n"
        f"- **Frozen static ratings decay over time; frozen ML weights stay stable when given fresh features:** "
        f"Frozen Dixon-Coles (`full_uniform`) degraded by `{f_decay['dixon_coles_uniform_rps_diff']}` RPS "
        f"over multi-season horizons (95% CI `{f_decay['dixon_coles_uniform_ci_95']}`, "
        f"`{f_decay['dixon_coles_uniform_seasons']}` seasons), while frozen Logistic Regression "
        f"(`{f_decay['logistic_regression_rps_diff']}`, CI `{f_decay['logistic_regression_ci_95']}`), "
        f"Random Forest (`{f_decay['random_forest_rps_diff']}`, CI `{f_decay['random_forest_ci_95']}`), "
        f"and LightGBM (`{f_decay['lightgbm_rps_diff']}`, CI `{f_decay['lightgbm_ci_95']}`) had "
        f"intervals spanning zero.\n"
        f"- **Probabilities are already calibrated without post-hoc temperature scaling:** "
        f"Temperature scaling did not improve log loss (`{f_cal['temp_scaling_log_loss_diff']}`, "
        f"95% CI `{f_cal['temp_scaling_ci_95']}`), and the uncalibrated ensemble's 3-class mean ECE "
        f"(`{f_cal['headline_mean_ece']}`) fell inside the simulated perfect-calibration 95% range "
        f"(`{f_cal['sim_ece_95_range']}`).\n"
        f"- **Predicted max probability tracks accuracy; base-learner disagreement adds no extra signal:** "
        f"`max_prob` correlated strongly with lower per-match RPS (Spearman `{f_conf['spearman_max_prob_rps']}`, "
        f"95% CI `{f_conf['spearman_ci_95']}`, `{f_conf['seasons_matching']}` seasons), with accuracy rising "
        f"from `{f_conf['accuracy_top_100']}` overall to `{f_conf['accuracy_top_20']}` on the top fifth "
        f"most confident forecasts. Controlling for `max_prob`, learner disagreement had an OLS slope of "
        f"`{f_conf['disagreement_ols_beta']}` (95% CI `{f_conf['disagreement_ci_95']}`)."
    )


def render_how_it_works_tab() -> None:
    st.header("How It Works, Limits & Ethics")

    st.subheader("How the Model Works")
    st.markdown(
        "- **Five diverse base learners combined by equal-weight averaging:** The headline forecast "
        "averages the `[Home Win, Draw, Away Win]` probabilities from Dixon-Coles (exponentially "
        "recency-weighted Poisson goal model), Elo with ordered logit (updated sequentially after "
        "each matchday), Multinomial Logistic Regression, Random Forest, and LightGBM.\n"
        "- **Results and team-level shots only:** Every feature is computed strictly from prior "
        "Premier League match results and team shot totals (`Date < match_date`). No player-level "
        "statistics, lineups, injury reports, transfers, or bookmaker odds are ever fed into the models.\n"
        "- **Frozen pipeline:** All hyperparameters, recency kernels, and the equal-weight combiner "
        "were locked before the held-out final test and are never re-tuned on live 2026/27 outcomes."
    )

    st.subheader("Key Limits")
    st.markdown(
        "- **The model is behind the bookmakers:** Across eight held-out seasons, Bet365 implied "
        "probabilities consistently achieve lower Ranked Probability Score (RPS) and log loss than "
        "this ensemble. Public match results and shot counts cannot match live market prices that "
        "reflect injuries, suspensions, managerial changes, and betting liquidity.\n"
        "- **Draws are hard to predict:** Football outcomes have high irreducible randomness, and "
        "probabilities are meant to reflect uncertainty rather than pick guaranteed winners.\n"
        "- **The forward test is exploratory:** Live 2026/27 batches accumulate only a handful of "
        "fixtures each week. Small samples have wide confidence intervals and cannot support "
        "confirmatory conclusions."
    )

    st.subheader("Ethics & Intended Use")
    st.markdown(
        "- **Not a betting tool:** This dashboard is a university AI research demonstration built to "
        "study probabilistic forecasting, recency weighting, and model staleness. It is **not** "
        "betting advice and must not be used to place wagers.\n"
        "- **Transparency and anti-hindsight verification:** Live prediction batches are only counted "
        "as verified in the Track Record if their git commit timestamp is strictly earlier than the "
        "earliest kickoff in the batch. Any batch committed after kickoff is explicitly flagged as "
        "unverified and excluded from scored metrics."
    )


def main() -> None:
    st.set_page_config(
        page_title="EPL Match Outcome Prediction (Research Dashboard)",
        layout="wide",
    )

    st.title("EPL Match Outcome Prediction")
    st.warning(BANNER_TEXT)

    meta = _load_json(DATA_DIR / "meta.json")
    scores = _load_json(DATA_DIR / "forward_scores.json")
    upcoming_df = _load_upcoming_csv(DATA_DIR / "upcoming.csv")
    evidence = _load_json(EVIDENCE_PATH)

    tab_upcoming, tab_track, tab_evidence, tab_about = st.tabs([
        "Upcoming Predictions",
        "Track Record",
        "Evidence",
        "How It Works, Limits & Ethics",
    ])

    with tab_upcoming:
        render_upcoming_tab(meta, upcoming_df)

    with tab_track:
        render_track_record_tab(scores)

    with tab_evidence:
        render_evidence_tab(evidence)

    with tab_about:
        render_how_it_works_tab()


if __name__ == "__main__":
    main()
