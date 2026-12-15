"""
Phase 9 Stage 1 (UI Polish): EPL Match Outcome Prediction Dashboard (`app/streamlit_app.py`).

Read-only presentation layer over pre-exported static snapshots in `app/data/` and
`app/evidence_numbers.json`. Never trains or fits models, never reads raw odds as
model inputs, and never requires git history at run time.
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path
from typing import Any

import altair as alt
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


def _inject_custom_css() -> None:
    st.markdown(
        """
<style>
/* ===== Global Polish & Animations ===== */
@keyframes fadeInUp {
  0% { opacity: 0; transform: translateY(18px); }
  100% { opacity: 1; transform: translateY(0); }
}

@keyframes pulseGlow {
  0%, 100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.70); }
  50% { box-shadow: 0 0 0 9px rgba(16, 185, 129, 0); }
}

@keyframes barReveal {
  0% { transform: scaleX(0); opacity: 0.35; }
  100% { transform: scaleX(1); opacity: 1; }
}

@keyframes legKickHero {
  0%, 14%   { transform: rotate(28deg); }
  26%       { transform: rotate(-42deg); }
  44%       { transform: rotate(10deg); }
  100%      { transform: rotate(28deg); }
}

@keyframes ballFlightHero {
  0%, 18%   { transform: translate(0px, 0px) rotate(0deg) scale(1); opacity: 1; }
  36%       { transform: translate(175px, -68px) rotate(240deg) scale(1.06); opacity: 1; }
  56%       { transform: translate(355px, -28px) rotate(520deg) scale(0.95); opacity: 1; }
  66%       { transform: translate(405px, -12px) rotate(680deg) scale(0.92); opacity: 1; }
  84%       { transform: translate(412px, 6px) rotate(720deg) scale(0.92); opacity: 0.9; }
  94%, 100% { transform: translate(0px, 0px) rotate(0deg) scale(1); opacity: 0; }
}

@keyframes trailDrawHero {
  0%, 20%   { stroke-dashoffset: 520; opacity: 0; }
  24%       { opacity: 0.95; }
  62%       { stroke-dashoffset: 0; opacity: 0.95; }
  85%       { stroke-dashoffset: 0; opacity: 0.35; }
  100%      { stroke-dashoffset: 520; opacity: 0; }
}

@keyframes netRippleHero {
  0%, 58%   { transform: scaleX(1); }
  66%       { transform: scaleX(1.12); }
  74%       { transform: scaleX(0.96); }
  82%, 100% { transform: scaleX(1); }
}

@keyframes spotlightSweep {
  0%   { transform: translateX(-120%) skewX(-18deg); }
  100% { transform: translateX(260%) skewX(-18deg); }
}

/* Scroll-driven kick animation (native CSS scroll-timeline with smooth fallback) */
@keyframes scrollKickLeg {
  0%   { transform: rotate(32deg); }
  35%  { transform: rotate(-44deg); }
  100% { transform: rotate(12deg); }
}

@keyframes scrollBallArc {
  0%   { transform: translate(0px, 0px) rotate(0deg); }
  30%  { transform: translate(180px, -24px) rotate(220deg); }
  65%  { transform: translate(430px, -32px) rotate(520deg); }
  100% { transform: translate(670px, -2px) rotate(820deg); }
}

@keyframes scrollTrailGrow {
  0%   { stroke-dashoffset: 740; }
  100% { stroke-dashoffset: 0; }
}

.epl-hero {
  position: relative;
  overflow: hidden;
  border-radius: 18px;
  padding: 26px 30px 22px 30px;
  margin-bottom: 14px;
  background: linear-gradient(135deg, #071226 0%, #0d213d 52%, #063d33 100%);
  border: 1px solid rgba(16, 185, 129, 0.35);
  box-shadow: 0 14px 36px rgba(2, 6, 23, 0.45);
  animation: fadeInUp 0.65s ease-out both;
}

.epl-hero::after {
  content: "";
  position: absolute;
  top: 0; left: 0; width: 32%; height: 100%;
  background: linear-gradient(90deg, transparent, rgba(255,255,255,0.06), transparent);
  animation: spotlightSweep 4.2s ease-in-out 0.4s infinite;
  pointer-events: none;
}

.epl-hero-grid {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 18px;
}

.epl-hero-copy {
  flex: 1 1 360px;
  min-width: 280px;
}

.epl-live-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 5px 13px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  margin-bottom: 10px;
}

.epl-live-pill.verified {
  background: rgba(16, 185, 129, 0.16);
  color: #34d399;
  border: 1px solid rgba(16, 185, 129, 0.45);
}

.epl-live-pill.unverified {
  background: rgba(245, 158, 11, 0.16);
  color: #fbbf24;
  border: 1px solid rgba(245, 158, 11, 0.45);
}

.epl-live-dot {
  width: 9px;
  height: 9px;
  border-radius: 50%;
  background: #10b981;
  animation: pulseGlow 1.9s infinite;
}

.epl-live-pill.unverified .epl-live-dot {
  background: #f59e0b;
  animation: none;
}

.epl-hero-title {
  margin: 0 0 6px 0;
  font-size: 32px;
  line-height: 1.15;
  font-weight: 800;
  color: #f8fafc;
  letter-spacing: -0.02em;
}

.epl-hero-sub {
  margin: 0 0 14px 0;
  font-size: 15px;
  color: #cbd5e1;
  line-height: 1.45;
}

.epl-stat-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}

.epl-stat-chip {
  background: rgba(15, 23, 42, 0.65);
  border: 1px solid rgba(148, 163, 184, 0.25);
  border-radius: 10px;
  padding: 7px 12px;
  font-size: 13px;
  color: #e2e8f0;
}

.epl-stat-chip strong {
  color: #34d399;
  font-weight: 800;
}

.epl-hero-stage {
  flex: 1 1 430px;
  max-width: 560px;
}

.hero-kick-leg {
  transform-box: fill-box;
  transform-origin: 18% 12%;
  animation: legKickHero 3.6s cubic-bezier(0.22, 1, 0.36, 1) infinite;
}

.hero-ball {
  transform-box: fill-box;
  transform-origin: center;
  animation: ballFlightHero 3.6s cubic-bezier(0.2, 0.85, 0.3, 1) infinite;
}

.hero-trail {
  stroke-dasharray: 520;
  stroke-dashoffset: 520;
  animation: trailDrawHero 3.6s ease-out infinite;
}

.hero-net {
  transform-box: fill-box;
  transform-origin: left center;
  animation: netRippleHero 3.6s ease-in-out infinite;
}

/* Scroll-linked kickoff divider */
.scroll-kick-wrap {
  margin: 18px 0 14px 0;
  padding: 12px 18px;
  border-radius: 14px;
  background: linear-gradient(90deg, rgba(15, 23, 42, 0.92), rgba(6, 78, 59, 0.45), rgba(15, 23, 42, 0.92));
  border: 1px solid rgba(16, 185, 129, 0.28);
}

.scroll-kick-caption {
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #6ee7b7;
  margin-bottom: 4px;
}

.scroll-leg {
  transform-box: fill-box;
  transform-origin: 20% 10%;
  animation: scrollKickLeg 4.5s ease-in-out infinite;
}

.scroll-ball {
  transform-box: fill-box;
  transform-origin: center;
  animation: scrollBallArc 4.5s ease-in-out infinite;
}

.scroll-trail {
  stroke-dasharray: 740;
  animation: scrollTrailGrow 4.5s ease-in-out infinite;
}

@supports (animation-timeline: view()) {
  .scroll-leg {
    animation: scrollKickLeg linear both;
    animation-timeline: view();
    animation-range: entry 5% cover 65%;
  }
  .scroll-ball {
    animation: scrollBallArc linear both;
    animation-timeline: view();
    animation-range: entry 5% cover 85%;
  }
  .scroll-trail {
    animation: scrollTrailGrow linear both;
    animation-timeline: view();
    animation-range: entry 5% cover 85%;
  }
}

/* Broadcast Match Cards */
.match-card {
  background: linear-gradient(180deg, rgba(15, 23, 42, 0.92) 0%, rgba(17, 24, 39, 0.98) 100%);
  border: 1px solid rgba(148, 163, 184, 0.22);
  border-radius: 16px;
  padding: 18px 22px 16px 22px;
  margin-bottom: 10px;
  transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
  animation: fadeInUp 0.55s ease-out both;
}

.match-card:hover {
  transform: translateY(-3px);
  border-color: rgba(16, 185, 129, 0.60);
  box-shadow: 0 10px 26px rgba(2, 6, 23, 0.45);
}

.match-card-top {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 12px;
}

.match-teams {
  font-size: 21px;
  font-weight: 800;
  color: #f8fafc;
  letter-spacing: -0.01em;
}

.match-vs {
  color: #64748b;
  font-weight: 600;
  margin: 0 6px;
  font-size: 16px;
}

.match-badges {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}

.pill {
  display: inline-block;
  padding: 4px 11px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.03em;
}

.pill-kickoff { background: rgba(51, 65, 85, 0.75); color: #e2e8f0; border: 1px solid rgba(148, 163, 184, 0.25); }
.pill-high    { background: rgba(16, 185, 129, 0.20); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.50); }
.pill-medium  { background: rgba(245, 158, 11, 0.20); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.50); }
.pill-low     { background: rgba(100, 116, 139, 0.28); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.45); }
.pill-pick    { background: rgba(79, 70, 229, 0.25); color: #a5b4fc; border: 1px solid rgba(129, 140, 248, 0.50); }

.bar-row-label {
  display: flex;
  justify-content: space-between;
  font-size: 12.5px;
  font-weight: 700;
  color: #94a3b8;
  margin: 8px 0 5px 0;
  text-transform: uppercase;
  letter-spacing: 0.05em;
}

.stacked-bar {
  display: flex;
  width: 100%;
  height: 30px;
  border-radius: 9px;
  overflow: hidden;
  background: rgba(30, 41, 59, 0.9);
  border: 1px solid rgba(148, 163, 184, 0.16);
  transform-origin: left center;
  animation: barReveal 0.85s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.stacked-bar.market {
  height: 24px;
  opacity: 0.90;
}

.seg {
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 12.5px;
  font-weight: 800;
  color: #ffffff;
  white-space: nowrap;
  overflow: hidden;
  text-shadow: 0 1px 2px rgba(0,0,0,0.45);
}

.seg-h { background: linear-gradient(90deg, #059669, #10b981); }
.seg-d { background: linear-gradient(90deg, #475569, #64748b); }
.seg-a { background: linear-gradient(90deg, #4f46e5, #6366f1); }

.seg-mh { background: linear-gradient(90deg, #b45309, #d97706); }
.seg-md { background: linear-gradient(90deg, #334155, #475569); }
.seg-ma { background: linear-gradient(90deg, #0369a1, #0284c7); }

/* KPI & Audit Cards */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 14px;
  margin: 12px 0 18px 0;
}

.kpi-tile {
  border-radius: 14px;
  padding: 16px 18px;
  background: rgba(15, 23, 42, 0.85);
  border: 1px solid rgba(148, 163, 184, 0.22);
  animation: fadeInUp 0.55s ease-out both;
}

.kpi-tile.emerald { border-top: 3px solid #10b981; }
.kpi-tile.indigo  { border-top: 3px solid #6366f1; }
.kpi-tile.amber   { border-top: 3px solid #f59e0b; }
.kpi-tile.coral   { border-top: 3px solid #ef4444; }

.kpi-val {
  font-size: 28px;
  font-weight: 800;
  color: #f8fafc;
  line-height: 1.15;
}

.kpi-label {
  font-size: 13px;
  font-weight: 700;
  color: #94a3b8;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  margin-bottom: 4px;
}

.kpi-note {
  font-size: 13px;
  color: #cbd5e1;
  margin-top: 4px;
}

.audit-card {
  border-radius: 14px;
  padding: 14px 18px;
  margin-bottom: 10px;
  background: rgba(15, 23, 42, 0.85);
  animation: fadeInUp 0.5s ease-out both;
}

.audit-card.ok  { border: 1px solid rgba(16, 185, 129, 0.45); border-left: 5px solid #10b981; }
.audit-card.bad { border: 1px solid rgba(239, 68, 68, 0.45); border-left: 5px solid #ef4444; }
</style>
        """,
        unsafe_allow_html=True,
    )


def _render_hero_banner(meta: dict[str, Any], evidence: dict[str, Any]) -> None:
    verified = bool(meta.get("latest_batch_verified"))
    batch_id = html.escape(str(meta.get("latest_batch_id") or "No batch yet"))
    n_fix = int(meta.get("latest_batch_n_fixtures") or 0)
    scope = evidence.get("scope") or {}
    n_final = html.escape(str(scope.get("n_matches_formatted") or "3,040"))
    h_supp = html.escape(str(scope.get("hypotheses_supported") or "13"))
    h_tot = html.escape(str(scope.get("hypotheses_tested") or "13"))

    pill_cls = "verified" if verified else "unverified"
    pill_txt = (
        f"LIVE · {batch_id} VERIFIED PRE-KICKOFF ({n_fix} FIXTURES)"
        if verified
        else f"LIVE · {batch_id} ({'UNVERIFIED' if meta.get('latest_batch_id') else 'AWAITING FIXTURES'})"
    )

    hero_html = f"""
<div class="epl-hero">
  <div class="epl-hero-grid">
    <div class="epl-hero-copy">
      <div class="epl-live-pill {pill_cls}">
        <span class="epl-live-dot"></span>
        <span>{pill_txt}</span>
      </div>
      <div class="epl-hero-title">Premier League AI Match Predictor</div>
      <div class="epl-hero-sub">
        Probabilistic Win / Draw / Loss forecasts powered by a frozen 5-model ensemble
        trained on 26 seasons of match results &amp; shots — zero bookmaker odds in training.
      </div>
      <div class="epl-stat-strip">
        <div class="epl-stat-chip"><strong>5</strong> Diverse AI Models</div>
        <div class="epl-stat-chip"><strong>{n_final}</strong> Held-Out Matches</div>
        <div class="epl-stat-chip"><strong>{h_supp}/{h_tot}</strong> Hypotheses Verified</div>
      </div>
    </div>
    <div class="epl-hero-stage">
      <svg viewBox="0 0 540 185" width="100%" height="185" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Animated footballer kicking a football across a stadium pitch">
        <defs>
          <linearGradient id="pitchGrad" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stop-color="#064e3b" stop-opacity="0.35"/>
            <stop offset="50%" stop-color="#059669" stop-opacity="0.55"/>
            <stop offset="100%" stop-color="#064e3b" stop-opacity="0.35"/>
          </linearGradient>
          <linearGradient id="arcGrad" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stop-color="#34d399"/>
            <stop offset="60%" stop-color="#fbbf24"/>
            <stop offset="100%" stop-color="#818cf8"/>
          </linearGradient>
        </defs>
        <!-- Pitch surface & markings -->
        <rect x="8" y="138" width="524" height="36" rx="10" fill="url(#pitchGrad)" stroke="rgba(52,211,153,0.35)" stroke-width="1"/>
        <line x1="22" y1="156" x2="518" y2="156" stroke="rgba(255,255,255,0.22)" stroke-width="1.5" stroke-dasharray="6 6"/>
        <ellipse cx="265" cy="156" rx="44" ry="10" fill="none" stroke="rgba(255,255,255,0.22)" stroke-width="1.5"/>

        <!-- Goalpost & animated net -->
        <g class="hero-net">
          <path d="M 465 56 L 516 56 L 522 142 L 465 142 Z" fill="rgba(255,255,255,0.08)" stroke="rgba(226,232,240,0.45)" stroke-width="1.5"/>
          <line x1="478" y1="56" x2="482" y2="142" stroke="rgba(226,232,240,0.22)" stroke-width="1"/>
          <line x1="492" y1="56" x2="497" y2="142" stroke="rgba(226,232,240,0.22)" stroke-width="1"/>
          <line x1="506" y1="56" x2="510" y2="142" stroke="rgba(226,232,240,0.22)" stroke-width="1"/>
          <line x1="465" y1="78" x2="518" y2="78" stroke="rgba(226,232,240,0.22)" stroke-width="1"/>
          <line x1="465" y1="100" x2="519" y2="100" stroke="rgba(226,232,240,0.22)" stroke-width="1"/>
          <line x1="465" y1="121" x2="520" y2="121" stroke="rgba(226,232,240,0.22)" stroke-width="1"/>
        </g>
        <path d="M 465 144 L 465 54 L 518 54" fill="none" stroke="#f8fafc" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>

        <!-- Trajectory probability arc -->
        <path class="hero-trail" d="M 96 134 Q 268 18 492 108" fill="none" stroke="url(#arcGrad)" stroke-width="3.5" stroke-linecap="round"/>

        <!-- Floating probability callout badges on pitch -->
        <g opacity="0.92">
          <rect x="195" y="18" width="130" height="24" rx="12" fill="rgba(15,23,42,0.85)" stroke="rgba(52,211,153,0.55)" stroke-width="1"/>
          <text x="260" y="34" text-anchor="middle" fill="#6ee7b7" font-family="sans-serif" font-size="11" font-weight="700">P(H) · P(D) · P(A)</text>
        </g>

        <!-- Stylized Footballer Silhouette -->
        <g>
          <!-- Shadow -->
          <ellipse cx="64" cy="146" rx="24" ry="5" fill="rgba(0,0,0,0.45)"/>
          <!-- Head -->
          <circle cx="62" cy="54" r="10.5" fill="#f8fafc"/>
          <!-- Torso (leaning dynamically into kick) -->
          <path d="M 59 66 L 73 70 L 66 104 L 50 100 Z" fill="#10b981"/>
          <!-- Back arm -->
          <path d="M 56 72 L 36 86" stroke="#f8fafc" stroke-width="5.5" stroke-linecap="round"/>
          <!-- Front balance arm -->
          <path d="M 70 74 L 90 66" stroke="#f8fafc" stroke-width="5.5" stroke-linecap="round"/>
          <!-- Planted left leg -->
          <path d="M 55 101 L 47 125 L 44 143" fill="none" stroke="#e2e8f0" stroke-width="6.5" stroke-linecap="round" stroke-linejoin="round"/>
          <!-- Kicking right leg (animated swing) -->
          <g class="hero-kick-leg">
            <path d="M 65 102 L 77 122 L 88 138" fill="none" stroke="#34d399" stroke-width="6.5" stroke-linecap="round" stroke-linejoin="round"/>
            <line x1="86" y1="138" x2="96" y2="136" stroke="#f8fafc" stroke-width="4.5" stroke-linecap="round"/>
          </g>
        </g>

        <!-- Animated Football -->
        <g class="hero-ball">
          <circle cx="96" cy="134" r="9.5" fill="#ffffff" stroke="#0f172a" stroke-width="1.8"/>
          <polygon points="96,128 100,131 98.5,136 93.5,136 92,131" fill="#0f172a"/>
          <line x1="96" y1="125" x2="96" y2="128" stroke="#0f172a" stroke-width="1.3"/>
          <line x1="100" y1="131" x2="104" y2="130" stroke="#0f172a" stroke-width="1.3"/>
          <line x1="92" y1="131" x2="88" y2="130" stroke="#0f172a" stroke-width="1.3"/>
        </g>
      </svg>
    </div>
  </div>
</div>
"""
    st.markdown(hero_html, unsafe_allow_html=True)


def _render_scroll_kick_divider() -> None:
    """Scroll-driven footballer kickoff bar (progresses with scroll in modern browsers)."""
    st.markdown(
        """
<div class="scroll-kick-wrap">
  <div class="scroll-kick-caption">Scroll-Linked Matchday Kickoff · Match-by-Match Probabilities Below</div>
  <svg viewBox="0 0 820 84" width="100%" height="76" xmlns="http://www.w3.org/2000/svg" aria-label="Scroll-animated footballer kicking a ball across pitch">
    <line x1="16" y1="68" x2="804" y2="68" stroke="rgba(52,211,153,0.38)" stroke-width="2" stroke-dasharray="8 6"/>
    <!-- Goal marker on right -->
    <path d="M 762 68 L 762 18 L 798 18 L 802 68" fill="rgba(255,255,255,0.06)" stroke="#f8fafc" stroke-width="2.5" stroke-linejoin="round"/>
    <!-- Scroll-grown ball trail -->
    <path class="scroll-trail" d="M 78 60 Q 410 4 748 58" fill="none" stroke="#34d399" stroke-width="3" stroke-linecap="round"/>
    <!-- Footballer on left -->
    <g>
      <circle cx="48" cy="18" r="7" fill="#f8fafc"/>
      <path d="M 45 26 L 56 29 L 51 48 L 41 46 Z" fill="#10b981"/>
      <path d="M 43 31 L 30 40" stroke="#f8fafc" stroke-width="4" stroke-linecap="round"/>
      <path d="M 54 31 L 67 27" stroke="#f8fafc" stroke-width="4" stroke-linecap="round"/>
      <path d="M 44 47 L 39 66" stroke="#e2e8f0" stroke-width="4.5" stroke-linecap="round"/>
      <g class="scroll-leg">
        <path d="M 51 47 L 64 62" stroke="#34d399" stroke-width="4.5" stroke-linecap="round"/>
      </g>
    </g>
    <!-- Scroll-driven football -->
    <g class="scroll-ball">
      <circle cx="78" cy="60" r="8" fill="#ffffff" stroke="#0f172a" stroke-width="1.6"/>
      <polygon points="78,55 81.5,58 80,62.5 76,62.5 74.5,58" fill="#0f172a"/>
    </g>
  </svg>
</div>
        """,
        unsafe_allow_html=True,
    )


def _stacked_prob_bar_html(
    p_h: float, p_d: float, p_a: float, home: str, away: str, is_market: bool = False
) -> str:
    w_h = max(0.0, min(100.0, p_h * 100.0))
    w_d = max(0.0, min(100.0, p_d * 100.0))
    w_a = max(0.0, 100.0 - w_h - w_d)
    cls_h, cls_d, cls_a = ("seg-mh", "seg-md", "seg-ma") if is_market else ("seg-h", "seg-d", "seg-a")
    bar_cls = "stacked-bar market" if is_market else "stacked-bar"
    lbl_h = f"{html.escape(home)} {w_h:.1f}%" if w_h >= 24 else f"{w_h:.1f}%"
    lbl_d = f"Draw {w_d:.1f}%" if w_d >= 18 else f"{w_d:.1f}%"
    lbl_a = f"{html.escape(away)} {w_a:.1f}%" if w_a >= 24 else f"{w_a:.1f}%"
    return (
        f'<div class="{bar_cls}">'
        f'<div class="seg {cls_h}" style="width:{w_h:.2f}%">{lbl_h}</div>'
        f'<div class="seg {cls_d}" style="width:{w_d:.2f}%">{lbl_d}</div>'
        f'<div class="seg {cls_a}" style="width:{w_a:.2f}%">{lbl_a}</div>'
        f"</div>"
    )


def _render_upcoming_comparison_chart(upcoming_df: pd.DataFrame) -> None:
    """Interactive Altair hover chart comparing Model vs Bet365 Win Probabilities."""
    records: list[dict[str, Any]] = []
    for _, r in upcoming_df.iterrows():
        fixture = f"{r['home_team']} vs {r['away_team']}"
        records.append({
            "Fixture": fixture,
            "Source": "AI Ensemble P(Home)",
            "Probability": round(float(r["pH"]) * 100.0, 1),
        })
        if pd.notna(r.get("b365_pH")):
            records.append({
                "Fixture": fixture,
                "Source": "Bet365 Implied P(Home)",
                "Probability": round(float(r["b365_pH"]) * 100.0, 1),
            })
    if not records:
        return

    chart_df = pd.DataFrame(records)
    chart = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusEnd=5)
        .encode(
            y=alt.Y("Fixture:N", sort=None, title=None, axis=alt.Axis(labelLimit=240)),
            yOffset=alt.YOffset("Source:N"),
            x=alt.X("Probability:Q", title="Home Win Probability (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color(
                "Source:N",
                scale=alt.Scale(
                    domain=["AI Ensemble P(Home)", "Bet365 Implied P(Home)"],
                    range=["#10b981", "#f59e0b"],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["Fixture:N", "Source:N", alt.Tooltip("Probability:Q", format=".1f", title="P(Home) %")],
        )
        .properties(height=max(180, len(upcoming_df) * 34))
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart, width="stretch")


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

    # Interactive controls for demo exploration (defaults show all fixtures)
    f_col1, f_col2 = st.columns([2, 1])
    team_query = f_col1.text_input("Search team", value="", placeholder="Filter by club name (e.g., Arsenal, Liverpool)...")
    conf_choice = f_col2.selectbox("Confidence filter", options=["All", "High", "Medium", "Low"], index=0)

    filtered_df = upcoming_df.copy()
    if team_query.strip():
        q = team_query.strip().lower()
        mask = (
            filtered_df["home_team"].astype(str).str.lower().str.contains(q, regex=False)
            | filtered_df["away_team"].astype(str).str.lower().str.contains(q, regex=False)
        )
        filtered_df = filtered_df[mask].reset_index(drop=True)
    if conf_choice != "All":
        filtered_df = filtered_df[filtered_df["confidence_label"].astype(str) == conf_choice].reset_index(drop=True)

    if filtered_df.empty:
        st.info("No fixtures match the current filter. Clear the search or select 'All'.")
        return

    st.subheader("AI Ensemble vs Bet365 Market Overview")
    _render_upcoming_comparison_chart(filtered_df)

    st.subheader("Fixture Forecast Summary")
    summary_rows: list[dict[str, Any]] = []
    for _, row in filtered_df.iterrows():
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

    _render_scroll_kick_divider()

    st.subheader("Match-by-Match Breakdown")
    for idx, (_, row) in enumerate(filtered_df.iterrows()):
        home = str(row["home_team"])
        away = str(row["away_team"])
        kickoff_uk = str(row.get("kickoff_uk") or f"{row['date']} {row.get('time', '')} (UK time)").strip()
        p_h, p_d, p_a = float(row["pH"]), float(row["pD"]), float(row["pA"])
        max_prob = float(row.get("max_prob", max(p_h, p_d, p_a)))
        most_likely_code = str(row.get("most_likely") or ("H", "D", "A")[int(pd.Series([p_h, p_d, p_a]).idxmax())])
        most_likely_text = _most_likely_display(most_likely_code, home, away)
        conf_label = str(row.get("confidence_label") or "Unknown")
        conf_cls = {"High": "pill-high", "Medium": "pill-medium", "Low": "pill-low"}.get(conf_label, "pill-low")

        b_h, b_d, b_a = row.get("b365_pH"), row.get("b365_pD"), row.get("b365_pA")
        has_b365 = pd.notna(b_h) and pd.notna(b_d) and pd.notna(b_a)

        model_bar = _stacked_prob_bar_html(p_h, p_d, p_a, home, away, is_market=False)
        if has_b365:
            q_h, q_d, q_a = float(b_h), float(b_d), float(b_a)
            market_block = (
                f'<div class="bar-row-label"><span>Bet365 Market Benchmark (Not Model Input)</span>'
                f'<span>H {q_h*100:.1f}% · D {q_d*100:.1f}% · A {q_a*100:.1f}%</span></div>'
                + _stacked_prob_bar_html(q_h, q_d, q_a, home, away, is_market=True)
            )
        else:
            market_block = '<div class="bar-row-label"><span>Bet365 Market Benchmark</span><span>Not posted at batch generation</span></div>'

        delay_ms = min(idx * 55, 450)
        card_html = f"""
<div class="match-card" role="region" aria-label="{html.escape(home)} vs {html.escape(away)}" style="animation-delay:{delay_ms}ms;">
  <div class="match-card-top">
    <div class="match-teams">{html.escape(home)}<span class="match-vs">vs</span>{html.escape(away)}</div>
    <div class="match-badges">
      <span class="pill pill-kickoff">{html.escape(kickoff_uk)}</span>
      <span class="pill pill-pick">Pick: {html.escape(most_likely_text)}</span>
      <span class="pill {conf_cls}">{html.escape(conf_label)} ({max_prob * 100:.1f}%)</span>
    </div>
  </div>
  <div class="bar-row-label">
    <span>AI Ensemble Forecast (Simple Average)</span>
    <span>H {p_h*100:.1f}% · D {p_d*100:.1f}% · A {p_a*100:.1f}%</span>
  </div>
  {model_bar}
  {market_block}
</div>
"""
        st.markdown(card_html, unsafe_allow_html=True)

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

    # Visual anti-hindsight verification audit cards
    verified_batches = scores.get("verified_batches") or []
    unverified_batches = scores.get("unverified_batches") or []
    if verified_batches or unverified_batches:
        st.subheader("Anti-Hindsight Git Verification Audit")
        for vb in verified_batches:
            st.markdown(
                f"""
<div class="audit-card ok">
  <strong style="color:#34d399;">VERIFIED PRE-KICKOFF · {html.escape(str(vb.get('batch_id')))}</strong>
  <span style="color:#cbd5e1;"> — {int(vb.get('n_fixtures') or 0)} fixture(s), {int(vb.get('n_played') or 0)} scored</span><br/>
  <span style="color:#94a3b8;font-size:13.5px;">{html.escape(str(vb.get('reason') or ''))}</span>
</div>
                """,
                unsafe_allow_html=True,
            )
        for ub in unverified_batches:
            st.markdown(
                f"""
<div class="audit-card bad">
  <strong style="color:#f87171;">EXCLUDED (UNVERIFIED) · {html.escape(str(ub.get('batch_id')))}</strong>
  <span style="color:#cbd5e1;"> — {int(ub.get('n_fixtures') or 0)} fixture(s) excluded from scoring</span><br/>
  <span style="color:#94a3b8;font-size:13.5px;">{html.escape(str(ub.get('reason') or ''))}</span>
</div>
                """,
                unsafe_allow_html=True,
            )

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

    head_row = next((r for r in table_rows if r.get("role") == "Headline"), {})
    b365_row = next((r for r in table_rows if r.get("role") == "Primary Benchmark"), {})
    base_row = next((r for r in table_rows if r.get("role") == "Naive Baseline"), {})

    # Visual KPI Hero Strip (all numbers interpolated from evidence_numbers.json)
    st.markdown(
        f"""
<div class="kpi-grid">
  <div class="kpi-tile emerald">
    <div class="kpi-label">Headline Ensemble RPS</div>
    <div class="kpi-val">{html.escape(str(head_row.get('rps', '—')))}</div>
    <div class="kpi-note">Beats baseline ({html.escape(str(base_row.get('rps', '—')))}) &amp; all 5 base learners</div>
  </div>
  <div class="kpi-tile indigo">
    <div class="kpi-label">Pre-Registered Tests</div>
    <div class="kpi-val">{html.escape(str(scope.get('hypotheses_supported', '—')))} / {html.escape(str(scope.get('hypotheses_tested', '—')))}</div>
    <div class="kpi-note">Supported across {html.escape(str(scope.get('n_matches_formatted', '—')))} held-out matches</div>
  </div>
  <div class="kpi-tile amber">
    <div class="kpi-label">Top-20% Confidence Acc</div>
    <div class="kpi-val">{html.escape(str(findings.get('confidence', {}).get('accuracy_top_20', '—')))}</div>
    <div class="kpi-note">Up from {html.escape(str(findings.get('confidence', {}).get('accuracy_top_100', '—')))} overall</div>
  </div>
  <div class="kpi-tile coral">
    <div class="kpi-label">Gap vs Bet365 Market</div>
    <div class="kpi-val">{html.escape(str(findings.get('ensemble_vs_bet365', {}).get('rps_diff', '—')))}</div>
    <div class="kpi-note">Bet365 benchmark: {html.escape(str(b365_row.get('rps', '—')))} RPS</div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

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

    # Interactive Altair RPS leaderboard bar chart
    if table_rows:
        chart_df = pd.DataFrame([
            {
                "Method": r["method"],
                "Role": r["role"],
                "RPS": float(r["rps_full"]),
                "Accuracy": r["accuracy"],
                "Log Loss": r["log_loss"],
            }
            for r in table_rows
        ]).sort_values("RPS")
        rps_chart = (
            alt.Chart(chart_df)
            .mark_bar(cornerRadiusEnd=6)
            .encode(
                y=alt.Y("Method:N", sort=alt.EncodingSortField(field="RPS", order="ascending"), title=None, axis=alt.Axis(labelLimit=280)),
                x=alt.X("RPS:Q", title="Pooled RPS (Lower is Better)", scale=alt.Scale(domain=[0.18, 0.245])),
                color=alt.Color(
                    "Role:N",
                    scale=alt.Scale(
                        domain=["Primary Benchmark", "Headline", "Base Learner", "Naive Baseline"],
                        range=["#f59e0b", "#10b981", "#64748b", "#ef4444"],
                    ),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=["Method:N", "Role:N", alt.Tooltip("RPS:Q", format=".4f"), "Log Loss:N", "Accuracy:N"],
            )
            .properties(height=300)
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(rps_chart, width="stretch")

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

    _inject_custom_css()

    meta = _load_json(DATA_DIR / "meta.json")
    scores = _load_json(DATA_DIR / "forward_scores.json")
    upcoming_df = _load_upcoming_csv(DATA_DIR / "upcoming.csv")
    evidence = _load_json(EVIDENCE_PATH)

    _render_hero_banner(meta, evidence)
    st.warning(BANNER_TEXT)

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
