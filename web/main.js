/* ============================================================
   main.js — data binding, motion, charts and interactivity
   ============================================================ */

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const lerp = (a, b, t) => a + (b - a) * t;
const easeOut = (t) => 1 - Math.pow(1 - t, 3);

const fmt = (v, d = 4) => (v === null || v === undefined || Number.isNaN(v) ? "—" : Number(v).toFixed(d));
const pct = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? "—" : `${(Number(v) * 100).toFixed(d)}%`);
const int = (v) => Number(v).toLocaleString("en-US");

const results = {
  ensemble: "0.2014",
  benchmark: "0.1966",
};

const MODEL_META = [
  {
    key: "ensemble", kernel: "simple_average", title: "Simple Average Ensemble", kind: "Combiner · headline",
    desc: "Equal-weight mean of the five probability vectors. Pre-registered ladder rule kept it over weighted vote and stacking.",
    cls: "is-ensemble",
  },
  {
    key: "elo", kernel: "none", title: "Elo + Ordered Logit", kind: "Statistical",
    desc: "Sequential team ratings, mapped to three outcomes by an ordered logit with two thresholds.",
  },
  {
    key: "logistic_regression", kernel: "full_uniform", title: "Logistic Regression", kind: "Machine learning",
    desc: "Multinomial linear model on 32 home-minus-away difference features plus five missing-pattern flags.",
  },
  {
    key: "dixon_coles", kernel: "exp_h1", title: "Dixon-Coles", kind: "Statistical · Poisson",
    desc: "Bivariate Poisson goal model with attack, defence, home advantage and a low-score correction.",
  },
  {
    key: "random_forest", kernel: "full_uniform", title: "Random Forest", kind: "Machine learning",
    desc: "500 trees over the full 100-feature set with training-window-only median imputation.",
  },
  {
    key: "lightgbm", kernel: "full_uniform", title: "LightGBM", kind: "Machine learning",
    desc: "Gradient-boosted trees with native missing-value handling and shallow regularised leaves.",
  },
  {
    key: "bet365", kernel: "market", title: "Bet365 Implied", kind: "Benchmark",
    desc: "Pre-match odds converted to probabilities by proportional margin removal. Never a feature.",
    cls: "is-benchmark",
  },
  {
    key: "expanding_class_frequency", kernel: "expanding", title: "Historical Frequencies", kind: "Naive baseline",
    desc: "Expanding class frequencies since the start of the data — no football knowledge at all.",
  },
];

const SHORT_NAMES = {
  ensemble: "Simple Average (ours)",
  elo: "Elo + Ordered Logit",
  logistic_regression: "Logistic Regression",
  dixon_coles: "Dixon-Coles (exp_h1)",
  random_forest: "Random Forest",
  lightgbm: "LightGBM",
  bet365: "Bet365 Implied",
  expanding_class_frequency: "Historical Frequencies",
};

const SERIES_META = {
  ensemble: { label: "Our ensemble", color: "#34d399" },
  bet365: { label: "Bet365 benchmark", color: "#fbbf24" },
  elo: { label: "Elo + Ordered Logit", color: "#38bdf8" },
  dixon_coles: { label: "Dixon-Coles (exp_h1)", color: "#a78bfa" },
};

const DECAY_NAMES = {
  "dixon_coles|exp_h1": "Dixon-Coles · exp_h1",
  "dixon_coles|full_uniform": "Dixon-Coles · full_uniform",
  "elo|none": "Elo · none",
  "logistic_regression|full_uniform": "Logistic Regression",
  "random_forest|full_uniform": "Random Forest",
  "lightgbm|full_uniform": "LightGBM",
};

/* ---------------- loader & chrome ---------------- */

function runLoader() {
  const loader = $("#loader");
  const fill = $("#loader-fill");
  const pctEl = $("#loader-pct");
  if (!loader) return;
  const start = performance.now();
  const dur = 900;
  const step = (now) => {
    const t = clamp((now - start) / dur, 0, 1);
    const p = Math.round(easeOut(t) * 100);
    if (fill) fill.style.width = `${p}%`;
    if (pctEl) pctEl.textContent = `${p}%`;
    if (t < 1) requestAnimationFrame(step);
    else {
      loader.classList.add("done");
      document.body.classList.add("loaded");
      setTimeout(() => loader.remove(), 800);
    }
  };
  requestAnimationFrame(step);
}

function setupScrollChrome() {
  const bar = $("#scroll-progress");
  const veil = $(".scene-veil");
  const glow = $("#cursor-glow");
  const nav = $("#nav");
  const journey = $("#journey");
  const caps = $$(".jcap");

  const pointer = { x: window.innerWidth / 2, y: window.innerHeight / 2, tx: window.innerWidth / 2, ty: window.innerHeight / 2, active: false };
  window.addEventListener("pointermove", (e) => {
    pointer.tx = e.clientX; pointer.ty = e.clientY;
    if (!pointer.active) {
      pointer.active = true;
      document.body.classList.add("has-pointer");
      pointer.x = e.clientX; pointer.y = e.clientY;
    }
  }, { passive: true });

  let lastActive = -2;
  let jEnd = 0;

  const tick = () => {
    const doc = document.documentElement;
    const max = Math.max(1, doc.scrollHeight - window.innerHeight);
    const t = clamp(window.scrollY / max, 0, 1);
    if (bar) bar.style.transform = `scaleX(${t})`;
    if (veil) {
      // keep the 3D scene bright through the hero and the journey, dim it under the content sections
      const y = window.scrollY;
      let v;
      if (y <= jEnd) v = 0.05 + 0.14 * clamp(jEnd > 0 ? y / jEnd : 0, 0, 1);
      else v = 0.19 + 0.66 * clamp((y - jEnd) / Math.max(1, window.innerHeight * 0.9), 0, 1);
      veil.style.setProperty("--veil", v.toFixed(3));
    }
    if (nav) nav.classList.toggle("scrolled", window.scrollY > 40);

    if (glow) {
      pointer.x = lerp(pointer.x, pointer.tx, 0.12);
      pointer.y = lerp(pointer.y, pointer.ty, 0.12);
      glow.style.transform = `translate3d(${pointer.x}px, ${pointer.y}px, 0)`;
    }

    // journey captions driven straight from geometry (independent of the 3D scene)
    if (journey && caps.length) {
      const rect = journey.getBoundingClientRect();
      const total = Math.max(1, rect.height - window.innerHeight);
      const p = clamp(-rect.top / total, 0, 1);
      jEnd = Math.max(0, rect.bottom - window.innerHeight + window.scrollY);
      const thresholds = [0.17, 0.36, 0.54, 0.7];
      let idx = 0;
      for (const th of thresholds) if (p >= th) idx += 1;
      if (idx !== lastActive) {
        lastActive = idx;
        caps.forEach((c, i) => c.classList.toggle("active", i === idx));
      }
      // subtle parallax fade for the captions
      caps.forEach((c, i) => {
        if (i !== idx) return;
        const local = clamp((p - (i === 0 ? 0 : thresholds[i - 1])) / 0.16, 0, 1);
        c.style.setProperty("--jp", local.toFixed(3));
      });
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

/* ---------------- scroll reveals ---------------- */

function setupReveals() {
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      e.target.classList.add("in");
      io.unobserve(e.target);
    }
  }, { threshold: 0.14, rootMargin: "0px 0px -6% 0px" });

  const register = (root = document) => {
    $$("[data-reveal], .reveal", root).forEach((el, i) => {
      if (el.classList.contains("in")) return;
      if (!el.style.getPropertyValue("--rd")) {
        const siblings = el.parentElement ? Array.from(el.parentElement.children).indexOf(el) : i;
        el.style.setProperty("--rd", `${Math.min(6, Math.max(0, siblings)) * 70}ms`);
      }
      io.observe(el);
    });
  };
  register();
  return { register };
}

function setupCounters() {
  const els = $$("[data-count]");
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      const el = e.target;
      io.unobserve(el);
      if (el.dataset.counted === "1") return;
      el.dataset.counted = "1";
      const target = Number(el.dataset.count);
      const isInt = el.dataset.format === "int";
      const start = performance.now();
      const dur = 1400;
      const step = (now) => {
        const t = clamp((now - start) / dur, 0, 1);
        const v = Math.round(easeOut(t) * target);
        el.textContent = isInt ? int(v) : String(v);
        if (t < 1) requestAnimationFrame(step);
        else el.textContent = isInt ? int(target) : String(target);
      };
      requestAnimationFrame(step);
    }
  }, { threshold: 0.5 });
  els.forEach((el) => io.observe(el));
}

function setupNavSpy() {
  const links = $$(".nav-links a");
  const map = new Map();
  links.forEach((a) => {
    const id = a.getAttribute("href")?.slice(1);
    const sec = id && document.getElementById(id);
    if (sec) map.set(sec, a);
  });
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      links.forEach((l) => l.classList.remove("active"));
      const a = map.get(e.target);
      if (a) a.classList.add("active");
    }
  }, { rootMargin: "-42% 0px -52% 0px" });
  map.forEach((_, sec) => io.observe(sec));
}

function setupTilt() {
  if (window.matchMedia("(pointer: coarse)").matches) return;
  document.addEventListener("pointermove", (e) => {
    const card = e.target.closest?.(".tilt");
    $$(".tilt").forEach((c) => {
      if (c !== card) { c.style.transform = ""; return; }
      const r = c.getBoundingClientRect();
      const rx = ((e.clientY - r.top) / r.height - 0.5) * -5;
      const ry = ((e.clientX - r.left) / r.width - 0.5) * 5;
      c.style.transform = `perspective(900px) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg) translateY(-3px)`;
    });
  }, { passive: true });
  document.addEventListener("pointerleave", () => $$(".tilt").forEach((c) => { c.style.transform = ""; }));
}

/* ---------------- content builders ---------------- */

function buildStats(data) {
  const el = $("#stat-grid");
  if (!el) return;
  const cards = [
    { n: 26, label: "Seasons · 2000/01 → 2025/26" },
    { n: 9880, label: "Matches ingested" },
    { n: 46, label: "Canonical clubs" },
    { n: 100, label: "Pre-kickoff features" },
    { n: 0, label: "Nulls in core + shots" },
    { n: 183, label: "Odds columns quarantined" },
    { n: 8, label: "Recency kernels tested" },
    { n: 42, label: "Seed · one source of randomness" },
  ];
  el.innerHTML = cards.map((c, i) => `
    <div class="card glass stat-card" data-reveal style="--rd:${i * 60}ms">
      <b data-count="${c.n}" data-format="int">0</b>
      <span>${c.label}</span>
    </div>`).join("");
}

function buildSplits(data) {
  const el = $("#splits");
  if (!el) return;
  const order = [
    ["tune", ""],
    ["dev", ""],
    ["final", "split-final"],
  ];
  el.innerHTML = order.map(([key, cls], i) => {
    const s = data.splits?.[key];
    if (!s) return "";
    return `
      <div class="split ${cls}" data-reveal style="--rd:${i * 90}ms">
        <div class="split-label">${s.label}</div>
        <div class="split-range">${s.range}</div>
        <div class="split-meta">${s.seasons} seasons · ${int(s.matches)} matches</div>
      </div>`;
  }).join("");
}

function findFinalRow(data, key, kernel) {
  return (data.final_table || []).find((r) => r.model_key === key && r.kernel === kernel)
    || (data.final_table || []).find((r) => r.model_key === key);
}

function rpsBarPct(rps) {
  // lower RPS is better → longer bar
  return clamp(((0.24 - rps) / (0.24 - 0.19)) * 100, 6, 100);
}

function buildModels(data) {
  const grid = $("#model-grid");
  if (!grid) return;
  const rows = MODEL_META.map((m) => ({ ...m, row: findFinalRow(data, m.key, m.kernel) })).filter((m) => m.row);
  grid.innerHTML = rows.map((m, i) => `
    <article class="model-card tilt ${m.cls || ""}" data-reveal style="--rd:${Math.min(i, 5) * 70}ms">
      <div class="model-top">
        <span class="model-name">${m.title}</span>
      </div>
      <div class="model-kind">${m.kind}</div>
      <p class="model-desc">${m.desc}</p>
      <div class="model-rps">${fmt(m.row.rps)}<small>RPS</small></div>
      <div class="model-bar"><i data-fill="${rpsBarPct(m.row.rps)}"></i></div>
      <div class="model-foot">
        <span>Log loss ${fmt(m.row.log_loss)}</span>
        <span>Acc ${m.row.accuracy_display || pct(m.row.accuracy / 100)}</span>
      </div>
    </article>`).join("");
}

function buildProbabilityMetrics(data) {
  const el = $("#prob-metrics");
  if (!el) return;
  const row = findFinalRow(data, "ensemble", "simple_average");
  const metrics = [
    { v: row ? fmt(row.rps) : "0.2014", l: "RPS · primary" },
    { v: row ? row.accuracy_display : "53.78%", l: "Accuracy (argmax)" },
    { v: row ? fmt(row.log_loss) : "0.9744", l: "Log loss" },
    { v: row ? fmt(row.macro_f1) : "0.3944", l: "Macro-F1" },
    { v: row ? fmt(row.brier) : "0.5784", l: "Brier score" },
  ];
  el.innerHTML = metrics.map((m) => `<div class="big-metric"><b>${m.v}</b><span>${m.l}</span></div>`).join("");
}

function buildFeatureBars(data) {
  const el = $("#feature-bars");
  if (!el) return;
  const groups = data.feature_groups || [];
  const maxN = Math.max(...groups.map((g) => g.n), 1);
  el.innerHTML = groups.map((g) => `
    <div class="fb-row" title="${g.note}">
      <span class="fb-name">${g.name}</span>
      <span class="fb-n">${g.n}</span>
      <div class="fb-track"><i data-fill="${(g.n / maxN) * 100}"></i></div>
    </div>`).join("") + `<div class="fb-note">Total 100 features · every one computed from matches with Date &lt; D</div>`;
}

function buildLeaderboard(data) {
  const el = $("#leaderboard");
  if (!el) return;
  const rows = MODEL_META.map((m) => ({ ...m, row: findFinalRow(data, m.key, m.kernel) }))
    .filter((m) => m.row)
    .sort((a, b) => a.row.rps - b.row.rps);
  const best = rows[0].row.rps;
  el.innerHTML = rows.map((m, i) => `
    <div class="lb-row ${m.cls || ""} ${m.key === "expanding_class_frequency" ? "is-baseline" : ""}"
         style="--rd:${i * 60}ms" data-reveal>
      <span class="lb-name">${SHORT_NAMES[m.key] || m.title}</span>
      <div class="lb-track"><i data-fill="${rpsBarPct(m.row.rps)}"></i></div>
      <span class="lb-val">${fmt(m.row.rps)}</span>
    </div>`).join("");
  el.dataset.best = String(best);
}

function buildVerdict(data) {
  const el = $("#verdict");
  if (!el) return;
  const ours = findFinalRow(data, "ensemble", "simple_average");
  const bench = findFinalRow(data, "bet365", "market");
  const f = data.evidence?.findings?.ensemble_vs_bet365 || {};
  const rows = [
    { label: "Our ensemble · simple average", value: ours ? fmt(ours.rps) : "0.2014", cls: "" },
    { label: "Bet365 implied · primary benchmark", value: bench ? fmt(bench.rps) : "0.1966", cls: "" },
    { label: `Gap (ours − market)  ·  CI ${f.ci_95 || ""}`, value: f.rps_diff || "+0.00480", cls: "vd-gap" },
    { label: "Seasons matching the expected direction", value: f.seasons_matching || "7 / 8", cls: "" },
  ];
  el.innerHTML = rows.map((r) => `<div class="vd-row ${r.cls}"><span>${r.label}</span><b>${r.value}</b></div>`).join("");
}

/* ---------------- fixture explorer ---------------- */

function miniStack(p, cls = "") {
  const [h, d, a] = p || [0, 0, 0];
  return `<div class="mtrack ${cls}">
    <i class="mh" style="width:${(h * 100).toFixed(1)}%"></i>
    <i class="md" style="width:${(d * 100).toFixed(1)}%"></i>
    <i class="ma" style="width:${(a * 100).toFixed(1)}%"></i>
  </div>`;
}

function buildFixtures(data) {
  const list = $("#fixture-list");
  const detail = $("#fixture-detail");
  const fixtures = data.live?.upcoming || [];
  if (!list || !detail) return;
  if (!fixtures.length) {
    detail.innerHTML = `<p class="muted">No upcoming prediction batch is available in the snapshot.</p>`;
    return;
  }

  const pickLabel = (code, fx) => {
    if (code === "H") return `Home win · ${fx.home_team}`;
    if (code === "A") return `Away win · ${fx.away_team}`;
    return "Draw";
  };

  const render = (idx) => {
    const fx = fixtures[idx];
    const [h, d, a] = fx.ensemble;
    const maxP = Math.max(h, d, a);
    const code = fx.most_likely || (maxP === h ? "H" : maxP === a ? "A" : "D");
    const modelNames = [
      ["ensemble", "Ensemble"], ["dixon_coles", "Dixon-Coles"], ["elo", "Elo"],
      ["logistic_regression", "Logistic"], ["random_forest", "Rand. Forest"], ["lightgbm", "LightGBM"],
    ];
    const rows = modelNames.map(([key, label]) => {
      const p = key === "ensemble" ? fx.ensemble : fx.models?.[key];
      if (!p) return "";
      const mp = Math.max(...p);
      return `<div class="fx-model-row">
        <span class="mname">${label}</span>
        ${miniStack(p)}
        <span class="mnum">${(mp * 100).toFixed(1)}%</span>
      </div>`;
    }).join("");

    const b365 = fx.b365 && fx.b365.every((v) => v !== null && v !== undefined)
      ? `<div class="fx-model-row">
           <span class="mname">Bet365 implied</span>
           ${miniStack(fx.b365)}
           <span class="mnum">${(Math.max(...fx.b365) * 100).toFixed(1)}%</span>
         </div>`
      : "";

    detail.innerHTML = `
      <div class="fx-head">
        <span class="fx-teams">${fx.home_team} <span class="muted">vs</span> ${fx.away_team}</span>
        <span class="fx-meta">${fx.kickoff_uk || `${fx.date} ${fx.time}`}</span>
      </div>
      <div class="stacked" aria-label="Outcome probabilities">
        <i class="sh" style="width:${(h * 100).toFixed(1)}%">${h >= 0.14 ? `${(h * 100).toFixed(0)}%` : ""}</i>
        <i class="sd" style="width:${(d * 100).toFixed(1)}%">${d >= 0.14 ? `${(d * 100).toFixed(0)}%` : ""}</i>
        <i class="sa" style="width:${(a * 100).toFixed(1)}%">${a >= 0.14 ? `${(a * 100).toFixed(0)}%` : ""}</i>
      </div>
      <div class="fx-call">
        <span class="fx-pick">Argmax pick: ${pickLabel(code, fx)} <span class="pct">${(maxP * 100).toFixed(1)}%</span></span>
        <span class="fx-conf">confidence · ${fx.confidence_label || "—"}</span>
      </div>
      <div class="fx-model-rows">${rows}${b365}</div>
    `;
  };

  list.innerHTML = fixtures.map((fx, i) => `
    <button class="fx-chip${i === 0 ? " active" : ""}" data-idx="${i}" type="button">
      ${fx.home_team} <span style="opacity:.5">v</span> ${fx.away_team}
    </button>`).join("");

  list.addEventListener("click", (e) => {
    const btn = e.target.closest(".fx-chip");
    if (!btn) return;
    $$(".fx-chip", list).forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    render(Number(btn.dataset.idx));
  });
  render(0);
}

/* ---------------- Poisson playground ---------------- */

function setupPoisson() {
  const sliders = {
    lh: { el: $("#sl-lh"), out: $("#out-lh"), bar: $("#pm-h"), val: $("#pm-hv") },
    la: { el: $("#sl-la"), out: $("#out-la"), bar: $("#pm-a"), val: $("#pm-av") },
    rho: { el: $("#sl-rho"), out: $("#out-rho") },
  };
  const heat = $("#pm-heat");
  const argmaxEl = $("#pm-argmax");
  const barD = $("#pm-d");
  const valD = $("#pm-dv");
  if (!sliders.lh.el || !heat) return;

  const MAXG = 6;
  const fact = [1, 1, 2, 6, 24, 120, 720, 5040];
  const pois = (k, lam) => (Math.exp(-lam) * Math.pow(lam, k)) / fact[k];

  const tau = (i, j, lh, la, rho) => {
    if (i === 0 && j === 0) return 1 - lh * la * rho;
    if (i === 1 && j === 0) return 1 + la * rho;
    if (i === 0 && j === 1) return 1 + lh * rho;
    if (i === 1 && j === 1) return 1 - rho;
    return 1;
  };

  function update() {
    const lh = Number(sliders.lh.el.value);
    const la = Number(sliders.la.el.value);
    const rho = Number(sliders.rho.el.value);

    for (const s of Object.values(sliders)) {
      const min = Number(s.el.min), max = Number(s.el.max);
      s.el.style.setProperty("--fill", `${((Number(s.el.value) - min) / (max - min)) * 100}%`);
    }
    sliders.lh.out.textContent = lh.toFixed(2);
    sliders.la.out.textContent = la.toFixed(2);
    sliders.rho.out.textContent = rho.toFixed(2);

    const cell = [];
    let total = 0;
    for (let j = 0; j <= MAXG; j++) {
      cell[j] = [];
      for (let i = 0; i <= MAXG; i++) {
        let p = pois(i, lh) * pois(j, la) * tau(i, j, lh, la, rho);
        if (p < 0) p = 0;
        cell[j][i] = p;
        total += p;
      }
    }
    for (let j = 0; j <= MAXG; j++) for (let i = 0; i <= MAXG; i++) cell[j][i] /= total;

    let pH = 0, pD = 0, pA = 0, best = { p: -1, i: 0, j: 0 };
    for (let j = 0; j <= MAXG; j++) {
      for (let i = 0; i <= MAXG; i++) {
        const p = cell[j][i];
        if (i > j) pH += p;
        else if (i === j) pD += p;
        else pA += p;
        if (p > best.p) best = { p, i, j };
      }
    }

    sliders.lh.bar.style.width = `${(pH * 100).toFixed(1)}%`;
    barD.style.width = `${(pD * 100).toFixed(1)}%`;
    sliders.la.bar.style.width = `${(pA * 100).toFixed(1)}%`;
    sliders.lh.val.textContent = `${(pH * 100).toFixed(1)}%`;
    valD.textContent = `${(pD * 100).toFixed(1)}%`;
    sliders.la.val.textContent = `${(pA * 100).toFixed(1)}%`;
    const outcome = pH >= pD && pH >= pA ? "Home win" : pA >= pD && pA >= pH ? "Away win" : "Draw";
    argmaxEl.textContent = `Most likely scoreline: ${best.i} – ${best.j} · outcome ${outcome}`;

    // heat grid
    let html = `<div class="pm-axis"></div>`;
    for (let i = 0; i <= MAXG; i++) html += `<div class="pm-axis">${i}</div>`;
    for (let j = 0; j <= MAXG; j++) {
      html += `<div class="pm-axis">${j}</div>`;
      for (let i = 0; i <= MAXG; i++) {
        const p = cell[j][i];
        const t = Math.pow(clamp(p / Math.max(best.p, 1e-6), 0, 1), 0.55);
        const hue = 168 - 130 * t;
        const bg = `hsl(${hue.toFixed(0)} ${(55 + 32 * t).toFixed(0)}% ${(12 + 42 * t).toFixed(0)}%)`;
        const label = p >= 0.01 ? Math.round(p * 100) : "";
        const win = i === best.i && j === best.j ? " is-winner" : "";
        html += `<div class="pm-cell${win}" style="background:${bg}" title="${i}–${j}: ${(p * 100).toFixed(2)}%">${label}</div>`;
      }
    }
    heat.innerHTML = html;
  }

  Object.values(sliders).forEach((s) => s.el.addEventListener("input", update));
  update();
}

/* ---------------- charts ---------------- */

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  return el;
}

function lineChart(svg, { seasons, series, yPad = 0.004, yFmt = (v) => v.toFixed(3), animate = true }) {
  if (!svg) return;
  svg.innerHTML = "";
  const W = 900, H = 340;
  const m = { l: 62, r: 24, t: 22, b: 44 };
  const iw = W - m.l - m.r, ih = H - m.t - m.b;

  const allVals = series.flatMap((s) => s.values).filter((v) => typeof v === "number" && !Number.isNaN(v));
  if (!allVals.length) return;
  let lo = Math.min(...allVals), hi = Math.max(...allVals);
  const pad = Math.max(yPad, (hi - lo) * 0.18);
  lo -= pad; hi += pad;
  const x = (i) => m.l + (seasons.length === 1 ? iw / 2 : (i / (seasons.length - 1)) * iw);
  const y = (v) => m.t + ih - ((v - lo) / (hi - lo)) * ih;

  // grid + y axis
  const ticks = 5;
  for (let i = 0; i <= ticks; i++) {
    const v = lo + ((hi - lo) * i) / ticks;
    const yy = y(v);
    svg.appendChild(svgEl("line", {
      x1: m.l, x2: W - m.r, y1: yy, y2: yy,
      stroke: "rgba(148,163,184,0.14)", "stroke-width": 1, "stroke-dasharray": i === 0 ? "" : "3 6",
    }));
    const t = svgEl("text", {
      x: m.l - 10, y: yy + 4, "text-anchor": "end",
      fill: "rgba(159,176,204,0.85)", "font-size": 11.5, "font-family": "Inter, sans-serif",
    });
    t.textContent = yFmt(v);
    svg.appendChild(t);
  }

  // x labels
  seasons.forEach((s, i) => {
    const t = svgEl("text", {
      x: x(i), y: H - 16, "text-anchor": "middle",
      fill: "rgba(159,176,204,0.85)", "font-size": 11.5, "font-family": "Inter, sans-serif",
    });
    t.textContent = s;
    svg.appendChild(t);
  });

  // series
  series.forEach((s, si) => {
    const pts = s.values.map((v, i) => (typeof v === "number" && !Number.isNaN(v) ? { x: x(i), y: y(v), v } : null));
    const valid = pts.filter(Boolean);
    if (!valid.length) return;

    const d = valid.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(2)},${p.y.toFixed(2)}`).join(" ");
    const path = svgEl("path", {
      d, fill: "none", stroke: s.color, "stroke-width": s.width || 2.6,
      "stroke-linecap": "round", "stroke-linejoin": "round",
      "stroke-dasharray": s.dashed ? "7 7" : "",
      opacity: s.dashed ? 0.95 : 1,
    });
    if (animate && !s.dashed) {
      const len = 1400;
      path.setAttribute("stroke-dasharray", `${len}`);
      path.setAttribute("stroke-dashoffset", `${len}`);
      path.style.transition = "stroke-dashoffset 1.9s cubic-bezier(0.22,1,0.36,1)";
      requestAnimationFrame(() => requestAnimationFrame(() => path.setAttribute("stroke-dashoffset", "0")));
    }
    svg.appendChild(path);

    valid.forEach((p) => {
      const c = svgEl("circle", { cx: p.x, cy: p.y, r: s.width > 2.4 ? 4.4 : 3.2, fill: "#05070f", stroke: s.color, "stroke-width": 2 });
      c.style.opacity = "0";
      c.style.transition = "opacity 0.5s ease 0.5s";
      requestAnimationFrame(() => requestAnimationFrame(() => { c.style.opacity = "1"; }));
      const title = svgEl("title");
      title.textContent = `${s.label}: ${yFmt(p.v)}`;
      c.appendChild(title);
      svg.appendChild(c);
    });
  });
}

function buildSeasonChart(data) {
  const svg = $("#season-chart");
  const legend = $("#season-legend");
  if (!svg || !data.season_rps?.length) return;
  const seasons = data.seasons || Object.keys(data.season_rps[0].seasons);

  const pick = {
    ensemble: (r) => r.kernel === "simple_average" && /Headline/.test(r.method),
    bet365: (r) => r.kernel === "market",
    elo: (r) => r.kernel === "none",
    dixon_coles: (r) => r.kernel === "exp_h1" && /Dixon-Coles/.test(r.method) && /Base Learner 1/.test(r.method),
  };
  const series = Object.entries(pick).map(([key, test]) => {
    const row = data.season_rps.find(test);
    return {
      key,
      label: SERIES_META[key].label,
      color: SERIES_META[key].color,
      dashed: key === "bet365",
      width: key === "ensemble" ? 3.4 : 2.2,
      values: row ? seasons.map((s) => row.seasons[s]) : [],
    };
  }).filter((s) => s.values.some((v) => typeof v === "number"));

  let visible = new Set(series.map((s) => s.key));
  const draw = () => {
    lineChart(svg, { seasons, series: series.filter((s) => visible.has(s.key)), yPad: 0.003 });
    if (legend) {
      legend.innerHTML = series.map((s) => `
        <button type="button" class="${visible.has(s.key) ? "on" : ""}" data-key="${s.key}">
          <span class="sw" style="background:${s.color};${s.dashed ? `border-top:3px dashed ${s.color};background:none;height:0` : ""}"></span>${s.label}
        </button>`).join("");
      $$("button", legend).forEach((b) => b.addEventListener("click", () => {
        const k = b.dataset.key;
        if (visible.has(k) && visible.size > 1) visible.delete(k);
        else visible.add(k);
        draw();
      }));
    }
  };
  draw();

  const io = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (e.isIntersecting) { draw(); io.disconnect(); }
    }
  }, { threshold: 0.25 });
  io.observe(svg);
}

function buildDecayChart(data) {
  const svg = $("#decay-chart");
  const tabs = $("#decay-tabs");
  const title = $("#decay-title");
  if (!svg || !data.decay?.length || !tabs) return;

  const keys = [...new Set(data.decay.map((r) => `${r.model}|${r.kernel}`))];
  let current = keys.includes("dixon_coles|full_uniform") ? "dixon_coles|full_uniform" : keys[0];

  const draw = () => {
    const rows = data.decay.filter((r) => `${r.model}|${r.kernel}` === current).sort((a, b) => a.horizon - b.horizon);
    const seasons = rows.map((r) => `h=${r.horizon}`);
    if (title) title.textContent = `RPS by horizon · ${DECAY_NAMES[current] || current}`;
    lineChart(svg, {
      seasons,
      series: [
        { label: "Frozen", color: "#fb7185", values: rows.map((r) => r.frozen), width: 3 },
        { label: "Retrained walk-forward", color: "#34d399", values: rows.map((r) => r.retrained), width: 2.4 },
        { label: "Bet365", color: "#fbbf24", values: rows.map((r) => r.bet365), dashed: true, width: 2 },
      ],
      yPad: 0.004,
    });
    tabs.innerHTML = keys.map((k) => `
      <button type="button" class="decay-tab ${k === current ? "active" : ""}" data-key="${k}">${DECAY_NAMES[k] || k}</button>`).join("");
    $$(".decay-tab", tabs).forEach((b) => b.addEventListener("click", () => {
      current = b.dataset.key;
      draw();
    }));
    const legend = $("#decay-legend");
    if (legend) {
      legend.innerHTML = `
        <span><span class="sw" style="background:#fb7185"></span>Frozen at 2017/18</span>
        <span><span class="sw" style="background:#34d399"></span>Retrained walk-forward</span>
        <span><span class="sw bench"></span>Bet365 benchmark</span>`;
    }
  };
  draw();

  const io = new IntersectionObserver((entries) => {
    for (const e of entries) if (e.isIntersecting) { draw(); io.disconnect(); }
  }, { threshold: 0.25 });
  io.observe(svg);
}

function buildHypotheses(data) {
  const el = $("#hyp-grid");
  if (!el) return;
  const hyps = data.hypotheses || [];
  el.innerHTML = hyps.map((h, i) => `
    <article class="hyp-card" data-reveal style="--rd:${Math.min(i, 6) * 50}ms">
      <div class="hyp-top">
        <span class="hyp-id">${h.id}</span>
        <span class="hyp-status">${h.status}</span>
      </div>
      <p class="hyp-claim">${h.claim}</p>
      <div class="hyp-est">
        <span>metric · ${h.metric}</span>
        <b>${h.estimate}</b>
      </div>
      <div class="hyp-est">
        <span>95% CI ${h.ci}</span>
        <span>${h.seasons}</span>
      </div>
    </article>`).join("");
}

function buildLive(data) {
  const badges = $("#live-badges");
  const metrics = $("#live-metrics");
  const batches = $("#live-batches");
  const meta = data.live?.meta || {};
  const scores = data.live?.scores || {};

  if (badges) {
    const verified = Boolean(meta.latest_batch_verified);
    const head = scores.cumulative_metrics?.headline || {};
    badges.innerHTML = `
      <div class="live-badge ${verified ? "ok" : "warn"}">
        <div class="lb-k">Latest batch</div>
        <div class="lb-v">${meta.latest_batch_id || "—"}</div>
        <div class="split-meta">${meta.latest_batch_n_fixtures ?? "—"} fixtures · ${meta.latest_batch_n_played ?? "—"} played</div>
      </div>
      <div class="live-badge ${verified ? "ok" : "warn"}">
        <div class="lb-k">Verification</div>
        <div class="lb-v">${verified ? "Verified pre-kickoff" : "Unverified"}</div>
        <div class="split-meta">committed ${meta.latest_batch_first_commit_utc || "—"}</div>
      </div>
      <div class="live-badge">
        <div class="lb-k">Season progress</div>
        <div class="lb-v">${scores.n_total_played_season ?? "—"} played</div>
        <div class="split-meta">${scores.n_verified_batches ?? 0} verified · ${scores.n_unverified_batches ?? 0} unverified batches</div>
      </div>`;
    if (head && head.n_matches) {
      metrics.innerHTML = `
        <div class="big-metric"><b>${int(head.n_matches)}</b><span>verified matches scored</span></div>
        <div class="big-metric"><b>${fmt(head.rps)}</b><span>RPS</span></div>
        <div class="big-metric"><b>${pct(head.accuracy)}</b><span>accuracy (${head.n_correct}/${head.n_matches})</span></div>
        <div class="big-metric"><b>[${pct(head.wilson_low, 0)}, ${pct(head.wilson_high, 0)}]</b><span>Wilson 95% CI</span></div>`;
    } else {
      metrics.innerHTML = `<p class="muted">No verified match has been scored yet. Small samples cannot show accuracy — the interval is reported with every number.</p>`;
    }
  }

  if (batches) {
    const list = meta.batches || [];
    batches.innerHTML = list.map((b) => `
      <div class="batch-row">
        <span class="bid">${b.batch_id}</span>
        <span class="breason">${b.reason}</span>
        <span class="bstatus ${b.verified ? "ok" : "no"}">${b.status}</span>
      </div>`).join("") || `<p class="muted">No batches recorded yet.</p>`;
  }
}

/* ---------------- boot ---------------- */

async function boot() {
  runLoader();
  setupScrollChrome();
  setupTilt();
  setupCounters();
  setupNavSpy();

  // hero title split
  const title = $("#hero-title");
  if (title) {
    const text = title.textContent.trim();
    let idx = 0;
    title.innerHTML = text.split(" ").map((word) => {
      const chars = [...word].map((ch) => `<span class="ch" style="--i:${idx++}">${ch === "<" ? "&lt;" : ch}</span>`).join("");
      idx += 3;
      return `<span class="hword" style="display:inline-block;white-space:nowrap">${chars}</span>`;
    }).join(" ");
  }

  const reveals = setupReveals();

  let data = null;
  try {
    const res = await fetch("data/site_data.json", { cache: "no-cache" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    data = await res.json();
  } catch (err) {
    console.error("[site] could not load data/site_data.json:", err);
  }

  if (data) {
    buildStats(data);
    buildSplits(data);
    buildModels(data);
    buildProbabilityMetrics(data);
    buildFeatureBars(data);
    buildLeaderboard(data);
    buildVerdict(data);
    buildFixtures(data);
    buildSeasonChart(data);
    buildDecayChart(data);
    buildHypotheses(data);
    buildLive(data);

    const ours = findFinalRow(data, "ensemble", "simple_average");
    const bench = findFinalRow(data, "bet365", "market");
    if (ours && $("#hs-ours")) $("#hs-ours").textContent = fmt(ours.rps);
    if (bench && $("#hs-market")) $("#hs-market").textContent = fmt(bench.rps);
  }

  setupPoisson();
  reveals.register();
  setupCounters();

  // animate bars when they scroll into view
  const barIO = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      const el = e.target;
      barIO.unobserve(el);
      requestAnimationFrame(() => { el.style.width = `${el.dataset.fill}%`; });
    }
  }, { threshold: 0.35 });
  $$("[data-fill]").forEach((el) => barIO.observe(el));
}

boot().catch((err) => console.error("[site] boot failed:", err));
