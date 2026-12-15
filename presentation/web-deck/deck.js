/* ═══════════════════════════════════════════════════════════════════
   STRIKERRL — deck controller
   Edit the CONFIG block below to plug in your real team, course,
   instructor, date and links. Everything else adapts automatically.
   ═══════════════════════════════════════════════════════════════════ */
'use strict';

const CONFIG = {
  course:     'CS-272 Artificial Intelligence',
  instructor: 'Dr. Sohail Iqbal',
  date:       '15 December 2026',
  github:     'https://github.com/jawadrao149/AI-project',
  youtube:    'https://www.youtube.com/watch?v=oOfTAp6sZq8&feature=youtu.be',
  team: [
    { name: 'Rao Ahmed Shehryar Aleem', reg: '542830' },
    { name: 'Rao Jawad',                reg: '546040' },
    { name: 'M. Shayan',                reg: '544810' }
  ]
};

/* Speaker notes (toggled with N) */
const NOTES = [
  'Open on EPL Prob: every Premier League match is forecast as three probabilities — home, draw, away. 26 seasons, 9,880 matches, a 3,040-match locked final test. Team names and roll numbers appear on this slide only; the GitHub link is live and the YouTube placeholder should be replaced with the demo video link. The 3D stadium is our own CSS scene, echoing the project\'s Three.js website.',
  'We predict [pH, pD, pA] before kickoff from results and team shots dated strictly earlier (Date < D); odds are quarantined as a benchmark, never a feature. Football is low-scoring and high-variance, so accuracy alone misleads — RPS scores the whole probability vector. Target users: analysts, forecasting researchers, students and club R&D.',
  'Three existing families: Elo ratings with an ordered logit (0.2033 RPS in our grid), Poisson / Dixon-Coles goals models (0.2062 with exp_h1), and classifiers on rolling shots (LogReg 0.2027, RF 0.2032, LightGBM 0.2040). Our baseline is historical class frequencies at 0.2350 RPS; the Bet365 market is 0.1966 — an external reference, never a feature.',
  'Data is football-data.co.uk E0.csv: 26 seasons, 9,880 matches, 46 reconciled clubs. Raw files untouched — encoding and format quirks are fixed in ingestion. 100 pre-kickoff features, all built with Date < D, with a hiatus reset after 200 days. Splits: tune 2008/09–2012/13, dev 2013/14–2017/18, locked final test 2018/19–2025/26 (3,040 matches).',
  'Approach: average the probability vectors of five learners — Dixon-Coles, Elo + ordered logit, logistic regression, random forest and LightGBM. Selection was pre-registered: exp_h1 only for Dixon-Coles, full_uniform for ML and Elo; simple average beat weighted vote and stacking; temperature scaling was rejected. Primary metric is RPS, reported with log loss, Brier, accuracy and macro-F1.',
  'Implementation: Python 3.11, pandas, scikit-learn, LightGBM; a Streamlit dashboard, a Three.js website, 93 pytest tests, GitHub Actions for the live forward test with a 60-minute kickoff gate, and a SHA-256 manifest locking the final test. Contribution bars are role-based — names stay on slide 1.',
  'Headline result on the 3,040 locked final-test matches: ensemble 0.2014 RPS, 0.9744 log loss, 53.78% accuracy. It beats every single model — Elo at 0.2033 by −0.00188 (CI excludes zero, 7/8 seasons) — and the baseline at 0.2350. Bet365 still wins at 0.1966: gap +0.00480, CI [+0.00324, +0.00638], market ahead in 7/8 seasons. All 13 pre-registered hypotheses supported.',
  'Successes: the ensemble wins; recency weighting is model-specific — exp_h1 helps Dixon-Coles by −0.00666 RPS but hurts ML by +0.00167 to +0.00262; confidence is honest — max_prob vs error Spearman −0.471 over 8/8 seasons; frozen ML models show no decay. Failures and limits: market still ahead, frozen Dixon-Coles decays +0.00305 at h ≥ 2 (7/7 seasons), temperature scaling rejected, draws hard (macro-F1 0.394), aggregate shots only.',
  'Demo: the actual shipped system — the project\'s Three.js website with its night-stadium hero, the interactive Poisson playground and the benchmark leaderboard; plus the Streamlit dashboard and the automated pre-kickoff forward test. Screenshots are from our own web/ folder.',
  'Close: the ensemble reaches 0.2014 RPS, beating all five base learners and the 0.2350 baseline; the market ceiling is 0.1966; kernel effects are model-specific; frozen Dixon-Coles decays while ML does not. Next: xG event data, lineups and injuries, hierarchical Bayesian strengths, neural sequence models. References and credits are on the right.'
];

const PAD = n => String(n).padStart(2, '0');
const $  = (s, r) => (r || document).querySelector(s);
const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));
const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const params = new URLSearchParams(location.search);
const STILL = reduced || params.get('still') === '1';

const stage    = $('#stage');
const slides   = $$('.slide');
const dotsNav  = $('#dots');
const progFill = $('#progFill');
const curNum   = $('#curNum');
const tbTitle  = $('#tbTitle');
const notesBox = $('#notes');
const notesTxt = $('#notesText');

let current = -1;
let timers  = [];
let renderLoop = null;

/* ── 1 · CONFIG injection ─────────────────────────────────────── */
(function injectConfig() {
  $('#metaCourse').textContent     = CONFIG.course;
  $('#metaInstructor').textContent = CONFIG.instructor;
  $('#metaDate').textContent       = CONFIG.date;
  $('#linkGh').href = CONFIG.github;
  $('#linkYt').href = CONFIG.youtube;

  const grid = $('#teamGrid');
  grid.innerHTML = CONFIG.team.map(m => {
    const initials = m.name.split(/\s+/).filter(w => /^[A-Za-z]/.test(w)).slice(0, 2).map(w => w[0].toUpperCase()).join('');
    return `<div class="team-card">
      <span class="tc-av">${initials}</span>
      <span class="tc-txt">
        <span class="tc-name">${m.name}</span>
        <span class="tc-reg">Reg. No. <b>${m.reg}</b></span>
      </span>
    </div>`;
  }).join('');
})();

/* ── 2 · stage scaling + confetti canvas alignment ────────────── */
const cf = $('#confetti');
const cctx = cf.getContext('2d');

function fit() {
  const k = Math.min(window.innerWidth / 1600, window.innerHeight / 900);
  stage.style.setProperty('--k', k);
  const r = stage.getBoundingClientRect();
  cf.style.left = r.left + 'px';
  cf.style.top = r.top + 'px';
  cf.style.width = r.width + 'px';
  cf.style.height = r.height + 'px';
}

/* ── 3 · dots nav ─────────────────────────────────────────────── */
slides.forEach((s, i) => {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = 'dot';
  b.setAttribute('aria-label', `Slide ${i + 1}: ${s.dataset.title}`);
  b.innerHTML = `<span>${PAD(i + 1)} · ${s.dataset.title}</span><i></i>`;
  b.addEventListener('click', () => go(i));
  dotsNav.appendChild(b);
});
const dotEls = $$('.dot', dotsNav);

/* ── 4 · slide side-effects ───────────────────────────────────── */
const TERM_LINES = [
  '<i>$</i> <b>python -m src.data.ingest</b>',
  '26 seasons · 9,880 matches · 46 clubs · 0 core nulls',
  '<i>$</i> <b>python -m src.features.build</b>',
  '100 pre-kickoff features · <em>Date &lt; D</em> · hiatus reset &gt; 200 days',
  '<i>$</i> <b>pytest -q</b>',
  '<em>93 passed, 0 skipped</em> · leakage guards green · seed 42',
  '<i>$</i> <b>python -m src.experiments.run_final</b>',
  'final test locked · 3,040 matches · RPS 0.2014 · 13/13 hypotheses',
  '<i>$</i> <b>python -m src.live.should_predict &amp;&amp; predict</b>',
  '10 fixtures · earliest kickoff 1,842 min away → batch committed'
];

function startTerminal() {
  const body = $('#termBody');
  body.innerHTML = TERM_LINES.map(l => `<span class="ln">${l}</span>`).join('');
  const lines = $$('.ln', body);
  if (STILL) { lines.forEach(l => l.classList.add('in')); return; }
  let i = 0;
  const step = () => {
    if (i < lines.length) {
      lines[i].classList.add('in');
      i++;
      timers.push(setTimeout(step, i === 1 ? 380 : 300));
    } else {
      timers.push(setTimeout(() => {
        lines.forEach(l => l.classList.remove('in'));
        i = 0;
        timers.push(setTimeout(step, 500));
      }, 3600));
    }
  };
  step();
}

function startCounters(slide) {
  $$('[data-count]', slide).forEach(el => {
    const raw = parseFloat(el.dataset.count);
    if (!isFinite(raw)) return;
    const dec = parseInt(el.dataset.dec || '0', 10);
    const fmt = el.dataset.fmt || '';
    const pre = el.dataset.pre || '';
    const suf = el.dataset.suf || '';
    const d = parseFloat(getComputedStyle(el).getPropertyValue('--d')) || 0;
    const dur = 1400;
    const render = v => {
      let n;
      if (fmt === 'compact') n = v >= 1e6 ? (v / 1e6).toFixed(1).replace(/\.0$/, '') + ' M' : v.toLocaleString('en-US');
      else if (fmt === 'int') n = Math.round(v).toLocaleString('en-US');
      else n = v.toFixed(dec);
      el.textContent = pre + n + suf;
    };
    if (STILL) { render(raw); return; }
    render(0);
    const t0 = performance.now() + d * 1000 + 180;
    const tick = now => {
      const p = Math.min(1, Math.max(0, (now - t0) / dur));
      const e = 1 - Math.pow(1 - p, 3);
      render(raw * e);
      if (p < 1) timers.push(requestAnimationFrame(tick));
    };
    timers.push(requestAnimationFrame(tick));
  });
}

function hideGoalFlash(slide) {
  // nothing to reset in CSS — animations restart when .is-on is toggled
}

/* title-slide confetti timing: the ball crosses the line at ~0.345 × 8 s */
const TITLE_CYCLE = 8000;
const DEMO_LEN = 4400;
let titleBurstTimer = null;
function startTitleBursts() {
  const fire = () => {
    burst(1352, 430, 64, { spread: 0.85, up: 1 });
    burst(1330, 420, 22, { spread: 1.3, up: 0.85, colors: ['#ffffff', '#c8ff3d'] });
    titleBurstTimer = setTimeout(fire, TITLE_CYCLE);
  };
  stopTitleBursts();
  if (STILL) return;
  titleBurstTimer = setTimeout(fire, TITLE_CYCLE * 0.355 + 90);
}
function stopTitleBursts() {
  if (titleBurstTimer) { clearTimeout(titleBurstTimer); titleBurstTimer = null; }
}

function demoBurst() {
  burst(1300, 500, 54, { spread: 0.85, up: 1 });
  burst(1280, 490, 20, { spread: 1.3, up: 0.85, colors: ['#ffffff', '#c8ff3d'] });
}

function startDemo(slide) {
  const btn = $('#replayBtn');
  if (btn && !btn.dataset.bound) {
    btn.dataset.bound = '1';
    btn.addEventListener('click', e => {
      e.stopPropagation();
      replay();
    });
  }
  if (STILL) return;
  timers.push(setTimeout(() => demoBurst(), DEMO_LEN * 0.36 + 90));
}

function runSlideSideEffects(slide, idx) {
  if (idx === 5) startTerminal();                // slide 6
  if (idx === 0) startTitleBursts();             // slide 1
  if (idx === 8) startDemo(slide);               // slide 9
  startCounters(slide);
}

function clearTimers() {
  timers.forEach(t => { clearTimeout(t); cancelAnimationFrame(t); });
  timers = [];
  stopTitleBursts();
}

/* ── 5 · navigation & transitions ─────────────────────────────── */
function show(idx, opts) {
  opts = opts || {};
  idx = Math.max(0, Math.min(slides.length - 1, idx));
  if (idx === current && !opts.replay) return;
  const dir = idx >= current ? 1 : -1;
  const prev = current >= 0 ? slides[current] : null;
  const next = slides[idx];

  clearTimers();

  if (opts.replay && idx === current) {
    // restart a slide in place
    const s = slides[idx];
    s.classList.remove('is-on');
    void s.offsetWidth;
    s.classList.add('is-on');
    runSlideSideEffects(s, idx);
    return;
  }

  // outgoing
  if (prev) {
    prev.classList.remove('is-active');
    prev.classList.add(dir > 0 ? 'is-out-fwd' : 'is-out-back');
    setTimeout(() => {
      if (prev.classList.contains('is-active')) return;
      prev.classList.remove('is-on', 'is-out-fwd', 'is-out-back');
      prev.style.cssText = '';
    }, 860);
  }

  // incoming
  next.classList.remove('is-out-fwd', 'is-out-back', 'is-active');
  if (STILL) {
    next.classList.add('is-on', 'is-active');
  } else {
    next.style.transition = 'none';
    next.style.transform = dir > 0
      ? 'translate3d(190px,0,0) scale(.94) rotateY(-5deg)'
      : 'translate3d(-190px,0,0) scale(.94) rotateY(5deg)';
    next.style.opacity = '0';
    next.style.filter = 'blur(8px)';
    next.classList.add('is-on');
    void next.offsetWidth;
    next.style.transition = '';
    next.style.transform = '';
    next.style.opacity = '';
    next.style.filter = '';
    requestAnimationFrame(() => {
      next.classList.add('is-active');
    });
  }

  current = idx;

  // chrome
  curNum.textContent = PAD(idx + 1);
  notesTxt.textContent = NOTES[idx] || '';
  tbTitle.textContent = `${PAD(idx + 1)} · ${next.dataset.title}`;
  progFill.style.width = ((idx + 1) / slides.length * 100) + '%';
  dotEls.forEach((d, i) => d.classList.toggle('is-active', i === idx));
  document.title = `${PAD(idx + 1)} · ${next.dataset.title} — EPL Prob · CS-272`;
  try { history.replaceState(null, '', '#s' + (idx + 1)); } catch (e) {}

  hideGoalFlash(next);
  runSlideSideEffects(next, idx);
}

function go(idx) { show(idx); }
function next() { if (current < slides.length - 1) show(current + 1); }
function prev() { if (current > 0) show(current - 1); }
function replay() {
  show(current, { replay: true });
}
function goLast() { show(slides.length - 1); }

/* ── 6 · keyboard, wheel, touch, click ────────────────────────── */
const helpBox = $('#help');
function toggleHelp(force) {
  const open = force !== undefined ? force : helpBox.hidden;
  helpBox.hidden = !open;
}
$('#helpClose').addEventListener('click', () => toggleHelp(false));
helpBox.addEventListener('click', e => { if (e.target === helpBox) toggleHelp(false); });
$('#btnNotes').addEventListener('click', e => { e.stopPropagation(); toggleNotes(); });
$('#btnFs').addEventListener('click', e => { e.stopPropagation(); toggleFs(); });

function toggleNotes() {
  const open = !notesBox.classList.contains('is-open');
  notesBox.classList.toggle('is-open', open);
  notesBox.setAttribute('aria-hidden', String(!open));
  $('#btnNotes').style.borderColor = open ? 'rgba(200,255,61,.55)' : '';
}

function toggleFs() {
  if (!document.fullscreenElement) {
    (document.documentElement.requestFullscreen || document.documentElement.webkitRequestFullscreen || (() => {})).call(document.documentElement);
  } else {
    (document.exitFullscreen || document.webkitExitFullscreen || (() => {})).call(document);
  }
}

window.addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const tag = (e.target.tagName || '').toLowerCase();
  if (tag === 'input' || tag === 'textarea') return;
  const k = e.key;

  if (k === 'ArrowRight' || k === 'ArrowDown' || k === ' ' || k === 'PageDown' || k === 'Enter') {
    if (k === 'Enter' && e.target.tagName === 'BUTTON') return;
    e.preventDefault(); if (!helpBox.hidden) { toggleHelp(false); return; }
    next(); return;
  }
  if (k === 'ArrowLeft' || k === 'ArrowUp' || k === 'PageUp' || k === 'Backspace') {
    e.preventDefault(); if (!helpBox.hidden) { toggleHelp(false); return; }
    prev(); return;
  }
  if (k === 'Home') { e.preventDefault(); show(0); return; }
  if (k === 'End')  { e.preventDefault(); goLast(); return; }
  if (/^[0-9]$/.test(k)) {
    e.preventDefault();
    const i = k === '0' ? 9 : parseInt(k, 10) - 1;
    if (i < slides.length) show(i);
    return;
  }
  const low = k.toLowerCase();
  if (low === 'r') { e.preventDefault(); replay(); return; }
  if (low === 'n') { e.preventDefault(); toggleNotes(); return; }
  if (low === 'f') { e.preventDefault(); toggleFs(); return; }
  if (low === 'h') { e.preventDefault(); stage.classList.toggle('chrome-hidden'); return; }
  if (low === 'p') { e.preventDefault(); window.print(); return; }
  if (k === '?' || k === '/') { e.preventDefault(); toggleHelp(); return; }
  if (k === 'Escape') { toggleHelp(false); return; }
});

/* wheel */
let wheelLock = 0;
window.addEventListener('wheel', e => {
  if (e.ctrlKey) return;
  const now = performance.now();
  if (now < wheelLock) return;
  const d = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
  if (Math.abs(d) < 40) return;
  wheelLock = now + 950;
  if (d > 0) next(); else prev();
}, { passive: true });

/* touch swipe */
let tx = 0, ty = 0, tt = 0;
stage.addEventListener('touchstart', e => {
  const t = e.changedTouches[0]; tx = t.clientX; ty = t.clientY; tt = performance.now();
}, { passive: true });
stage.addEventListener('touchend', e => {
  const t = e.changedTouches[0];
  const dx = t.clientX - tx, dy = t.clientY - ty;
  if (performance.now() - tt > 700) return;
  if (Math.abs(dx) > 55 && Math.abs(dx) > Math.abs(dy)) { dx < 0 ? next() : prev(); }
}, { passive: true });

/* click / tap to advance (ignores interactive elements & text selection) */
const deckEl = $('#deck');
stage.addEventListener('click', e => {
  if (e.target.closest('button, a, #notes, #help, #topbar, #dots, .shot-frame')) return;
  if (String(window.getSelection ? window.getSelection() : '') .length) return;
  next();
});

/* ── 7 · ambience + confetti canvas ───────────────────────────── */
const amb = $('#ambient');
const actx = amb.getContext('2d');
const AW = 1600, AH = 900;

function makeSprite(color, size) {
  const c = document.createElement('canvas');
  const s = size * 2;
  c.width = c.height = s;
  const g = c.getContext('2d');
  const grad = g.createRadialGradient(size, size, 0, size, size, size);
  grad.addColorStop(0, color);
  grad.addColorStop(0.35, color);
  grad.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = grad;
  g.beginPath(); g.arc(size, size, size, 0, Math.PI * 2); g.fill();
  return c;
}
const SPR = {
  white: makeSprite('rgba(235,255,242,.85)', 10),
  lime:  makeSprite('rgba(200,255,61,.8)', 11),
  cyan:  makeSprite('rgba(76,228,255,.75)', 10),
  gold:  makeSprite('rgba(255,210,63,.7)', 9)
};
const SPR_KEYS = Object.keys(SPR);

const rnd = (a, b) => a + Math.random() * (b - a);
/* keep the backdrop quiet: few, small, low-contrast motes so text stays the focus */
const AMB_KEYS = ['white', 'white', 'white', 'lime', 'white', 'cyan'];
const ambient = Array.from({ length: 34 }, () => ({
  x: rnd(0, AW), y: rnd(0, AH),
  vx: rnd(4, 15), vy: rnd(-11, -2),
  s: rnd(0.32, 1.15), sp: AMB_KEYS[(Math.random() * AMB_KEYS.length) | 0],
  ph: rnd(0, Math.PI * 2), tw: rnd(0.5, 1.6)
}));

let confetti = [];
const CONF_COLORS = ['#c8ff3d', '#4ce4ff', '#ffd23f', '#ff7a2e', '#ff3d7f', '#ffffff'];

function burst(x, y, count, o) {
  if (STILL) return;
  o = o || {};
  const sp = o.spread || 1;
  for (let i = 0; i < count; i++) {
    const ang = -Math.PI / 2 + rnd(-1, 1) * 0.9 * sp;      // upward fan
    const spd = rnd(160, 700) * (o.up || 1);
    confetti.push({
      x: x + rnd(-40, 40), y: y + rnd(-24, 24),
      vx: Math.cos(ang) * spd + rnd(-40, 40),
      vy: Math.sin(ang) * spd,
      w: rnd(5, 10), h: rnd(3, 5.5),
      rot: rnd(0, Math.PI * 2), vr: rnd(-9, 9),
      col: (o.colors || CONF_COLORS)[(Math.random() * (o.colors || CONF_COLORS).length) | 0],
      life: 0, max: rnd(1.5, 3.0), round: Math.random() < 0.25
    });
  }
  if (!renderLoop) startLoop();
}
function clearConfetti() { confetti = []; cctx.clearRect(0, 0, AW, AH); }

let lastT = 0;
function startLoop() {
  if (renderLoop || STILL) return;
  lastT = performance.now();
  renderLoop = requestAnimationFrame(frame);
}
function frame(t) {
  const dt = Math.min(0.05, (t - lastT) / 1000 || 0.016);
  lastT = t;

  // ambience
  actx.clearRect(0, 0, AW, AH);
  if (!document.hidden) {
    for (let i = 0; i < ambient.length; i++) {
      const p = ambient[i];
      p.x += p.vx * dt; p.y += p.vy * dt;
      if (p.x > AW + 30) p.x = -30;
      if (p.y < -30) p.y = AH + 30;
      const tw = 0.35 + 0.65 * (0.5 + 0.5 * Math.sin(t / 1000 * p.tw + p.ph));
      const s = SPR[p.sp];
      const size = 12 * p.s * 2;
      actx.globalAlpha = 0.3 * tw;
      actx.drawImage(s, p.x - size / 2, p.y - size / 2, size, size);
    }
    actx.globalAlpha = 1;
  }

  // confetti
  cctx.clearRect(0, 0, AW, AH);
  if (confetti.length) {
    for (let i = confetti.length - 1; i >= 0; i--) {
      const c = confetti[i];
      c.life += dt;
      if (c.life > c.max || c.y > AH + 40) { confetti.splice(i, 1); continue; }
      c.vy += 780 * dt;
      c.vx *= (1 - 0.55 * dt);
      c.x += c.vx * dt; c.y += c.vy * dt;
      c.rot += c.vr * dt;
      const k = 1 - Math.pow(c.life / c.max, 3);
      cctx.save();
      cctx.globalAlpha = Math.max(0, k);
      cctx.translate(c.x, c.y);
      cctx.rotate(c.rot);
      cctx.fillStyle = c.col;
      if (c.round) { cctx.beginPath(); cctx.arc(0, 0, c.w / 2, 0, Math.PI * 2); cctx.fill(); }
      else cctx.fillRect(-c.w / 2, -c.h / 2, c.w, c.h * (0.4 + 0.6 * Math.abs(Math.sin(c.rot * 1.3))));
      cctx.restore();
    }
    if (!confetti.length) cctx.clearRect(0, 0, AW, AH);
  }

  renderLoop = requestAnimationFrame(frame);
}

/* ── 8 · boot ─────────────────────────────────────────────────── */
function initialIndex() {
  const m = /#s(\d+)/i.exec(location.hash || '');
  if (m) return Math.min(slides.length - 1, Math.max(0, parseInt(m[1], 10) - 1));
  const q = parseInt(params.get('slide') || '0', 10);
  if (q >= 1) return Math.min(slides.length - 1, q - 1);
  return 0;
}

fit();
window.addEventListener('resize', fit);
if (window.ResizeObserver) new ResizeObserver(fit).observe(document.documentElement);
/* the stage is a fixed 1600×900 canvas: it must never scroll (focus / anchoring can try) */
['scroll', 'scrollend'].forEach(evt => stage.addEventListener(evt, () => {
  if (stage.scrollLeft || stage.scrollTop) { stage.scrollLeft = 0; stage.scrollTop = 0; }
}, { passive: true }));
window.addEventListener('focusin', () => requestAnimationFrame(() => { if (stage.scrollLeft || stage.scrollTop) { stage.scrollLeft = 0; stage.scrollTop = 0; } }));

slides.forEach((s, i) => {
  // pre-arm: first paint shows slide 0 without waiting
  if (i !== initialIndex()) s.classList.remove('is-on');
});

if (STILL) {
  document.documentElement.classList.add('still');
}

const start = initialIndex();
current = -1;
show(start);
if (!STILL) startLoop();

/* Print / PDF: freeze animations into their final frames while printing */
window.addEventListener('beforeprint', () => {
  if (!STILL) document.documentElement.classList.add('still', 'printing');
});
window.addEventListener('afterprint', () => {
  if (!STILL) document.documentElement.classList.remove('still', 'printing');
});
if (params.get('print')) {
  window.addEventListener('load', () => setTimeout(() => window.print(), 400));
}
