import { $, fmt, pct, slider, seg, chart, legend, setStatus, rng, std, mean } from './kit.js';
import * as M from './mc.js';
import { price as bsPrice } from './bs.js';

let type = 'call', seed = 20260521;
const S = slider('S', { fmt: (v) => `$${v}`, onInput: schedule });
const K = slider('K', { fmt: (v) => `$${v}`, onInput: schedule });
const T = slider('T', { fmt: (v) => `${v.toFixed(2)} yr`, onInput: schedule });
const SIG = slider('sig', { fmt: (v) => pct(v, 0), onInput: schedule });
const R = slider('r', { fmt: (v) => pct(v, 1), onInput: schedule });
const NP = slider('N', { fmt: (v) => fmt(nPaths(v)), onInput: schedule });
const B = slider('B', { fmt: (v) => `$${v}`, onInput: () => drawBarrier() });
seg('type', (v) => { type = v; schedule(); });
function nPaths(v) { return Math.round(10 ** v / 2) * 2; }
const inputs = () => ({ S: S.get(), K: K.get(), T: T.get(), r: R.get(), sigma: SIG.get() });

let timer = 0;
function schedule() { clearTimeout(timer); timer = setTimeout(runAll, 60); }

// ───────── canvas helpers ─────────
function canvas(id) {
  const c = $(id), dpr = Math.min(2, window.devicePixelRatio || 1), w = c.clientWidth, h = c.clientHeight;
  c.width = w * dpr; c.height = h * dpr;
  const g = c.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
  return { g, w, h };
}
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

// ───────── section 1: simulate ─────────
function drawPaths(i, ST) {
  const { g, w, h } = canvas('paths');
  const r = rng(seed + 7), steps = 100, show = 70, histW = Math.min(110, w * 0.22), plotW = w - histW - 16;
  const sim = M.paths(i, show, steps, r.n);
  const all = [...sim.P, ...ST.slice(0, 4000)];
  const lo = Math.max(0, Math.min(...all) * 0.95), hi = Math.min(Math.max(...all), i.S * 3.2) * 1.02;
  const y = (v) => h - 18 - ((v - lo) / (hi - lo)) * (h - 30);
  const x = (t) => 8 + (t / steps) * plotW;
  const up = css('--up'), dn = css('--dn');
  for (let p = 0; p < show; p++) {
    const end = sim.P[steps * show + p], itm = type === 'call' ? end > i.K : end < i.K;
    g.strokeStyle = itm ? up : 'rgba(255,255,255,.35)'; g.globalAlpha = itm ? 0.55 : 0.3; g.lineWidth = 1;
    g.beginPath(); for (let t = 0; t <= steps; t++) { const v = sim.P[t * show + p]; t ? g.lineTo(x(t), y(v)) : g.moveTo(x(t), y(v)); } g.stroke();
  }
  g.globalAlpha = 1;
  // strike
  g.setLineDash([4, 4]); g.strokeStyle = css('--ink-3'); g.beginPath(); g.moveTo(8, y(i.K)); g.lineTo(w - 4, y(i.K)); g.stroke(); g.setLineDash([]);
  g.fillStyle = css('--ink-2'); g.font = '11px system-ui'; g.fillText(`strike $${i.K}`, 12, y(i.K) - 5);
  g.fillText('today', 8, h - 4); g.textAlign = 'right'; g.fillText('expiry', 8 + plotW, h - 4); g.textAlign = 'left';
  // terminal histogram
  const bins = 40, cnt = new Array(bins).fill(0); for (const v of ST) { const b = Math.floor(((v - lo) / (hi - lo)) * bins); if (b >= 0 && b < bins) cnt[b]++; }
  const mx = Math.max(...cnt), bh = (h - 30) / bins, x0 = plotW + 16;
  for (let b = 0; b < bins; b++) {
    const mid = lo + (b + 0.5) * (hi - lo) / bins, itm = type === 'call' ? mid > i.K : mid < i.K;
    g.fillStyle = itm ? up : 'rgba(255,255,255,.25)'; g.globalAlpha = itm ? 0.6 : 1;
    g.fillRect(x0, y(lo + (b + 1) * (hi - lo) / bins), (cnt[b] / mx) * (histW - 4), Math.max(1, bh - 1));
  }
  g.globalAlpha = 1; g.fillStyle = css('--ink-3'); g.fillText('where it ends', x0, 12);
}

function simulate(i) {
  const N = nPaths(NP.get()), r = rng(seed);
  const res = M.european(i, type, N, r.n);
  const bs = bsPrice(i, type);
  $('paths-cap').textContent = `70 of ${fmt(N)} drawn · green paths finish in the money`;
  const z = (res.price - bs) / res.se;
  $('sim-kpis').innerHTML = `
    <div><dt>Monte Carlo price</dt><dd>$${res.price.toFixed(3)}</dd><span>± $${(1.96 * res.se).toFixed(3)} (95%)</span></div>
    <div><dt>Black-Scholes formula</dt><dd>$${bs.toFixed(3)}</dd><span>the exact answer</span></div>
    <div><dt>Miss, in standard errors</dt><dd>${z >= 0 ? '+' : '−'}${Math.abs(z).toFixed(2)}</dd><span>${Math.abs(z) < 1.96 ? 'inside the 95% band ✓' : 'outside: happens 1 run in 20'}</span></div>
    <div><dt>Paths simulated</dt><dd>${fmt(N)}</dd><span>in your browser</span></div>`;
  drawPaths(i, res.ST);
  // running estimate from the same draws
  const disc = Math.exp(-i.r * i.T); let s = 0, s2 = 0; const xs = [], m = [], lo = [], hi = [];
  let next = 10;
  for (let k = 0; k < res.ST.length; k++) {
    const y = disc * Math.max(type === 'call' ? res.ST[k] - i.K : i.K - res.ST[k], 0); s += y; s2 += y * y;
    if (k + 1 >= next || k === res.ST.length - 1) {
      const n = k + 1, mu = s / n, se = Math.sqrt(Math.max(0, (s2 - n * mu * mu) / (n - 1)) / n);
      xs.push(n); m.push(mu); lo.push(mu - 1.96 * se); hi.push(mu + 1.96 * se); next = Math.ceil(next * 1.08);
    }
  }
  chart($('conv'), {
    title: 'Running Monte Carlo estimate', x: { log: true, label: 'paths used', fmt: (v) => fmt(v) }, y: { fmt: (v) => `$${v.toFixed(2)}`, min: bs - Math.max(1.5, bs * 0.35), max: bs + Math.max(1.5, bs * 0.35) },
    series: [{ type: 'band', x: xs, y: hi, y0: lo, color: 'var(--ice)', opacity: 0.14 }, { x: xs, y: m, color: 'var(--ice)', width: 2 }],
    hlines: [{ y: bs, color: 'var(--up)', label: `Black-Scholes $${bs.toFixed(3)}` }],
    hover: (n) => { let k = xs.findIndex((v) => v >= n); if (k < 0) k = xs.length - 1; return { x: xs[k], html: `after <b>${fmt(xs[k])}</b> paths: <b>$${m[k].toFixed(3)}</b> ± ${(hi[k] - m[k]).toFixed(3)}` }; },
  });
  $('conv-legend').innerHTML = legend([['var(--ice)', 'estimate with 95% band'], ['var(--up)', 'formula', true]]);
}

// ───────── section 2: variance reduction ─────────
const METHODS = [
  ['plain', 'Plain Monte Carlo', {}, 'var(--ink-2)'],
  ['anti', 'Antithetic', { antithetic: true }, 'var(--amber)'],
  ['cv', 'Control variate', { control: true }, 'var(--up)'],
  ['both', 'Both together', { antithetic: true, control: true }, 'var(--violet)'],
];
function variance(i) {
  const N = 10000, runs = 60, r = rng(seed + 99), bs = bsPrice(i, type);
  const est = METHODS.map(([, , o]) => Array.from({ length: runs }, () => M.european(i, type, N, r.n, o).price));
  const xs = [], ys = [], cs = [];
  est.forEach((e, m) => e.forEach((v, k) => { xs.push(m + 1 + ((k * 0.6180339887) % 1 - 0.5) * 0.5); ys.push(v); cs.push(METHODS[m][3]); }));
  const span = Math.max(...ys.map((v) => Math.abs(v - bs))) * 1.15 || 0.1;
  chart($('spread'), {
    title: 'Spread of 60 estimates per method', x: { min: 0.5, max: 4.5, ticks: [1, 2, 3, 4], fmt: (v) => ['Plain', 'Antithetic', 'Control', 'Both'][v - 1] || '' },
    y: { min: bs - span, max: bs + span, fmt: (v) => `$${v.toFixed(2)}` },
    series: [{ type: 'dots', x: xs, y: ys, color: cs, r: 2.6, opacity: 0.85 }],
    hlines: [{ y: bs, color: 'var(--up)', label: 'Black-Scholes' }],
  });
  $('spread-legend').innerHTML = `<p class="note">${fmt(N)} paths per run. The tighter the cloud around the line, the more precise the method.</p>`;
  const sd = est.map((e) => std(e)), base = sd[0] ** 2;
  $('vr-bars').innerHTML = METHODS.map(([, name], m) => {
    const ratio = sd[m] ** 2 / base;
    return `<div class="vr-row"><span class="n">${name}<small>bias ${(mean(est[m]) - bs >= 0 ? '+' : '−')}$${Math.abs(mean(est[m]) - bs).toFixed(3)}</small></span><div><div class="bar" style="width:${Math.max(1, ratio * 100)}%;background:${METHODS[m][3]}"></div></div><span class="v">${pct(ratio, 0)}</span></div>`;
  }).join('');
  const cv = sd[2] ** 2 / base, both = sd[3] ** 2 / base;
  $('vr-note').innerHTML = `The control variate leaves <b>${pct(cv, 0)}</b> of the variance: the same precision as <b>${(1 / cv).toFixed(1)}×</b> as many plain paths. ${both > cv ? `Stacking both leaves <b>${pct(both, 0)}</b>, worse than the control variate alone, as the project found.` : `Here stacking both leaves ${pct(both, 0)}; for an at-the-money call the project found stacking is worse than the control variate alone.`}`;
}

// ───────── section 3: exotics ─────────
let ex = null;
function exotics(i) {
  const n = 20000, steps = 252, r = rng(seed + 3);
  const sim = M.paths(i, n, steps, r.n), mins = M.pathMins(sim);
  const disc = Math.exp(-i.r * i.T);
  let v = 0; for (let p = 0; p < n; p++) v += Math.max(sim.P[steps * n + p] - i.K, 0); v = (v / n) * disc;
  ex = { i, sim, mins, vanilla: v, asian: M.asian(i, sim) };
  B.el.max = Math.max(51, Math.floor(i.S) - 1);
  if (B.get() >= i.S) B.set(Math.floor(i.S * 0.85));
  const bs = [], ps = [];
  for (let b = Math.round(i.S * 0.5); b < i.S; b += Math.max(1, Math.round(i.S / 100))) { bs.push(b); ps.push(M.barrier(i, b, sim, mins).price); }
  ex.curve = { bs, ps };
  drawBarrier();
}
function drawBarrier() {
  if (!ex) return;
  const { i, sim, mins, vanilla, asian } = ex, b = B.get();
  const res = M.barrier(i, b, sim, mins);
  $('ex-kpis').innerHTML = `
    <div><dt>Vanilla call</dt><dd>$${vanilla.toFixed(3)}</dd><span>same paths</span></div>
    <div><dt>Barrier call</dt><dd>$${res.price.toFixed(3)}</dd><span>${pct(1 - res.price / vanilla, 1)} cheaper</span></div>
    <div><dt>Knocked out</dt><dd>${pct(res.knockedOut, 1)}</dd><span>of paths touch $${b}</span></div>
    <div><dt>Asian call</dt><dd>$${asian.price.toFixed(3)}</dd><span>averaging dampens the payoff</span></div>`;
  const { g, w, h } = canvas('bpaths'), show = 80, n = sim.n, steps = sim.steps;
  let lo = b * 0.9, hi = i.S;
  for (let p = 0; p < show; p++) for (let t = 0; t <= steps; t += 4) { const v = sim.P[t * n + p]; if (v > hi) hi = v; if (v < lo) lo = v; }
  hi *= 1.03;
  const y = (v) => h - 18 - ((v - lo) / (hi - lo)) * (h - 30), x = (t) => 8 + (t / steps) * (w - 16);
  const up = css('--up'), dn = css('--dn');
  for (let p = 0; p < show; p++) {
    const dead = mins[p] <= b; let hitT = steps;
    if (dead) for (let t = 0; t <= steps; t++) if (sim.P[t * n + p] <= b) { hitT = t; break; }
    g.strokeStyle = dead ? dn : up; g.globalAlpha = dead ? 0.55 : 0.45; g.lineWidth = 1;
    g.beginPath(); for (let t = 0; t <= hitT; t++) { const v = sim.P[t * n + p]; t ? g.lineTo(x(t), y(v)) : g.moveTo(x(t), y(v)); } g.stroke();
    if (dead) { g.fillStyle = dn; g.globalAlpha = 0.9; g.beginPath(); g.arc(x(hitT), y(b), 2.2, 0, 7); g.fill(); }
  }
  g.globalAlpha = 1; g.strokeStyle = dn; g.lineWidth = 1.5; g.setLineDash([5, 4]); g.beginPath(); g.moveTo(8, y(b)); g.lineTo(w - 8, y(b)); g.stroke(); g.setLineDash([]);
  g.fillStyle = dn; g.font = '11px system-ui'; g.fillText(`barrier $${b}`, 12, y(b) + 14);
  const { bs, ps } = ex.curve;
  chart($('bcurve'), {
    title: 'Barrier option price by barrier level', x: { label: 'barrier level ($)', fmt: (v) => `$${fmt(v)}` }, y: { fmt: (v) => `$${v.toFixed(1)}`, min: 0 },
    series: [{ type: 'area', x: bs, y: ps, color: 'var(--ice)', opacity: 0.12 }],
    hlines: [{ y: vanilla, color: 'var(--ink-3)', label: 'vanilla' }],
    marks: [{ x: b, y: res.price, color: 'var(--dn)' }],
    hover: (v) => { let k = bs.findIndex((q) => q >= v); if (k < 0) k = bs.length - 1; return { x: bs[k], html: `barrier <b>$${bs[k]}</b> · price <b>$${ps[k].toFixed(3)}</b>` }; },
  });
  $('bcurve-legend').innerHTML = legend([['var(--ice)', 'down-and-out call'], ['var(--ink-3)', 'vanilla call', true]]);
}

function runAll() {
  const i = inputs();
  simulate(i);
  variance(i);
  exotics(i);
}
$('rerun').addEventListener('click', () => { seed = (seed * 1103515245 + 12345) >>> 0; runAll(); });
$('rerun-vr').addEventListener('click', () => { seed = (seed * 1103515245 + 12345) >>> 0; variance(inputs()); });
let rw = 0; window.addEventListener('resize', () => { clearTimeout(rw); rw = setTimeout(() => { simulate(inputs()); drawBarrier(); }, 150); });

try {
  runAll();
  setStatus('Simulating in your browser · same algorithms as the Python code');
} catch (e) {
  console.error(e);
  setStatus('Something went wrong starting the simulator.', false);
}
