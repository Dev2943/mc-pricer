// Port of monte_carlo.py and exotics.py. `z` is a function returning standard normals
// (the browser uses a seeded generator; the parity test feeds numpy's draws).

// simulate_terminal_prices: antithetic draws n/2 normals and appends their negatives.
export function terminal(i, n, z, antithetic = false) {
  const h = Math.floor(n / 2), Z = new Float64Array(antithetic ? 2 * h : n);
  if (antithetic) { for (let k = 0; k < h; k++) Z[k] = z(); for (let k = 0; k < h; k++) Z[h + k] = -Z[k]; }
  else for (let k = 0; k < n; k++) Z[k] = z();
  const a = (i.r - 0.5 * i.sigma ** 2) * i.T, b = i.sigma * Math.sqrt(i.T);
  const ST = new Float64Array(Z.length); for (let k = 0; k < Z.length; k++) ST[k] = i.S * Math.exp(a + b * Z[k]);
  return ST;
}
const meanOf = (a) => { let s = 0; for (const x of a) s += x; return s / a.length; };
const sdOf = (a) => { const m = meanOf(a); let s = 0; for (const x of a) s += (x - m) ** 2; return Math.sqrt(s / (a.length - 1)); };

export function european(i, type, n, z, { antithetic = false, control = false } = {}) {
  const ST = terminal(i, n, z, antithetic), disc = Math.exp(-i.r * i.T);
  let Y = new Float64Array(ST.length);
  for (let k = 0; k < ST.length; k++) Y[k] = disc * Math.max(type === 'call' ? ST[k] - i.K : i.K - ST[k], 0);
  let beta = null;
  if (control) {
    const X = ST.map((s) => disc * s), mx = meanOf(X), my = meanOf(Y);
    let cov = 0, vx = 0; for (let k = 0; k < X.length; k++) { cov += (X[k] - mx) * (Y[k] - my); vx += (X[k] - mx) ** 2; }
    beta = cov / vx;
    Y = Y.map((y, k) => y - beta * (X[k] - i.S));
  }
  let price, se;
  if (antithetic) {
    const h = Math.floor(n / 2), P = new Float64Array(h);
    for (let k = 0; k < h; k++) P[k] = 0.5 * (Y[k] + Y[h + k]);
    price = meanOf(P); se = sdOf(P) / Math.sqrt(h);
  } else { price = meanOf(Y); se = sdOf(Y) / Math.sqrt(n); }
  return { price, se, beta, ST };
}

// simulate_paths: returns { paths: Float64Array[(steps+1) * n] row-major by time, steps, n }.
// Normals are consumed in numpy's (n_steps, n_paths) C order: all paths for step 1, then step 2, …
export function paths(i, n, steps, z) {
  const dt = i.T / steps, a = (i.r - 0.5 * i.sigma ** 2) * dt, b = i.sigma * Math.sqrt(dt);
  const P = new Float64Array((steps + 1) * n), cum = new Float64Array(n);
  for (let p = 0; p < n; p++) P[p] = i.S;
  for (let t = 1; t <= steps; t++) for (let p = 0; p < n; p++) { cum[p] += a + b * z(); P[t * n + p] = i.S * Math.exp(cum[p]); }
  return { P, steps, n };
}
const summary = (vals, disc) => { const d = vals.map((v) => disc * v); return { price: meanOf(d), se: sdOf(d) / Math.sqrt(d.length) }; };
export function asian(i, sim) {
  const { P, steps, n } = sim, avg = new Float64Array(n);
  for (let t = 1; t <= steps; t++) for (let p = 0; p < n; p++) avg[p] += P[t * n + p];
  const pay = avg.map((s) => Math.max(s / steps - i.K, 0));
  return { ...summary(pay, Math.exp(-i.r * i.T)), avg: avg.map((s) => s / steps) };
}
export function pathMins(sim) {
  const { P, steps, n } = sim, m = new Float64Array(n).fill(Infinity);
  for (let t = 0; t <= steps; t++) for (let p = 0; p < n; p++) if (P[t * n + p] < m[p]) m[p] = P[t * n + p];
  return m;
}
export function barrier(i, B, sim, mins = pathMins(sim)) {
  if (B >= i.S) throw new Error('The barrier must be below today\'s price for a down-and-out call.');
  const { P, steps, n } = sim, pay = new Float64Array(n);
  let out = 0;
  for (let p = 0; p < n; p++) { if (mins[p] > B) pay[p] = Math.max(P[steps * n + p] - i.K, 0); else out++; }
  return { ...summary(pay, Math.exp(-i.r * i.T)), knockedOut: out / n };
}
