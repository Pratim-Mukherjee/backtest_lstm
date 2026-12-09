// Same maths as research/fractal.py and research/features.py. tests/parity.mjs checks they agree.
export const SIZES = [8, 16, 32, 64, 128];
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const std = (a, ddof) => { const m = mean(a); return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / (a.length - ddof)); };

function lgamma(x) {
  if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
  const c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
    12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  x -= 1; let a = c[0]; const t = x + 7.5;
  for (let i = 1; i < 9; i++) a += c[i] / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}
export function expectedRS(n) {
  let s = 0; for (let r = 1; r < n; r++) s += Math.sqrt((n - r) / r);
  return Math.exp(lgamma((n - 1) / 2) - lgamma(n / 2)) / Math.sqrt(Math.PI) * s;
}
export function meanRS(x, n) {
  const k = Math.floor(x.length / n), start = x.length - k * n; let sum = 0, used = 0;
  for (let i = 0; i < k; i++) {
    const c = x.slice(start + i * n, start + (i + 1) * n), m = mean(c), sd = std(c, 0);
    if (!(sd > 1e-12)) continue;
    let z = 0, hi = -Infinity, lo = Infinity;
    for (const v of c) { z += v - m; hi = Math.max(hi, z); lo = Math.min(lo, z); }
    sum += (hi - lo) / sd; used++;
  }
  return used ? sum / used : NaN;
}
export function rsPoints(x) {
  return SIZES.filter(n => n <= Math.floor(x.length / 2)).map(n => ({ n, observed: meanRS(x, n), random: expectedRS(n) }));
}
export function hurst(x) {
  const p = SIZES.filter(n => n <= x.length)
    .map(n => ({ n, observed: meanRS(x, n), random: expectedRS(n) }))
    .filter(q => Number.isFinite(q.observed) && q.observed > 0);
  if (p.length < 2) return NaN;
  const lx = p.map(q => Math.log(q.n)), m = mean(lx);
  let num = 0, den = 0;
  p.forEach((q, i) => { const d = lx[i] - m; num += d * (Math.log(q.observed) - Math.log(q.random)); den += d * d; });
  return 0.5 + num / den;
}
// value at t from the w values ending at t; NaN unless all are present
function rolling(a, w, fn) {
  return a.map((_, t) => {
    if (t < w - 1) return NaN;
    const s = a.slice(t - w + 1, t + 1);
    return s.some(Number.isNaN) ? NaN : fn(s);
  });
}
function ewm(a, alpha) { let y = NaN; return a.map(v => (Number.isNaN(v) ? y : (y = Number.isNaN(y) ? v : alpha * v + (1 - alpha) * y))); }

export function logReturns(rows) {
  return rows.map((d, i) => { if (!i) return NaN; const r = Math.log(d.close) - Math.log(rows[i - 1].close); return Math.abs(r) > 0.25 ? 0 : r; });
}

// rows: [{date, open, high, low, close, volume}] oldest first
export function stockFeatures(rows) {
  const r = logReturns(rows);
  let acc = 0; const px = r.map(v => Math.exp(acc += Number.isNaN(v) ? 0 : v));
  const sum = a => a.reduce((s, v) => s + v, 0), sd1 = a => std(a, 1);
  const r5 = rolling(r, 5, sum), r20 = rolling(r, 20, sum), r60 = rolling(r, 60, sum);
  const vol20 = rolling(r, 20, sd1), vol120 = rolling(r, 120, sd1);
  const up = ewm(r.map(v => Math.max(v, 0)), 1 / 14), dn = ewm(r.map(v => Math.max(-v, 0)), 1 / 14);
  const sma = Object.fromEntries([20, 50, 200].map(n => [n, rolling(px, n, mean)]));
  const lv = rows.map(d => Math.log1p(d.volume || 0)), vm = rolling(lv, 60, mean), vs = rolling(lv, 60, sd1);
  const h128 = rolling(r, 128, hurst), h256 = rolling(r, 256, hurst), hv = rolling(r.map(Math.abs), 256, hurst);
  const pivot = (t, key, sign) => {
    if (t < 4) return 0;
    const s = i => rows[i][key] * sign, mid = s(t - 2);
    return [t, t - 1, t - 3, t - 4].every(i => mid > s(i)) ? 1 : 0;
  };
  return rows.map((d, t) => ({
    date: d.date, r1: r[t], r5: r5[t], r20: r20[t], r60: r60[t], vol20: vol20[t], vol_ratio: vol20[t] / vol120[t],
    rsi14: up[t] / (up[t] + dn[t]), d_sma20: px[t] / sma[20][t] - 1, d_sma50: px[t] / sma[50][t] - 1, d_sma200: px[t] / sma[200][t] - 1,
    volume_z: (lv[t] - vm[t]) / (vs[t] + 1e-9), range: (d.high - d.low) / d.close,
    frac_high: pivot(t, "high", 1), frac_low: pivot(t, "low", -1),
    h128: h128[t], h256: h256[t], h_change: t >= 20 ? h128[t] - h128[t - 20] : NaN, h_vol: hv[t],
    h_trend: (h128[t] - 0.5) * Math.sign(r20[t]),
  }));
}

export function withMarket(features, market, isIndex) {
  const byDate = new Map(market.map(m => [m.date, m]));
  return features.map(f => {
    const m = byDate.get(f.date) || {};
    return { ...f, volume_z: isIndex && Number.isNaN(f.volume_z) ? 0 : f.volume_z,
      mkt_r5: m.r5 ?? NaN, mkt_r20: m.r20 ?? NaN, mkt_vol20: m.vol20 ?? NaN, mkt_h256: m.h256 ?? NaN };
  });
}

export function predict(model, names, row) {
  if (!model || !model.calibration) return NaN;
  let z = model.bias;
  for (let i = 0; i < names.length; i++) {
    const v = row[names[i]];
    if (!Number.isFinite(v)) return NaN;
    z += model.weights[i] * Math.max(-5, Math.min(5, (v - model.mean[i]) / model.std[i]));
  }
  const raw = 1 / (1 + Math.exp(-z));
  const logit = Math.log(Math.max(1e-8, raw) / Math.max(1e-8, 1 - raw));
  const calibrated = model.calibration.slope * logit + model.calibration.bias;
  return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, calibrated))));
}

export function parseCSV(text) {
  const lines = text.trim().split(/\r?\n/), head = lines[0].split(",").map(s => s.trim().toLowerCase());
  const at = k => head.indexOf(k);
  if (["date", "open", "high", "low", "close"].some(k => at(k) < 0)) throw new Error("The file needs Date, Open, High, Low and Close columns.");
  const seen = new Map();
  for (const line of lines.slice(1)) {
    const c = line.split(",");
    const date = (c[at("date")] || "").slice(0, 10);
    const row = { date, open: +c[at("open")], high: +c[at("high")], low: +c[at("low")], close: +c[at("close")], volume: at("volume") < 0 ? 0 : +c[at("volume")] || 0 };
    if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) throw new Error("Dates must look like 2026-12-04.");
    if (!Number.isFinite(row.open) || !Number.isFinite(row.high) ||
        !Number.isFinite(row.low) || !Number.isFinite(row.close) ||
        !Number.isFinite(row.volume) || row.volume < 0 ||
        row.open <= 0 || row.high <= 0 || row.low <= 0 || row.close <= 0 ||
        row.high < Math.max(row.open, row.low, row.close) ||
        row.low > Math.min(row.open, row.high, row.close)) {
      throw new Error(`Invalid OHLC observation on ${date}.`);
    }
    seen.set(date, row);
  }
  return [...seen.values()].sort((a, b) => a.date.localeCompare(b.date));
}
