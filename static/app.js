import { parseCSV, stockFeatures, withMarket, predict, rsPoints, logReturns } from "./core.js";

const SHOW_STOCK_FORECASTS = true;

const BASE = "https://raw.githubusercontent.com/BennyThadikaran/eod2_data/main/daily/";
const INDEX = "nifty 50";
const $ = id => document.getElementById(id);
const pct = p => `${Math.round(p * 100)}%`;
let model, run = 0, animationObserver;

export function setView(name, updateHash = true) {
  const views = [...document.querySelectorAll(".view")];
  if (!views.some(view => view.id === `view-${name}`)) name = "overview";
  for (const view of views) view.hidden = view.id !== `view-${name}`;
  document.querySelectorAll("[data-view]").forEach(button => {
    button.classList.toggle("active", button.dataset.view === name);
  });
  const heading = document.querySelector(`#view-${name} h1`);
  $("pageTitle").textContent = heading?.textContent || "Market overview";
  if (updateHash && location.hash !== `#${name}`) location.hash = name;
  observeAnimations();
}

function observeAnimations() {
  const targets = document.querySelectorAll(".card, .status, svg .draw-line");
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches ||
      typeof IntersectionObserver === "undefined") {
    document.body.classList.remove("motion-ready");
    targets.forEach(target => target.classList.add("in-view"));
    return;
  }
  document.body.classList.add("motion-ready");
  if (!animationObserver) {
    animationObserver = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          entry.target.classList.add("in-view");
          animationObserver.unobserve(entry.target);
        }
      }
    }, { threshold: 0.12 });
  }
  targets.forEach(target => {
    if (!target.classList.contains("in-view")) animationObserver.observe(target);
  });
}

async function fetchRows(symbol) {
  const url = `${BASE}${encodeURIComponent(symbol + ".csv")}?_=${Date.now()}`;
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) throw new Error(`Data source returned ${res.status} for ${symbol}.`);
  const rows = parseCSV(await res.text()).slice(-1300);
  if (rows.length < 300) throw new Error(`Only ${rows.length} valid observations for ${symbol}.`);
  return rows;
}

function forecastEvidence(model, target) {
  const holdout = model?.calibration?.validation;
  const walkForward = model?.results?.[target]?.["logistic|with_h"];
  if (!holdout) return "Holdout evidence is unavailable.";
  const auc = Number.isFinite(holdout.auc) ? holdout.auc.toFixed(3) : "n/a";
  const brier = Number.isFinite(holdout.brier) ? holdout.brier.toFixed(3) : "n/a";
  const days = Number.isInteger(holdout.n_trading_days) ? holdout.n_trading_days : "not recorded";
  const walk = walkForward
    ? ` Walk-forward logistic with H: AUC ${Number.isFinite(walkForward.auc) ? walkForward.auc.toFixed(3) : "n/a"}, Brier ${Number.isFinite(walkForward.brier) ? walkForward.brier.toFixed(3) : "n/a"}.`
    : "";
  return `Holdout AUC ${auc}, Brier ${brier}; ${holdout.n.toLocaleString()} pooled rows across ${days} distinct trading days.` +
    walk;
}

function chart(svgId, readId, dates, values, fmt, band) {
  const svg = $(svgId), W = 800, H = 220, L = 52, B = 18;
  const ok = values.map((v, i) => [i, v]).filter(p => Number.isFinite(p[1]));
  let lo = Math.min(...ok.map(p => p[1]), ...(band || [])), hi = Math.max(...ok.map(p => p[1]), ...(band || []));
  const pad = (hi - lo) * 0.05 || 1; lo -= pad; hi += pad;
  const x = i => L + (W - L - 4) * i / Math.max(1, values.length - 1), y = v => 4 + (H - B - 8) * (hi - v) / (hi - lo);
  let out = "";
  if (band) out += `<rect x="${L}" width="${W - L - 4}" y="${y(band[1])}" height="${y(band[0]) - y(band[1])}" style="fill:var(--band)"/>`;
  for (let k = 0; k <= 3; k++) {
    const v = lo + (hi - lo) * k / 3;
    out += `<line x1="${L}" x2="${W - 4}" y1="${y(v)}" y2="${y(v)}" style="stroke:var(--line)"/><text x="0" y="${y(v) + 4}">${fmt(v)}</text>`;
  }
  out += `<polyline class="draw-line" fill="none" style="stroke:var(--accent);stroke-width:1.6" points="${ok.map(([i, v]) => `${x(i)},${y(v)}`).join(" ")}"/>`;
  out += `<text x="${L}" y="${H - 3}">${dates[0]}</text><text x="${W - 4}" y="${H - 3}" text-anchor="end">${dates.at(-1)}</text><line id="${svgId}Cur" y1="4" y2="${H - B - 4}" style="stroke:var(--dim)" visibility="hidden"/>`;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `Chart from ${dates[0]} to ${dates.at(-1)}, latest ${fmt(values.at(-1))}`);
  svg.innerHTML = out;
  const path = svg.querySelector(".draw-line");
  if (path && typeof path.getTotalLength === "function") {
    path.style.setProperty("--path-length", path.getTotalLength());
  }
  const read = i => $(readId).textContent = `${dates[i]}: ${Number.isFinite(values[i]) ? fmt(values[i]) : "not enough data"}`;
  read(values.length - 1);
  svg.onpointermove = svg.onpointerdown = e => {
    const b = svg.getBoundingClientRect(), px = (e.clientX - b.left) * W / b.width;
    const i = Math.max(0, Math.min(values.length - 1, Math.round((px - L) / (W - L - 4) * (values.length - 1))));
    const cur = $(svgId + "Cur"); cur.setAttribute("x1", x(i)); cur.setAttribute("x2", x(i)); cur.setAttribute("visibility", "visible"); read(i);
  };
  observeAnimations();
}

function show(name, rows, market, forecasts, uploaded = false) {
  if (rows.length < 300) throw new Error(`Need at least 300 trading days; ${name} has ${rows.length}.`);
  const isIndex = name === INDEX;
  const f = withMarket(stockFeatures(rows), stockFeatures(market), isIndex), last = f.at(-1);
  const latestRow = rows.at(-1);
  const h = last.h256;
  $("latestPrice").textContent = latestRow.close.toLocaleString("en-IN", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  const loadVerb = uploaded ? "loaded" : "fetched";
  $("priceDate").textContent = `Observed ${last.date} · ${loadVerb} ${new Date().toLocaleTimeString()}`;
  $("h").textContent = Number.isFinite(h) ? h.toFixed(2) : "–";
  $("hText").textContent = !Number.isFinite(h) ? "Insufficient valid observations."
    : h > 0.59 ? "Above 0.5: persistence-like scaling in this sample; this is not a directional signal."
    : h < 0.40 ? "Below 0.5: anti-persistence-like scaling in this sample; this is not a directional signal."
    : "Near the random-walk reference; this estimate alone provides little evidence of memory.";
  const forecastsByTarget = [
    { id: "up5", key: "up5", base: "up5Text", evidence: "up5Confidence", target: "up5" },
    { id: "vol", key: "volup", base: "volText", evidence: "volConfidence", target: "volup" },
    { id: "up", key: "up20", base: "upText", evidence: "upConfidence", target: "up20" },
  ];
  for (const item of forecastsByTarget) {
    const m = model?.models?.[item.key];
    const p = forecasts && model?.available ? predict(m, model.features, last) : NaN;
    if (item.key === "up5") {
      $(item.id).textContent = Number.isFinite(p) ? (p >= 0.5 ? "Higher" : "Not higher") : "—";
      const auc = m?.calibration?.validation?.auc;
      $(item.base).textContent = `No demonstrated skill · holdout AUC ${Number.isFinite(auc) ? auc.toFixed(3) : "0.479"}.`;
      $(item.evidence).textContent = "Probability is intentionally not displayed. Review the holdout evidence before interpreting this direction.";
      continue;
    }
    $(item.id).textContent = Number.isFinite(p) ? pct(p) : "—";
    $(item.base).textContent = Number.isFinite(p) && item.key === "up20"
      ? `Estimated chance of a higher close after 20 sessions · training base ${pct(m.base_rate)}.`
      : Number.isFinite(p) && item.key === "volup"
      ? `Chance next 10-session volatility exceeds trailing 60-session volatility · training base ${pct(m.base_rate)}.`
      : !model?.available ? "Forecast unavailable until models are trained."
      : !m ? "This forecast horizon has not been trained."
      : "Not enough valid data for this forecast.";
    $(item.evidence).textContent = forecastEvidence(m, item.target);
  }
  const from = Math.max(256, f.length - 750), view = f.slice(from), dates = view.map(d => d.date);
  chart("price", "priceRead", dates, rows.slice(from).map(d => d.close), v => v.toLocaleString("en-IN", { maximumFractionDigits: 0 }));
  chart("hChart", "hRead", dates, view.map(d => d.h256), v => v.toFixed(2), [0.40, 0.59]);
  const pts = rsPoints(logReturns(rows).slice(-256));
  $("rs").innerHTML = "<tr><th>Block length n (days)</th><th>R/S measured</th><th>R/S expected if random</th></tr>" +
    pts.map(q => `<tr><td>${q.n}</td><td>${q.observed.toFixed(2)}</td><td>${q.random.toFixed(2)}</td></tr>`).join("");
  renderRsIllustration(logReturns(rows).slice(-128));
  $("results").hidden = false;
  const age = Math.floor((Date.now() - Date.parse(last.date)) / 86400000);
  const modelDate = model?.latest_market_observation || "not trained";
  const trainedThrough = model?.trained_through || "not trained";
  const calibratedThrough = model?.calibrated_through || "not calibrated";
  $("status").textContent =
    `${name.toUpperCase()} · source: ${uploaded ? "user-uploaded CSV" : "eod2_data"} · ` +
    `latest observation: ${last.date} · ${loadVerb}: ${new Date().toLocaleString()} · ` +
    `model trained through: ${trainedThrough} · ` +
    `calibrated through: ${calibratedThrough} · model source data through: ${modelDate}.` +
    (!model?.available ? " Forecast model artifact is unavailable." : "") +
    (age > 5 ? " WARNING: latest available observation is over five calendar days old." : "");
  $("status").classList.toggle("warn", age > 5);
  $("status").classList.remove("error");
  observeAnimations();
}

function renderRsIllustration(values) {
  const svg = $("rsIllustration");
  const sizes = [8, 16, 32, 64, 128];
  const width = 800, left = 64, right = 744, rowHeight = 48, top = 8;
  let markup = "";
  for (let row = 0; row < sizes.length; row++) {
    const n = sizes[row], block = values.slice(-n);
    if (block.length !== n || block.some(value => !Number.isFinite(value))) continue;
    const average = block.reduce((sum, value) => sum + value, 0) / n;
    let total = 0;
    const pathValues = block.map(value => (total += value - average));
    const low = Math.min(0, ...pathValues), high = Math.max(0, ...pathValues);
    const spread = high - low || 1;
    const y = value => top + row * rowHeight + 8 + (rowHeight - 16) * (high - value) / spread;
    const x = index => left + (right - left) * index / Math.max(1, n - 1);
    const points = pathValues.map((value, index) => `${x(index)},${y(value)}`).join(" ");
    const bracketX = right + 14;
    markup += `<text x="0" y="${top + row * rowHeight + 25}">n = ${n}</text>`;
    markup += `<line x1="${left}" x2="${right}" y1="${y(high)}" y2="${y(high)}" class="range-mark"/>`;
    markup += `<line x1="${left}" x2="${right}" y1="${y(low)}" y2="${y(low)}" class="range-mark"/>`;
    markup += `<polyline class="draw-line" fill="none" style="stroke:var(--accent);stroke-width:1.5" points="${points}"/>`;
    markup += `<line x1="${bracketX}" x2="${bracketX}" y1="${y(high)}" y2="${y(low)}" class="range-bracket"/>`;
    markup += `<text x="${bracketX + 8}" y="${top + row * rowHeight + 25}">R ${spread.toPrecision(2)}</text>`;
  }
  svg.setAttribute("viewBox", `0 0 ${width} ${top + sizes.length * rowHeight}`);
  svg.innerHTML = markup;
  svg.querySelectorAll(".draw-line").forEach(path => {
    if (typeof path.getTotalLength === "function") {
      path.style.setProperty("--path-length", path.getTotalLength());
    }
  });
  observeAnimations();
}

async function load() {
  const name = $("symbol").value, mine = ++run;
  $("status").textContent = "Fetching latest data…";
  try {
    const market = await fetchRows(INDEX);
    const rows = name === INDEX ? market : await fetchRows(name);
    if (mine === run) show(name, rows, market, name === INDEX || SHOW_STOCK_FORECASTS);
  } catch (e) {
    if (mine === run) {
      $("results").hidden = true;
      $("status").textContent = `Could not load data. ${e.message}`;
      $("status").classList.add("error");
      observeAnimations();
    }
  }
}

async function loadFile() {
  const file = $("file").files[0]; if (!file) return;
  const mine = ++run;
  try {
    const rows = parseCSV(await file.text()).slice(-1300);
    const market = await fetchRows(INDEX);
    if (mine === run) show(file.name, rows, market, SHOW_STOCK_FORECASTS, true);
  } catch (e) {
    if (mine === run) {
      $("results").hidden = true;
      $("status").textContent = `Could not read the file. ${e.message}`;
      $("status").classList.add("error");
      observeAnimations();
    }
  }
}

function bindNavigation() {
  document.querySelectorAll("[data-view]").forEach(button => {
    button.addEventListener("click", () => setView(button.dataset.view));
  });
  window.addEventListener("hashchange", () => setView(location.hash.slice(1), false));
  setView(location.hash.slice(1) || "overview", false);
}

function evidence() {
  if (!model?.results || !model?.significance) {
    $("forecastEvidence").innerHTML =
      "<tr><td>Holdout and walk-forward evidence are unavailable because the model artifact could not be loaded.</td></tr>";
    $("splitExplanation").textContent = "Model split dates are unavailable.";
    $("evidence").innerHTML = "<tr><td>Walk-forward evidence is unavailable. Run scripts/train_all_models.py to regenerate it from current source data.</td></tr>";
    return;
  }
  const names = { up5: "Higher in 5 days", up20: "Higher in 20 days", volup: "Rougher next 10 days" };
  const models = { logistic: "Logistic regression", boosting: "Boosted trees", lstm: "LSTM" };
  const years = model.results._metadata?.test_years || [];
  if (years.length) {
    $("walkforwardPeriod").textContent =
      `Walk-forward test years ${years[0]}–${years.at(-1)}. Every test window is predicted from earlier dates, with a label-horizon gap. ` +
      "AUC 0.50 is chance-level ranking; 1.00 is perfect. Intervals describe the estimated change from adding Hurst features, not forecast certainty.";
  }
  const targetNames = { up5: "5-session direction", up20: "20-session direction", volup: "10-session volatility" };
  let forecastRows = "<tr><th>Target</th><th>Training base</th><th>Holdout base</th><th>Holdout AUC</th><th>Holdout Brier</th><th>Holdout rows</th><th>Holdout days</th><th>Holdout dates</th><th>Walk-forward train base</th><th>Walk-forward observed</th><th>Walk-forward AUC</th><th>Walk-forward Brier</th><th>Walk-forward rows / days</th><th>Test dates</th></tr>";
  for (const [target, label] of Object.entries(targetNames)) {
    const fitted = model.models?.[target];
    const holdout = fitted?.calibration?.validation;
    const walk = model.results[target]?.["logistic|with_h"];
    const walkSummary = model.results[target];
    if (!fitted || !holdout || !walk || !walkSummary) continue;
    const auc = value => Number.isFinite(value) ? value.toFixed(3) : "n/a";
    forecastRows += `<tr><td>${label}${target === "up5" ? " · no demonstrated skill" : ""}</td>` +
      `<td>${pct(fitted.base_rate)}</td><td>${pct(holdout.base_rate)}</td>` +
      `<td>${auc(holdout.auc)}</td><td>${auc(holdout.brier)}</td>` +
      `<td>${holdout.n.toLocaleString()}</td><td>${holdout.n_trading_days ?? "not recorded"}</td>` +
      `<td>${fitted.calibration.validation_start}–${fitted.calibration.validation_end}</td>` +
      `<td>${pct(walkSummary.base_rate)}</td><td>${pct(walkSummary.observed_rate)}</td>` +
      `<td>${auc(walk.auc)}</td><td>${auc(walk.brier)}</td>` +
      `<td>${walk.n.toLocaleString()} / ${walk.n_trading_days ?? "not recorded"}</td>` +
      `<td>${walk.date_start ?? "n/a"}–${walk.date_end ?? "n/a"}</td></tr>`;
  }
  $("forecastEvidence").innerHTML = forecastRows;
  const modelDates = model.models?.up20?.calibration;
  $("splitExplanation").textContent = modelDates
    ? `Training through ${model.models.up20.training_end}; calibration observations ${modelDates.fit_start}–${modelDates.fit_end}; holdout ${modelDates.validation_start}–${modelDates.validation_end}. ` +
      `The artifact includes data through ${model.latest_market_observation}. The training date is intentionally earlier than the latest data because later data are reserved for calibration and holdout.`
    : "Split dates are unavailable because the forecast artifact is incomplete.";
  let html = "<tr><th>Forecast</th><th>Model</th><th>AUC without H</th><th>AUC with H</th><th>H uplift 95% interval</th><th>Years H helped</th><th>Evidence</th></tr>";
  for (const [t, label] of Object.entries(names)) for (const [m, mName] of Object.entries(models)) {
    const without = model.results[t]?.[`${m}|without_h`], withH = model.results[t]?.[`${m}|with_h`];
    if (!without || !withH) continue;
    const a = without.auc, b = withH.auc;
    const significance = model.significance[`${t}|${m}`];
    const [lo, hi] = significance.ci95;
    const verdict = lo > 0 ? "Helps" : hi < 0 ? "Hurts" : "No reliable difference";
    html += `<tr><td>${label}</td><td>${mName}</td><td>${a.toFixed(3)}</td><td>${b.toFixed(3)}</td>` +
      `<td>[${lo.toFixed(3)}, ${hi.toFixed(3)}]</td>` +
      `<td>${significance.years_better}/${significance.years}</td><td>${verdict}</td></tr>`;
  }
  $("evidence").innerHTML = html;
}

(async () => {
  bindNavigation();
  observeAnimations();
  try {
    const response = await fetch("./model.json", { cache: "no-store" });
    if (!response.ok) throw new Error(`Model artifact returned ${response.status}`);
    model = await response.json();
  } catch (e) {
    model = { available: false };
    $("status").textContent = `Forecast artifact unavailable: ${e.message}`;
  }
  const stocks = Array.isArray(model.stocks) ? model.stocks : [];
  $("symbol").innerHTML = [INDEX, ...stocks].map(s => `<option value="${s.replace("&", "&amp;")}">${s.toUpperCase().replace("&", "&amp;")}</option>`).join("");
  $("symbol").onchange = () => { $("file").value = ""; load(); };
  $("refresh").onclick = () => { $("file").value = ""; load(); };
  $("file").onchange = loadFile;
  evidence(); load();
})();
