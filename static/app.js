import { parseCSV, stockFeatures, withMarket, predict, rsPoints, logReturns } from "./core.js";

const BASE = "https://raw.githubusercontent.com/BennyThadikaran/eod2_data/main/daily/";
const SNAPSHOTS = "./market-data/";
const INDEX = "nifty 50";
const $ = id => document.getElementById(id);
const pct = p => `${Math.round(p * 100)}%`;
let model, publicationSettings, run = 0, animationObserver;

export function setView(name, updateHash = true) {
  const views = [...document.querySelectorAll(".view")];
  if (!views.some(view => view.id === `view-${name}`)) name = "overview";
  for (const view of views) view.hidden = view.id !== `view-${name}`;
  document.querySelectorAll("[data-view]").forEach(button => {
    button.classList.toggle("active", button.dataset.view === name);
    if (button.dataset.view === name) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  const heading = document.querySelector(`#view-${name} h1`);
  $("pageTitle").textContent = heading?.textContent || "NIFTY Market Study";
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

async function fetchNoStore(url, timeoutMs = 15000) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { cache: "no-store", signal: controller.signal });
  } finally {
    clearTimeout(timeout);
  }
}

async function fetchRows(symbol) {
  const filename = encodeURIComponent(`${symbol}.csv`);
  const url = `${BASE}${filename}?_=${Date.now()}`;
  let liveError;
  try {
    const response = await fetchNoStore(url);
    if (!response.ok) throw new Error(`Live data source returned ${response.status}.`);
    const rows = parseCSV(await response.text()).slice(-1300);
    if (rows.length < 300) throw new Error(`Live source has only ${rows.length} valid observations.`);
    return { rows, source: "raw.githubusercontent.com" };
  } catch (error) {
    liveError = error;
  }
  const snapshotUrl = `${SNAPSHOTS}${filename}?_=${Date.now()}`;
  const response = await fetchNoStore(snapshotUrl).catch(error => {
    throw new Error(`Live data failed (${liveError.message}); bundled snapshot request failed (${error.message}).`);
  });
  if (!response.ok) {
    throw new Error(`Live data failed (${liveError.message}); bundled snapshot returned ${response.status}.`);
  }
  const rows = parseCSV(await response.text()).slice(-1300);
  if (rows.length < 300) throw new Error(`Only ${rows.length} valid observations for ${symbol}.`);
  return { rows, source: "bundled Pages snapshot", fallbackReason: liveError.message };
}

function cutoffDate() {
  const days = publicationSettings.enabled ? publicationSettings.minimum_price_lag_days : 0;
  const cutoff = new Date();
  cutoff.setUTCHours(0, 0, 0, 0);
  cutoff.setUTCDate(cutoff.getUTCDate() - days);
  return cutoff.toISOString().slice(0, 10);
}

function laggedRows(rows) {
  const cutoff = cutoffDate();
  return rows.filter(row => row.date <= cutoff);
}

function walkForwardAuc(target) {
  const auc = model?.results?.[target]?.["logistic|with_h"]?.auc;
  return Number.isFinite(auc) ? auc.toFixed(3) : "unavailable";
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

function show(name, rows, market, source, uploaded = false, fallbackReason = "") {
  rows = laggedRows(rows);
  market = laggedRows(market);
  if (rows.length < 300) throw new Error(`Need at least 300 trading days; ${name} has ${rows.length}.`);
  const isIndex = name === INDEX;
  const f = withMarket(stockFeatures(rows), stockFeatures(market), isIndex), last = f.at(-1);
  const latestRow = rows.at(-1);
  const h = last.h256;
  $("latestPrice").textContent = latestRow.close.toLocaleString("en-IN", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  $("priceDate").textContent = `Observed ${last.date} · delayed at least ${publicationSettings.minimum_price_lag_days} days`;
  $("h").textContent = Number.isFinite(h) ? h.toFixed(2) : "–";
  $("hText").textContent = !Number.isFinite(h) ? "Insufficient valid observations."
    : h > 0.59 ? "Above 0.5: persistence-like scaling in this sample; this is not a directional signal."
    : h < 0.40 ? "Below 0.5: anti-persistence-like scaling in this sample; this is not a directional signal."
    : "Near the random-walk reference; this estimate alone provides little evidence of memory.";
  $("up5").textContent = "Not shown: no demonstrated skill";
  $("up5Text").textContent = `2019–2025 walk-forward AUC (logistic + H): ${walkForwardAuc("up5")}.`;
  $("up5Confidence").textContent =
    "This pooled historical ranking result is not a stock-specific forecast or a trading signal.";
  $("up").textContent = "Not shown: no demonstrated skill";
  $("upText").textContent = `2019–2025 walk-forward AUC (logistic + H): ${walkForwardAuc("up20")}.`;
  $("upConfidence").textContent =
    "2026 was inspected, not used for selection. The holdout covers ~5 independent 20-session windows by horizon count; independence is not established.";
  const volatilityModel = model?.models?.volup;
  const volatilityProbability = isIndex && model?.available
    ? predict(volatilityModel, model.features, last)
    : NaN;
  $("vol").textContent = Number.isFinite(volatilityProbability) ? pct(volatilityProbability) : "Not shown";
  $("volText").textContent = isIndex
    ? `Experimental NIFTY 50 estimate · 2019–2025 walk-forward AUC (logistic + H): ${walkForwardAuc("volup")}.`
    : "No per-stock forecasts are shown; only delayed historical prices are available.";
  $("volConfidence").textContent = isIndex
    ? "Classification of whether forward 10-session volatility exceeds the prior 60-session level; not an expected return or trading instruction."
    : "The volatility model is not applied to individual stocks.";
  const from = Math.max(256, f.length - 750), view = f.slice(from), dates = view.map(d => d.date);
  chart("price", "priceRead", dates, rows.slice(from).map(d => d.close), v => v.toLocaleString("en-IN", { maximumFractionDigits: 0 }));
  chart("hChart", "hRead", dates, view.map(d => d.h256), v => v.toFixed(2), [0.40, 0.59]);
  const pts = rsPoints(logReturns(rows).slice(-256));
  $("rs").innerHTML = "<tr><th>Block length n (days)</th><th>R/S measured</th><th>R/S expected if random</th></tr>" +
    pts.map(q => `<tr><td>${q.n}</td><td>${q.observed.toFixed(2)}</td><td>${q.random.toFixed(2)}</td></tr>`).join("");
  renderRsIllustration(logReturns(rows).slice(-128));
  $("results").hidden = false;
  const age = Math.floor((Date.now() - Date.parse(last.date)) / 86400000);
  const trainedThrough = model?.trained_through || "not trained";
  const calibratedThrough = model?.calibrated_through || "not calibrated";
  $("status").textContent =
    `${name.toUpperCase()} · source: ${uploaded ? "user-supplied CSV" : source} · ` +
    `latest displayed observation: ${last.date} · intentionally delayed at least ${publicationSettings.minimum_price_lag_days} days · ` +
    `model trained through: ${trainedThrough} · ` +
    `calibrated through: ${calibratedThrough}.` +
    (fallbackReason ? ` Live source unavailable; using the bundled snapshot (${fallbackReason}).` : "") +
    (!model?.available ? " Volatility model artifact is unavailable." : "") +
    (age > 120 ? " WARNING: the delayed observation is over 120 calendar days old; verify data freshness." : "");
  $("status").classList.toggle("warn", age > 120 || Boolean(fallbackReason));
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
  $("status").textContent = "Fetching public market data…";
  try {
    const market = await fetchRows(INDEX);
    const selected = name === INDEX ? market : await fetchRows(name);
    if (mine === run) {
      show(name, selected.rows, market.rows, selected.source, false, selected.fallbackReason || market.fallbackReason);
    }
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
    if (mine === run) {
      show(file.name, rows, market.rows, "user-supplied CSV", true, market.fallbackReason);
    }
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
    $("targetEvidence").innerHTML =
      '<section class="card"><p class="verdict">Evidence unavailable.</p><p class="muted">The Gate 0 model artifact could not be loaded.</p></section>';
    $("splitExplanation").textContent = "Model split dates are unavailable.";
    $("selectionStatus").textContent = "Selection provenance is unavailable.";
    return;
  }
  const targets = {
    up5: { label: "5-session direction", verdict: "No demonstrated skill for directional use." },
    up20: { label: "20-session direction", verdict: "Hurst uplift is not a reliable improvement." },
    volup: { label: "10-session volatility", verdict: "Experimental classification; not a trading signal." },
  };
  const models = [
    ["logistic", "Logistic regression"],
    ["boosting", "Boosted trees"],
    ["lstm", "LSTM"],
  ];
  const format = value => Number.isFinite(value) ? value.toFixed(3) : "n/a";
  const cards = [];
  for (const [target, targetInfo] of Object.entries(targets)) {
    const summary = model.results[target];
    if (!summary) continue;
    const logistic = summary["logistic|with_h"];
    const modelLines = models.map(([key, label]) => {
      const noH = summary[`${key}|without_h`];
      const withH = summary[`${key}|with_h`];
      const uplift = model.significance[`${target}|${key}`];
      if (!noH || !withH || !uplift) return "";
      return `<li>${label}: AUC ${format(noH.auc)} without H, ${format(withH.auc)} with H; ` +
        `H uplift ${format(uplift.auc_gain)}, 95% interval [${format(uplift.ci95?.[0])}, ${format(uplift.ci95?.[1])}]; ` +
        `${uplift.years_better}/${uplift.years} years improved.</li>`;
    }).join("");
    const auc = logistic?.auc;
    const brier = logistic?.brier;
    cards.push(
      `<article class="card evidence-card"><p class="verdict">${targetInfo.verdict}</p>` +
      `<h2>${targetInfo.label}</h2>` +
      `<dl class="evidence-metrics">` +
      `<dt>Walk-forward AUC (logistic + H)</dt><dd>${format(auc)}</dd>` +
      `<dt>Brier score (logistic + H)</dt><dd>${format(brier)}</dd>` +
      `<dt>Pooled rows</dt><dd>${Number(summary.n).toLocaleString("en-IN")}</dd>` +
      `<dt>Distinct trading days</dt><dd>${Number(summary.n_trading_days).toLocaleString("en-IN")}</dd>` +
      `<dt>Walk-forward dates</dt><dd>${summary.date_start}–${summary.date_end}</dd>` +
      `</dl><details class="section-gap"><summary>Compare models with and without Hurst</summary>` +
      `<ul class="evidence-models">${modelLines}</ul></details></article>`
    );
  }
  $("targetEvidence").innerHTML = cards.length
    ? cards.join("")
    : '<section class="card"><p class="verdict">Evidence unavailable.</p><p class="muted">No Gate 0 target results were found.</p></section>';
  const selectionStatus = model.selection_evidence?.["2026_status"];
  $("selectionStatus").textContent =
    `Evidence source: ${model.selection_evidence?.source || "unverified"}. ` +
    (selectionStatus ? `2026 was ${selectionStatus}.` : "2026 selection status unavailable.");
  const modelDates = model.models?.up20?.calibration;
  $("splitExplanation").textContent = modelDates
    ? `Training through ${model.models.up20.training_end}; calibration observations ${modelDates.fit_start}–${modelDates.fit_end}; holdout ${modelDates.validation_start}–${modelDates.validation_end}. ` +
      `The production forecast artifact includes data through ${model.latest_market_observation}; 2026 holdout results are consumed and are not selection evidence.`
    : "Split dates are unavailable because the forecast artifact is incomplete.";
}

async function loadPublicationSettings() {
  const response = await fetch("./publication-config.json", { cache: "no-store" });
  if (!response.ok) throw new Error(`Publication settings returned ${response.status}.`);
  const config = await response.json();
  const safeguards = config.public_release_safeguards;
  if (!safeguards || typeof safeguards.enabled !== "boolean" ||
      safeguards.show_per_stock_forecasts !== false) {
    throw new Error("Publication safeguards are missing or permit per-stock forecasts.");
  }
  if (safeguards.enabled &&
      (!Number.isInteger(safeguards.minimum_price_lag_days) ||
       safeguards.minimum_price_lag_days < 93)) {
    throw new Error("Public price delay must be at least 93 days.");
  }
  return {
    enabled: safeguards.enabled,
    minimum_price_lag_days: safeguards.enabled ? safeguards.minimum_price_lag_days : 0,
  };
}

async function loadSnapshotMetadata() {
  try {
    const response = await fetch(`${SNAPSHOTS}metadata.json?_=${Date.now()}`, { cache: "no-store" });
    if (!response.ok) throw new Error(`Snapshot metadata returned ${response.status}.`);
    const metadata = await response.json();
    $("snapshotStamp").textContent =
      `Bundled CSV snapshot last updated ${metadata.built_at_utc}; latest included observation: ` +
      `${metadata.latest_included_observation}; minimum lag: ${metadata.minimum_price_lag_days} days.`;
  } catch (error) {
    $("snapshotStamp").textContent =
      `Bundled CSV snapshot metadata unavailable (${error.message}); live-source refresh is still attempted.`;
  }
}

(async () => {
  bindNavigation();
  observeAnimations();
  try {
    publicationSettings = await loadPublicationSettings();
  } catch (error) {
    model = { available: false };
    $("status").textContent = `Publication safeguards unavailable: ${error.message}`;
    $("status").classList.add("error");
    evidence();
    await loadSnapshotMetadata();
    return;
  }
  try {
    const response = await fetch("./model.json", { cache: "no-store" });
    if (!response.ok) throw new Error(`Model artifact returned ${response.status}`);
    model = await response.json();
  } catch (e) {
    model = { available: false };
    $("status").textContent = `Model artifact unavailable: ${e.message}`;
  }
  const stocks = Array.isArray(model.stocks) ? model.stocks : [];
  $("symbol").replaceChildren();
  for (const symbol of [INDEX, ...stocks]) {
    const option = document.createElement("option");
    option.value = symbol;
    option.textContent = symbol.toUpperCase();
    $("symbol").append(option);
  }
  $("symbol").onchange = () => { $("file").value = ""; load(); };
  $("refresh").onclick = () => { $("file").value = ""; load(); };
  $("file").onchange = loadFile;
  evidence();
  await loadSnapshotMetadata();
  load();
})();
