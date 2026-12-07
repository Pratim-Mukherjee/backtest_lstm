# FractalEdge

FractalEdge is a research dashboard for NIFTY 50 and its constituent stocks. It refreshes daily NSE observations on each dashboard request, calculates rolling rescaled-range (R/S) Hurst features, and displays experimental forecast probabilities beside chronological validation evidence.

**Research and education only.** Forecasts are not investment recommendations, trading instructions, or promises of profit. The application cannot assess a user's circumstances or risk tolerance.

## What the dashboard shows

- Latest available daily OHLCV observation and its date for the selected index or stock.
- A 256-observation rolling Hurst estimate and historical price/Hurst charts.
- 5-session and 20-session direction estimates, plus the probability of higher realized volatility over the next 10 sessions.
- The 5-session model is labelled **No demonstrated skill** (holdout AUC 0.479); its probability is not displayed.
- Holdout base rate, AUC, Brier score, pooled sample count, distinct trading days, and dates beside walk-forward results.
- Walk-forward comparisons of logistic regression, boosted trees, and LSTM, with and without Hurst features, plus block-bootstrap intervals for the Hurst-feature performance difference.

Model probabilities are not estimates of investment returns or trading confidence. AUC measures ranking, not return. Forecast evaluation excludes transaction costs and does not establish a profitable strategy.

## Data source and freshness

The dashboard fetches the selected daily CSV directly from the public [`eod2_data` repository](https://github.com/BennyThadikaran/eod2_data) on each refresh, bypassing browser cache. Prices are described by that provider as split/bonus adjusted, not dividend adjusted. It is a third-party historical feed, not an official NSE service or guaranteed real-time quote.

The page displays the latest observation date and warns when it is more than five calendar days old. If the provider is unavailable, the page displays the error instead of inventing or silently substituting prices. Actual exchange holidays, provider publication delays, revisions, and licensing terms remain relevant.

## Install and run locally (Windows)

Use Python 3.12. In PowerShell:

```powershell
cd C:\Users\USER\backtest_lstm
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

In Git Bash, activate the same environment with:

```bash
source venv/Scripts/activate
```

## Local sign-in and profile

The local FastAPI app supports account registration, sign-in, and a SQLite-backed profile/watchlist. Passwords are PBKDF2-hashed; sessions use server-stored random tokens in HttpOnly cookies, with CSRF and exact-origin checks. The account database defaults to `data/fractaledge-auth.sqlite3` and is ignored by Git. Set `FRACTALEDGE_AUTH_DB` to move it to persistent storage.

GitHub Pages is static and cannot run FastAPI or store accounts. The Pages build omits account screens, account JavaScript, and auth API configuration entirely. Local accounts are available only when running the FastAPI app.

Email verification and password recovery are not implemented. The self-hosted account feature is for local research use and is not ready for unrestricted public registration until those flows and production operations are configured.
In `FRACTALEDGE_ENV=production`, self-registration is disabled unless `FRACTALEDGE_ALLOW_REGISTRATION=true` is explicitly set. Keep it disabled until account verification, recovery and abuse controls are in place.

## Train all research and forecast models

Run this from the repository root, with the environment active:

```bash
python scripts/train_all_models.py
```

This command fetches and validates the latest available daily data for the NIFTY 50 index and the current constituent universe, then:

1. Runs expanding chronological, horizon-gapped comparisons for logistic regression, boosted trees, and LSTM, with and without Hurst features. It reports AUC, average precision, Brier score, log loss, 10-bin calibration error, pooled rows, and distinct trading days. The development walk-forward cutoff defaults to 2025 (`--max-test-year 2025`).
2. Estimates uncertainty in paired Hurst-feature differences by resampling calendar quarters within each test year; the interval is for the mean annual AUC difference, not pooled-row AUC.
3. Fits calibrated 5-session and 20-session direction and 10-session volatility probability models using chronological training, calibration, and later holdout periods.
4. Writes the validated evidence to `research/results.json` and `research/significance.json`, the forecast artifact to `static/model.json`, and the local raw CSV cache to `data/raw/eod2/`.

The walk-forward LSTM experiment can take a long time and needs adequate memory. It deliberately runs all model comparisons rather than presenting the supplied ZIP's unverified precomputed results. If the fresh provider data is incomplete or invalid, training stops rather than replacing the forecast artifact with fabricated results.
The chronological model split keeps training, calibration, and holdout periods separate, with a 35-calendar-day label gap. Training checks each symbol's future label-end date against the next split; legacy walk-forward folds also purge the forward-label horizon. Holdout data are never moved into training to make the training date newer.

The 2026 walk-forward period has already been inspected and overlaps the reported holdout period. Treat it as consumed evidence, not an untouched test set; the experiment runner now defaults to test years through 2025 so it is not reused for feature selection. A genuinely fresh final evaluation requires data from a later, previously unseen period.

To screen the original H128/H256 features against H50/H100, their hybrid, and a no-Hurst baseline without replacing the existing evidence or forecast, run:

```bash
python research/hurst_window_experiment.py data/raw/eod2 --output-dir research/hurst_window_output --bootstrap-samples 1000 --seed 0
```

This optional screen uses only the 2019–2025 development folds and writes separate paired predictions and metrics. The current R/S implementation has only two scales for a 50-observation window and three for a 100-observation window, so treat these short-window estimates as noisy candidates, not an assumed improvement.

Some symbols in the provider have malformed OHLC candles in their oldest history. The loader reports and discards each affected symbol's records through its last malformed candle, then uses only the later data; it does not invent or repair prices. If no later clean observations remain, that symbol is rejected.

The repository includes a previously generated forecast artifact. Refresh it by running the training command; until training completes successfully, keep the existing artifact rather than publishing a partial or fabricated replacement.

## Start the website

After training:

```bash
python -m uvicorn app:app --reload
```

Open <http://127.0.0.1:8000/>. API documentation is at <http://127.0.0.1:8000/docs>. Stop the server with `Ctrl+C`.

Market prices are fetched afresh when the dashboard refreshes; model training is not run on every page load. To update the model, rerun `python scripts/train_all_models.py`, then refresh the page.

## Tests

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

The Python/browser feature-parity test requires Node.js. Install Node.js 20 or newer to run it locally; GitHub Actions installs Node.js 20 and runs the full suite before deployment.

## GitHub Pages deployment

The Pages build is static and works below the repository path `/backtest_lstm/`. It fetches the latest available daily CSV from the named public data source on each page load; it does not provide intraday quotes. The page labels provider dates and warns when data are stale.

Push to `master` to run the test suite, build `pages-build/` without local sign-in/profile or API code, and publish only that generated folder. Enable **Settings → Pages → Build and deployment → GitHub Actions** once in the repository. No FastAPI URL or account service is required.

To build the bundle locally:

```bash
python scripts/build_pages.py
```

Serve `pages-build/` with any static file server. To exercise repository-subpath URLs, mount it at `/backtest_lstm/`; all site assets use relative paths.

## Method and limitations

- R/S Hurst uses the Anis–Lloyd finite-sample correction so independent noise is centred near `H = 0.5`. Estimates are noisy and regime-dependent; the Hurst statistic is not a standalone directional signal.
- Williams pivot fractals are available only after the two following sessions have completed.
- Every feature uses data available by its observation date. Training, calibration, and holdout windows are chronological with a gap to avoid overlapping forward labels.
- Hurst ablation comparisons report whether H features add measurable performance; no positive result is assumed.
- Historical members of today's NIFTY 50 are used in the pooled experiments, which creates survivorship bias.
- The portfolio-backtest form is deliberately disabled: a complete, verified effective-dated membership history, matching constituent prices, and validated cost schedules are not available in this repository. The legacy `strategy.py` assumptions are illustrative, not verified evidence.
- Daily moves above 25% are masked in return features as a basic corporate-action safeguard. This can also mask genuine extreme moves.
- Forecast model holdout metrics are not a live guarantee, and they are not a cost-adjusted backtest. The dashboard does not tell users to buy or sell.
- Data availability, revisions, terms of use, and delays are controlled by the third-party source.

## Portfolio backtest research

The separate [`research/portfolio_backtest.py`](./research/portfolio_backtest.py) framework supports effective-dated membership, calibrated forecast provenance, nested chronological strategy selection, next-session-open execution, configurable Indian equity delivery charges, benchmarks, regime summaries, and cost/slippage sensitivity. It fails closed when point-in-time membership is missing and refuses to overwrite a result file.

No empirical portfolio result is available: the repository lacks point-in-time constituents, complete historical prices for removed members, and archived fold-specific calibrated production forecasts. The framework's optional logistic/Platt OOF forecasts are research-only and are not the production model's historical predictions. The consumed 2026 holdout is excluded. Read the [audit and status report](./research/portfolio_backtest_report.md) before supplying data or interpreting synthetic tests. **This system is not ready for trading.**

## Architecture

```text
eod2_data daily CSVs ── fresh browser fetch ──> Pages bundle (pages-build/)
         │
         └── training script ──> research models / walk-forward evidence
                               └── static/model.json ──> calibrated probabilities
                                    │
                                    └── Pages build ──> model.json
```

The local FastAPI app serves `static/`, including its local-only account interface. GitHub Pages publishes only `pages-build/`; that bundle has no account UI, auth requests, or server dependency.

## License

MIT License. See [LICENSE](./LICENSE).
