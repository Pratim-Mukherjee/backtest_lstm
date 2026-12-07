# NIFTY 50 Portfolio Backtest Audit and Status

## Decision

**Not ready for trading. No portfolio backtest result is reported.** The repository has no verified point-in-time NIFTY 50 membership history or matching price history for removed constituents. The existing model artifact is a final fitted model, not a series of historical, fold-specific calibrated forecasts. Running the new simulator against today's constituent list would create survivorship bias, so it deliberately fails closed when membership coverage is missing.

The previously examined 2026 evidence is consumed and excluded. The 20-session AUC cited in the project history (0.661 over 107 trading sessions) is classification evidence only; it is not evidence of net strategy returns, and this work did not use it to choose a strategy.

## Audit of the existing backtest

| Area | Finding in `strategy.py` | Consequence |
|---|---|---|
| Universe | The available universe is a static list of current constituents; there are no effective-dated membership records. | Historical constituent tests would have survivorship bias. |
| Transaction costs | The illustrative schedule uses 0.0335% for NSE transaction charges, 0.03% brokerage without applying its stated per-order cap, omits DP charges, and excludes SEBI charges from its GST base. The current Zerodha delivery tariff consulted for the replacement uses zero delivery brokerage, 0.00307% NSE charges, and a ₹15.34 sell-side DP debit. | Legacy costs do not match the cited delivery tariff and may distort results. Tariffs are broker- and date-specific. |
| Execution | A signal from the previous row is acted on using the current row's close. Close-triggered stops are also applied at that close. | These fills are not a clean signal-at-close, execution-at-next-open simulation and may be unachievable. |
| Accounting | Daily P&L is scaled by a notional position fraction, while entry/exit cost multipliers are applied to total equity rather than actual order notional. End-of-test liquidation records a trade but does not charge a sell fee or slippage. | Equity and cost accounting are inconsistent with the stated position size. |
| Evaluation | Trade win/loss statistics use gross price returns; turnover, a walk-forward threshold-selection process, cost/slippage sensitivity, and regime-separated results are absent. | The reported trade metrics cannot establish net, robust performance. |

The replacement leaves `strategy.py`, the production training path, and production artifacts unchanged.

## Research framework added

`research/portfolio_backtest.py` is an isolated research module. It provides:

- Effective-dated membership validation (inclusive `valid_from`/`valid_to`), overlap detection, and a hard error when membership or member price history is absent. It never substitutes the current universe.
- A separate expanding-window logistic/Platt OOF forecast generator with a fixed seed, train/calibration label-gap checks, and an exclusion of forecasts whose 20-session labels would reach the consumed 2026 period. These are **research-only forecasts**, not archived predictions from the production model.
- Long/flat signals selected by predeclared candidate grids in inner chronological windows; outer windows are reserved for evaluation. Inner windows must be purged from outer test periods and cannot overlap.
- Signal-at-close, next-NIFTY-session-open execution, per-order charges on actual traded notional, adverse slippage, membership exits, lagged close-based stops, time exits, and explicit final-session liquidation. Missing next-session fills fail rather than being silently delayed.
- Sharpe, Sortino, CAGR, maximum drawdown, Calmar, turnover, win rate, profit factor, and net expectancy, plus lagged bull/bear/sideways/high-volatility summaries.
- A NIFTY 50 **price-index** buy-and-hold reference, a simple momentum reference, and cost/slippage sensitivity scenarios.
- JSON output with outer-fold trades and daily equity curves that refuses to overwrite an existing result file.

The configurable default delivery schedule reflects the Zerodha charges page consulted for this audit: zero delivery brokerage; 0.10% STT on each side; 0.00307% NSE transaction charges; ₹10/crore SEBI charges; 0.015% buy stamp duty; 18% GST on brokerage, exchange, SEBI, and IPFT charges; and ₹15.34 per scrip sold for DP charges. Source: [Zerodha charges](https://zerodha.com/charges/). Verify the live tariff and replace it with the intended broker's schedule before any study. The flat schedule is a sensitivity assumption, not a reconstruction of historical rate changes.

Slippage is a configurable fixed adverse basis-point amount per side. It is not a calibrated market-impact model: volume participation, spread, liquidity, and order-size impact are not modeled.

## Evidence and comparison

| Evidence | Result | Interpretation |
|---|---:|---|
| Existing 20-session classifier | AUC 0.661 over 107 sessions, as cited in prior project evidence | Not a portfolio return; period is consumed and too short to establish robustness. |
| Existing `strategy.py` backtest | Not accepted as a valid comparison | Universe, execution, cost-base, and end-liquidation defects above. |
| New strategy vs NIFTY price index / momentum | **Not calculated** | Point-in-time constituents, complete member prices, and matching OOF forecasts are unavailable. |
| Cost/slippage and market-regime sensitivity | **Not calculated** | Requires the same missing historical inputs. |
| Trading readiness | **No** | No credible net out-of-sample portfolio evidence exists. |

No performance improvement is claimed, and no production model or the consumed holdout was changed or retrained.

## Inputs required before running an empirical study

1. A sourced, complete membership file with columns `symbol, valid_from, valid_to`; dates are inclusive, every former constituent must be represented, and symbol changes need a documented mapping.
2. Daily `date, symbol, open, close, volume` prices for every member throughout its membership and NIFTY 50 index prices over every evaluation session. Include a documented corporate-action/price-adjustment policy. The repository's public data source is described as split/bonus adjusted but not dividend adjusted; do not treat it as verified executable prices or a total-return benchmark. The current simulator's share accounting and fee schedule do not reconstruct corporate actions or historical tariffs.
3. Fold-specific calibrated forecast rows with `signal_date, symbol, probability, model_train_end, train_label_end, calibration_start, calibration_end, calibration_label_end`; use only forecasts generated without future information. To evaluate the production model, archive/recreate its historical fold predictions rather than assuming the final artifact represents past models.
4. Predeclared outer test windows and candidate configurations. Candidate thresholds, position fractions, holding periods, and stop rules may be compared only inside the outer fold's purged inner windows. Keep all test outcomes out of selection.
5. A benchmark suitable for the intended comparison. The implemented NIFTY price-index benchmark excludes dividends and is explicitly not an investable total-return benchmark.

## Running the framework once verified inputs exist

The module API is importable from the repository root. The feature panel must contain `date`, `symbol`, `up20`, `fwd20`, and the `BASE + HURST` columns from `research/features.py`; the price table and membership schema are described above. Example outline:

```python
from research.portfolio_backtest import (
    OuterFold,
    StrategyConfig,
    TimeWindow,
    generate_calibrated_oof_forecasts,
    load_membership,
    nested_walk_forward,
    write_results_separately,
)

membership = load_membership("data/point_in_time_membership.csv")
forecasts = generate_calibrated_oof_forecasts(feature_panel, membership)
results = nested_walk_forward(
    forecasts,
    price_table,
    membership,
    outer_folds=[
        OuterFold(
            test_start="2024-01-01",
            test_end="2025-01-01",
            inner_windows=(
                TimeWindow("2021-01-01", "2022-01-01"),
                TimeWindow("2022-01-01", "2023-01-01"),
            ),
        ),
    ],
    candidates=[
        StrategyConfig(
            entry_threshold=0.60,
            exit_threshold=0.45,
            holding_sessions=20,
            position_size=0.05,
            max_positions=10,
            stop_loss_pct=0.08,
        ),
    ],
)
write_results_separately(
    results,
    "research/portfolio_backtest_output/experiment-001.json",
)
```

This is an API example, not a runnable result for the repository's current data. Use multiple inner windows and a genuinely predeclared candidate grid; one candidate/window is not sufficient evidence. Pick a new output filename for every run. The tests can be run with:

```powershell
python -m pytest tests\test_portfolio_backtest.py -q
```

Passing synthetic tests verifies implementation behavior only; it does not validate data quality, profitability, or trading readiness.
