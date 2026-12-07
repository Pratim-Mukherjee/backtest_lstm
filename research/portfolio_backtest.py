"""Research-only nested walk-forward backtesting for long/flat equity portfolios.

This module never falls back to the repository's current-constituent universe.
Input probabilities must be calibrated out-of-fold forecasts with date provenance.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import date as date_type, datetime
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

if __package__:
    from .features import BASE, HURST
else:
    from features import BASE, HURST


INDEX_SYMBOL = "nifty 50"
LABEL_HORIZON = 20
DEFAULT_LABEL_GAP_DAYS = 35
CONSUMED_HOLDOUT_YEAR = 2026
DELIVERY_TARIFF_SOURCE = "https://zerodha.com/charges/"


class MissingPointInTimeMembershipError(ValueError):
    """Raised when a backtest would otherwise fall back to today's constituents."""


def load_membership(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if not source.is_file():
        raise MissingPointInTimeMembershipError(
            f"No point-in-time membership file found at {source}; "
            "current constituents are not a valid historical substitute."
        )
    return validate_membership(pd.read_csv(source))


def validate_membership(membership: pd.DataFrame) -> pd.DataFrame:
    required = {"symbol", "valid_from", "valid_to"}
    missing = required.difference(membership.columns)
    if missing:
        raise ValueError(f"Membership data missing columns: {sorted(missing)}")
    if membership.empty:
        raise ValueError("Point-in-time membership data cannot be empty.")
    frame = membership.loc[:, ["symbol", "valid_from", "valid_to"]].copy()
    frame["symbol"] = frame["symbol"].astype(str).str.strip().str.lower()
    if frame["symbol"].eq("").any():
        raise ValueError("Membership symbols cannot be empty.")
    frame["valid_from"] = pd.to_datetime(frame["valid_from"], errors="raise").dt.normalize()
    frame["valid_to"] = pd.to_datetime(frame["valid_to"], errors="coerce").dt.normalize()
    if (frame["valid_to"].notna() & (frame["valid_to"] < frame["valid_from"])).any():
        raise ValueError("Membership valid_to cannot precede valid_from.")
    frame = frame.sort_values(["symbol", "valid_from"]).reset_index(drop=True)
    for symbol, rows in frame.groupby("symbol", sort=False):
        ends = rows["valid_to"].fillna(pd.Timestamp.max.normalize()).to_numpy()
        starts = rows["valid_from"].to_numpy()
        if len(rows) > 1 and np.any(starts[1:] <= ends[:-1]):
            raise ValueError(f"Overlapping membership intervals for {symbol}.")
    return frame


def _membership_intervals(membership: pd.DataFrame):
    frame = validate_membership(membership)
    return {
        symbol: list(zip(group.valid_from, group.valid_to))
        for symbol, group in frame.groupby("symbol", sort=False)
    }


def _is_member(intervals, symbol: str, date) -> bool:
    day = pd.Timestamp(date).normalize()
    return any(
        start <= day and (pd.isna(end) or day <= end)
        for start, end in intervals.get(str(symbol).lower(), ())
    )


def validate_prices(prices: pd.DataFrame) -> pd.DataFrame:
    required = {"date", "symbol", "open", "close", "volume"}
    missing = required.difference(prices.columns)
    if missing:
        raise ValueError(f"Price data missing columns: {sorted(missing)}")
    frame = prices.loc[:, ["date", "symbol", "open", "close", "volume"]].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
    frame["symbol"] = frame["symbol"].astype(str).str.strip().str.lower()
    for column in ("open", "close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if frame.duplicated(["date", "symbol"]).any():
        raise ValueError("Price data has duplicate date/symbol rows.")
    if not np.isfinite(frame[["open", "close", "volume"]].to_numpy(dtype=float)).all():
        raise ValueError("Price data contains non-finite OHLCV values.")
    if (frame[["open", "close"]] <= 0).any().any() or (frame["volume"] < 0).any():
        raise ValueError("Prices must be positive and volume cannot be negative.")
    return frame.sort_values(["date", "symbol"]).reset_index(drop=True)


FORECAST_COLUMNS = {
    "signal_date",
    "symbol",
    "probability",
    "model_train_end",
    "train_label_end",
    "calibration_start",
    "calibration_end",
    "calibration_label_end",
}


def validate_calibrated_forecasts(forecasts: pd.DataFrame) -> pd.DataFrame:
    missing = FORECAST_COLUMNS.difference(forecasts.columns)
    if missing:
        raise ValueError(f"Forecast data missing columns: {sorted(missing)}")
    if forecasts.empty:
        raise ValueError("Calibrated forecast data cannot be empty.")
    frame = forecasts.copy()
    date_columns = (
        "signal_date",
        "model_train_end",
        "train_label_end",
        "calibration_start",
        "calibration_end",
        "calibration_label_end",
    )
    for column in date_columns:
        frame[column] = pd.to_datetime(frame[column], errors="raise").dt.normalize()
    if "label_end" in frame:
        frame["label_end"] = pd.to_datetime(frame["label_end"], errors="raise").dt.normalize()
        if (frame["label_end"] <= frame["signal_date"]).any():
            raise ValueError("20-session label_end must follow its signal date.")
        if (frame["label_end"] >= pd.Timestamp(CONSUMED_HOLDOUT_YEAR, 1, 1)).any():
            raise ValueError("Forecast labels cannot consume the 2026 holdout.")
    frame["symbol"] = frame["symbol"].astype(str).str.strip().str.lower()
    frame["probability"] = pd.to_numeric(frame["probability"], errors="raise")
    if not np.isfinite(frame["probability"]).all() or not frame["probability"].between(0, 1).all():
        raise ValueError("Calibrated probabilities must be finite and in [0, 1].")
    if frame.duplicated(["signal_date", "symbol"]).any():
        raise ValueError("Forecast data has duplicate signal_date/symbol rows.")
    valid_order = (
        (frame["model_train_end"] < frame["calibration_start"])
        & (frame["model_train_end"] <= frame["train_label_end"])
        & (frame["train_label_end"] < frame["calibration_start"])
        & (frame["calibration_start"] <= frame["calibration_end"])
        & (frame["calibration_end"] <= frame["calibration_label_end"])
        & (frame["calibration_end"] < frame["signal_date"])
        & (frame["calibration_label_end"] < frame["signal_date"])
    )
    if not valid_order.all():
        raise ValueError("Forecast training/calibration labels overlap their signal date.")
    return frame.sort_values(["signal_date", "symbol"]).reset_index(drop=True)


@dataclass(frozen=True)
class CostSchedule:
    """Configurable NSE cash-equity delivery charges.

    Defaults use the published Zerodha individual delivery tariff as of 2026-12-07.
    Brokerage is zero for this example broker; statutory charges and DP debit are
    still charged. Replace this schedule with the user's broker tariff before use.
    """

    brokerage_rate: float = 0.0
    brokerage_cap_inr: Optional[float] = None
    stt_buy_rate: float = 0.001
    stt_sell_rate: float = 0.001
    nse_transaction_rate: float = 0.0000307
    sebi_rate: float = 0.000001
    stamp_buy_rate: float = 0.00015
    gst_rate: float = 0.18
    ipft_rate: float = 0.000000001
    dp_charge_inr: float = 15.34
    tariff_source: str = DELIVERY_TARIFF_SOURCE

    def __post_init__(self):
        rates = (
            self.brokerage_rate,
            self.stt_buy_rate,
            self.stt_sell_rate,
            self.nse_transaction_rate,
            self.sebi_rate,
            self.stamp_buy_rate,
            self.gst_rate,
            self.ipft_rate,
            self.dp_charge_inr,
        )
        if not all(np.isfinite(value) and value >= 0 for value in rates):
            raise ValueError("Cost rates and fixed charges must be finite and non-negative.")
        if (
            self.brokerage_cap_inr is not None
            and (
                not np.isfinite(self.brokerage_cap_inr)
                or self.brokerage_cap_inr < 0
            )
        ):
            raise ValueError("Brokerage cap must be finite and non-negative.")

    def charge(self, notional: float, side: str) -> dict[str, float]:
        if side not in {"buy", "sell"}:
            raise ValueError("side must be 'buy' or 'sell'.")
        if not np.isfinite(notional) or notional < 0:
            raise ValueError("Trade notional must be finite and non-negative.")
        brokerage = notional * self.brokerage_rate
        if self.brokerage_cap_inr is not None:
            brokerage = min(brokerage, self.brokerage_cap_inr)
        exchange = notional * self.nse_transaction_rate
        sebi = notional * self.sebi_rate
        ipft = notional * self.ipft_rate
        gst = self.gst_rate * (brokerage + exchange + sebi + ipft)
        stt = notional * (self.stt_buy_rate if side == "buy" else self.stt_sell_rate)
        stamp = notional * self.stamp_buy_rate if side == "buy" else 0.0
        dp = self.dp_charge_inr if side == "sell" else 0.0
        parts = {
            "brokerage": brokerage,
            "stt": stt,
            "exchange": exchange,
            "sebi": sebi,
            "ipft": ipft,
            "gst": gst,
            "stamp_duty": stamp,
            "dp": dp,
        }
        parts["total"] = float(sum(parts.values()))
        return parts

    def scaled(self, multiplier: float) -> "CostSchedule":
        if not np.isfinite(multiplier) or multiplier < 0:
            raise ValueError("Cost multiplier must be finite and non-negative.")
        return replace(
            self,
            brokerage_rate=self.brokerage_rate * multiplier,
            brokerage_cap_inr=(
                None if self.brokerage_cap_inr is None
                else self.brokerage_cap_inr * multiplier
            ),
            stt_buy_rate=self.stt_buy_rate * multiplier,
            stt_sell_rate=self.stt_sell_rate * multiplier,
            nse_transaction_rate=self.nse_transaction_rate * multiplier,
            sebi_rate=self.sebi_rate * multiplier,
            stamp_buy_rate=self.stamp_buy_rate * multiplier,
            ipft_rate=self.ipft_rate * multiplier,
            dp_charge_inr=self.dp_charge_inr * multiplier,
        )


@dataclass(frozen=True)
class StrategyConfig:
    entry_threshold: float
    exit_threshold: float
    holding_sessions: int
    position_size: float
    max_positions: int
    stop_loss_pct: Optional[float] = None
    max_exposure: float = 0.90

    def validate(self) -> None:
        if not 0 <= self.exit_threshold < self.entry_threshold <= 1:
            raise ValueError("Require 0 <= exit_threshold < entry_threshold <= 1.")
        if self.holding_sessions < 1 or self.max_positions < 1:
            raise ValueError("Holding sessions and max positions must be positive.")
        if not 0 < self.position_size <= 1 or not 0 < self.max_exposure <= 1:
            raise ValueError("Position size and max exposure must be in (0, 1].")
        if self.stop_loss_pct is not None and not 0 < self.stop_loss_pct < 1:
            raise ValueError("stop_loss_pct must be in (0, 1) or None.")


@dataclass(frozen=True)
class TimeWindow:
    start: str
    end: str


@dataclass(frozen=True)
class OuterFold:
    test_start: str
    test_end: str
    inner_windows: tuple[TimeWindow, ...]


def generate_calibrated_oof_forecasts(
    frame: pd.DataFrame,
    membership: pd.DataFrame,
    first_test_year: int = 2019,
    last_test_year: int = 2025,
    calibration_days: int = 183,
    label_gap_days: int = DEFAULT_LABEL_GAP_DAYS,
    label_horizon: int = LABEL_HORIZON,
) -> pd.DataFrame:
    """Fit research-only logistic/Platt models in expanding chronological folds."""
    if label_horizon != LABEL_HORIZON:
        raise ValueError(f"This strategy requires a {LABEL_HORIZON}-session label horizon.")
    if calibration_days < 1 or label_gap_days < DEFAULT_LABEL_GAP_DAYS:
        raise ValueError(
            f"Calibration days must be positive and label gap at least "
            f"{DEFAULT_LABEL_GAP_DAYS} calendar days."
        )
    if last_test_year >= CONSUMED_HOLDOUT_YEAR:
        raise ValueError("The consumed 2026 period cannot be used for forecast folds.")
    if first_test_year > last_test_year:
        raise ValueError("first_test_year must not exceed last_test_year.")
    intervals = _membership_intervals(membership)
    required = {"date", "symbol", "up20", "fwd20", *BASE, *HURST}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Feature panel missing columns: {sorted(missing)}")
    panel = frame.copy()
    panel["date"] = pd.to_datetime(panel["date"], errors="raise").dt.normalize()
    panel["symbol"] = panel["symbol"].astype(str).str.strip().str.lower()
    panel = panel.loc[
        panel["date"] < pd.Timestamp(CONSUMED_HOLDOUT_YEAR, 1, 1)
    ].copy()
    if panel.empty:
        raise ValueError("No feature history remains before the consumed 2026 period.")
    if panel["symbol"].eq("").any() or panel.duplicated(["date", "symbol"]).any():
        raise ValueError("Feature panel symbols must be non-empty and date/symbol unique.")
    panel["up20"] = pd.to_numeric(panel["up20"], errors="raise")
    panel["fwd20"] = pd.to_numeric(panel["fwd20"], errors="raise")
    for column in BASE + HURST:
        panel[column] = pd.to_numeric(panel[column], errors="raise")
    known_labels = panel["up20"].dropna()
    if not known_labels.isin([0, 1]).all():
        raise ValueError("up20 labels must be binary.")
    if not np.isfinite(panel.loc[panel["up20"].notna(), "fwd20"]).all():
        raise ValueError("Known up20 labels require finite fwd20 values.")
    absent_symbols = set(intervals).difference(panel["symbol"].unique())
    if absent_symbols:
        raise ValueError(
            "Point-in-time membership contains symbols without price/features: "
            f"{sorted(absent_symbols)}"
        )
    panel = panel.sort_values(["symbol", "date"]).reset_index(drop=True)
    label_end = panel.groupby("symbol", sort=False)["date"].shift(-label_horizon)
    panel["_label_end"] = label_end
    panel["_year"] = panel["date"].dt.year
    active = np.fromiter(
        (_is_member(intervals, symbol, date)
         for symbol, date in zip(panel.symbol, panel.date)),
        dtype=bool,
        count=len(panel),
    )
    panel = panel.loc[active].reset_index(drop=True)
    features = BASE + HURST
    raw = panel[features].to_numpy(dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError("Feature panel contains non-finite model inputs.")
    y = panel["up20"].fillna(0).to_numpy(dtype=int)
    forecasts = []

    for year in range(first_test_year, last_test_year + 1):
        test_start = pd.Timestamp(year=year, month=1, day=1)
        calibration_end = test_start - pd.Timedelta(days=label_gap_days)
        calibration_start = calibration_end - pd.Timedelta(days=calibration_days)
        training_end = calibration_start - pd.Timedelta(days=label_gap_days)
        known = panel["up20"].notna() & panel["_label_end"].notna()
        train = known & (panel["date"] <= training_end)
        calibration = (
            known
            & (panel["date"] >= calibration_start)
            & (panel["date"] <= calibration_end)
        )
        test = known & (panel["_year"] == year)
        if train.sum() < 1000 or calibration.sum() < 100 or test.sum() == 0:
            continue
        train_label_end = panel.loc[train, "_label_end"].max()
        calibration_label_end = panel.loc[calibration, "_label_end"].max()
        if train_label_end >= calibration_start or calibration_label_end >= test_start:
            raise RuntimeError(f"{year} fold has overlapping 20-session labels.")
        if np.unique(y[train]).size < 2 or np.unique(y[calibration]).size < 2:
            raise RuntimeError(f"{year} train/calibration fold needs both classes.")

        mean = raw[train].mean(axis=0)
        std = raw[train].std(axis=0) + 1e-9
        scaled = np.clip((raw - mean) / std, -5, 5)
        estimator = LogisticRegression(C=0.01, max_iter=2000, random_state=0)
        estimator.fit(scaled[train], y[train])
        calibration_logits = estimator.decision_function(scaled[calibration]).reshape(-1, 1)
        calibrator = LogisticRegression(C=1e6, max_iter=2000, random_state=0)
        calibrator.fit(calibration_logits, y[calibration])
        test_logits = estimator.decision_function(scaled[test]).reshape(-1, 1)
        probability = calibrator.predict_proba(test_logits)[:, 1]

        fold = panel.loc[
            test,
            ["date", "symbol", "up20", "fwd20", "_label_end"],
        ].copy()
        fold = fold.rename(columns={
            "date": "signal_date",
            "up20": "label",
            "_label_end": "label_end",
        })
        fold["probability"] = probability
        fold["model_train_end"] = panel.loc[train, "date"].max()
        fold["train_label_end"] = train_label_end
        fold["calibration_start"] = calibration_start
        fold["calibration_end"] = calibration_end
        fold["calibration_label_end"] = calibration_label_end
        fold["fold_year"] = year
        forecasts.append(fold)

    if not forecasts:
        raise RuntimeError("No complete chronological forecast folds were generated.")
    return validate_calibrated_forecasts(pd.concat(forecasts, ignore_index=True))


def _metrics(equity: pd.Series, trades: Sequence[dict], traded_notional: float) -> dict:
    values = equity.to_numpy(dtype=float)
    returns = pd.Series(values).pct_change().dropna().to_numpy()
    if len(values) < 2 or values[0] <= 0 or values[-1] <= 0:
        cagr = 0.0
    else:
        cagr = float((values[-1] / values[0]) ** (252 / max(1, len(returns))) - 1)
    mean = float(np.mean(returns)) if len(returns) else 0.0
    std = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    downside = returns[returns < 0]
    downside_std = float(np.sqrt(np.mean(np.square(downside)))) if len(downside) else 0.0
    sharpe = mean / std * np.sqrt(252) if std > 0 else None
    sortino = mean / downside_std * np.sqrt(252) if downside_std > 0 else None
    drawdown = values / np.maximum.accumulate(values) - 1 if len(values) else np.array([])
    max_drawdown = float(-drawdown.min()) if len(drawdown) else 0.0
    trade_pnls = np.asarray([trade["net_pnl"] for trade in trades], dtype=float)
    trade_returns = np.asarray([trade["net_return"] for trade in trades], dtype=float)
    winners = trade_pnls[trade_pnls > 0]
    losers = trade_pnls[trade_pnls < 0]
    avg_equity = float(np.mean(values)) if len(values) else 0.0
    turnover = traded_notional / avg_equity if avg_equity > 0 else 0.0
    return {
        "cagr": cagr,
        "sharpe": float(sharpe) if sharpe is not None else None,
        "sortino": float(sortino) if sortino is not None else None,
        "maximum_drawdown": max_drawdown,
        "calmar": cagr / max_drawdown if max_drawdown > 0 else None,
        "turnover": turnover,
        "annualized_turnover": turnover * 252 / max(1, len(returns)),
        "win_rate": float(np.mean(trade_pnls > 0)) if len(trade_pnls) else None,
        "profit_factor": (
            float(winners.sum() / abs(losers.sum())) if len(losers) else None
        ),
        "net_expectancy": float(np.mean(trade_returns)) if len(trade_returns) else None,
        "trades": int(len(trades)),
        "ending_equity": float(values[-1]) if len(values) else None,
        "total_return": float(values[-1] / values[0] - 1) if len(values) > 1 else 0.0,
    }


def _simulate_scores(
    scores: pd.DataFrame,
    prices: pd.DataFrame,
    membership: pd.DataFrame,
    config: StrategyConfig,
    costs: CostSchedule,
    slippage_bps: float,
    initial_capital: float,
    start_date,
    end_date,
) -> dict:
    config.validate()
    if not np.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("Initial capital must be finite and positive.")
    if slippage_bps < 0 or not np.isfinite(slippage_bps):
        raise ValueError("Slippage must be finite and non-negative.")
    quotes = validate_prices(prices)
    intervals = _membership_intervals(membership)
    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()
    if start.year <= CONSUMED_HOLDOUT_YEAR <= end.year:
        raise ValueError("The consumed 2026 holdout is excluded from all backtest windows.")
    if end <= start:
        raise ValueError("Backtest end date must be after start date.")
    index_quotes = quotes.loc[quotes.symbol.eq(INDEX_SYMBOL)].set_index("date").sort_index()
    if index_quotes.empty:
        raise ValueError("NIFTY 50 index prices are required for portfolio simulation.")
    calendar = list(index_quotes.index[
        (index_quotes.index >= start) & (index_quotes.index <= end)
    ].unique())
    if len(calendar) < 2:
        raise ValueError("Backtest window needs at least two trading sessions.")
    quote_map = {
        (row.symbol, row.date): row
        for row in quotes.itertuples(index=False)
    }
    quotes_by_date = {
        date: {row.symbol: row for row in group.itertuples(index=False)}
        for date, group in quotes.groupby("date", sort=False)
    }
    calendar_position = {date: idx for idx, date in enumerate(calendar)}
    scheduled = {}
    for row in scores.itertuples(index=False):
        signal_date = pd.Timestamp(row.signal_date).normalize()
        symbol = str(row.symbol).lower()
        if symbol not in intervals:
            raise ValueError(f"No point-in-time membership coverage for {symbol}.")
        position = calendar_position.get(signal_date)
        if position is None:
            raise ValueError(
                f"Forecast signal date {signal_date.date()} is not an NIFTY session."
            )
        if (symbol, signal_date) not in quote_map:
            raise ValueError(
                f"No same-day close price for {symbol} forecast on {signal_date.date()}."
            )
        if not _is_member(intervals, symbol, signal_date):
            continue
        if position + 1 < len(calendar):
            execution_date = calendar[position + 1]
            if (symbol, execution_date) not in quote_map:
                raise ValueError(
                    f"No next-session execution quote for {symbol} on "
                    f"{execution_date.date()}."
                )
            scheduled.setdefault(execution_date, []).append(
                (symbol, float(row.score))
            )
    scores_by_date = {}
    for row in scores.itertuples(index=False):
        scores_by_date.setdefault(pd.Timestamp(row.signal_date).normalize(), []).append(
            (str(row.symbol).lower(), float(row.score))
        )

    cash = float(initial_capital)
    holdings = {}
    trades = []
    traded_notional = 0.0
    total_fees = 0.0
    total_slippage = 0.0
    equity_rows = []
    latest_score = {}

    def exit_position(symbol, date, raw_price, reason):
        nonlocal cash, traded_notional, total_fees, total_slippage
        position = holdings.pop(symbol)
        fill = raw_price * (1 - slippage_bps / 10000)
        notional = position["shares"] * fill
        charge = costs.charge(notional, "sell")
        credit = notional - charge["total"]
        cash += credit
        fee_total = position["buy_fees"] + charge["total"]
        slippage_total = position["buy_slippage"] + position["shares"] * (raw_price - fill)
        net_pnl = credit - position["entry_debit"]
        trades.append({
            "symbol": symbol,
            "entry_date": position["entry_date"].strftime("%Y-%m-%d"),
            "exit_date": date.strftime("%Y-%m-%d"),
            "entry_price": position["entry_fill"],
            "exit_price": fill,
            "net_pnl": net_pnl,
            "net_return": net_pnl / position["entry_debit"],
            "fees": fee_total,
            "slippage_cost": slippage_total,
            "exit_reason": reason,
        })
        traded_notional += position["shares"] * position["entry_fill"] + notional
        total_fees += charge["total"]
        total_slippage += position["shares"] * (raw_price - fill)

    for date in calendar:
        day_index = calendar_position[date]
        if date not in index_quotes.index:
            raise ValueError(f"Missing NIFTY index price on {date.date()}.")
        day_quotes = quotes_by_date.get(date, {})
        for symbol in holdings:
            if symbol not in day_quotes:
                raise ValueError(f"Missing daily price for held symbol {symbol} on {date.date()}.")

        final_session = date == calendar[-1]
        exits = []
        for symbol, position in holdings.items():
            quote = day_quotes[symbol]
            held = day_index - position["entry_index"]
            no_longer_member = not _is_member(intervals, symbol, date)
            stop_hit = (
                config.stop_loss_pct is not None
                and position["last_close"] <= position["entry_fill"] * (1 - config.stop_loss_pct)
            )
            signal_exit = latest_score.get(symbol, 1.0) < config.exit_threshold
            if final_session:
                reason = "scheduled_final_liquidation"
            elif no_longer_member:
                reason = "membership_exit"
            elif stop_hit:
                reason = "close_stop_next_open"
            elif signal_exit:
                reason = "probability_exit_next_open"
            elif held >= config.holding_sessions:
                reason = "time_exit"
            else:
                continue
            exits.append((symbol, reason))
        for symbol, reason in exits:
            exit_position(symbol, date, float(day_quotes[symbol].open), reason)

        if not final_session:
            candidates = sorted(
                scheduled.get(date, []), key=lambda item: (-item[1], item[0])
            )
            equity_open = cash + sum(
                holdings[symbol]["shares"] * float(day_quotes[symbol].open)
                for symbol in holdings
            )
            for symbol, score in candidates:
                if score < config.entry_threshold or symbol in holdings:
                    continue
                if symbol not in day_quotes:
                    raise ValueError(f"Missing execution price for {symbol} on {date.date()}.")
                if not _is_member(intervals, symbol, date):
                    continue
                if len(holdings) >= config.max_positions:
                    break
                current_exposure = sum(
                    holdings[name]["shares"] * float(day_quotes[name].open)
                    for name in holdings
                ) / max(equity_open, 1e-9)
                weight = min(config.position_size, config.max_exposure - current_exposure)
                if weight <= 0:
                    break
                raw_price = float(day_quotes[symbol].open)
                fill = raw_price * (1 + slippage_bps / 10000)
                target_notional = min(equity_open * weight, cash)
                shares = int(target_notional // fill)
                while shares > 0:
                    notional = shares * fill
                    charge = costs.charge(notional, "buy")
                    debit = notional + charge["total"]
                    if debit <= cash:
                        break
                    shares -= 1
                if shares <= 0:
                    continue
                cash -= debit
                holdings[symbol] = {
                    "shares": shares,
                    "entry_date": date,
                    "entry_index": day_index,
                    "entry_fill": fill,
                    "entry_debit": debit,
                    "buy_fees": charge["total"],
                    "buy_slippage": shares * (fill - raw_price),
                    "last_close": float(day_quotes[symbol].close),
                }
                traded_notional += notional
                total_fees += charge["total"]
                total_slippage += shares * (fill - raw_price)

        equity_close = cash + sum(
            holdings[symbol]["shares"] * float(day_quotes[symbol].close)
            for symbol in holdings
        )
        equity_rows.append({
            "date": date,
            "equity": equity_close,
        })
        for symbol, position in holdings.items():
            position["last_close"] = float(day_quotes[symbol].close)
        for symbol, score in scores_by_date.get(date, ()):
            latest_score[symbol] = score

    equity_curve = pd.DataFrame(equity_rows)
    regimes = classify_nifty_regimes(index_quotes.reset_index())
    equity_curve = equity_curve.merge(regimes, on="date", how="left")
    metrics = _metrics(equity_curve["equity"], trades, traded_notional)
    metrics.update({
        "total_fees": float(total_fees),
        "total_slippage_cost": float(total_slippage),
        "traded_notional": float(traded_notional),
    })
    metrics["regime_metrics"] = {}
    returns = equity_curve["equity"].pct_change()
    for regime, rows in equity_curve.assign(daily_return=returns).groupby("regime"):
        valid = rows["daily_return"].dropna()
        metrics["regime_metrics"][str(regime)] = {
            "sessions": int(len(valid)),
            "mean_daily_return": float(valid.mean()) if len(valid) else None,
            "cumulative_return": (
                float(np.prod(1 + valid.to_numpy()) - 1) if len(valid) else None
            ),
        }
    benchmark_rows = index_quotes.loc[equity_curve.date]
    benchmark_close = benchmark_rows["close"].to_numpy(dtype=float)
    benchmark_open = benchmark_rows["open"].to_numpy(dtype=float)
    nifty_equity = initial_capital * benchmark_close / benchmark_close[0]
    nifty_equity[-1] = initial_capital * benchmark_open[-1] / benchmark_close[0]
    metrics["nifty_price_index_buy_hold"] = _metrics(
        pd.Series(nifty_equity), [], 0
    )
    metrics["nifty_benchmark_note"] = (
        "NIFTY 50 price index, close-to-close then final-open valuation; "
        "not an investable total-return index and excludes fees/dividends."
    )
    metrics["portfolio_valuation_note"] = (
        "Daily close marks; final session is predeclared open liquidation."
    )
    return {
        "metrics": metrics,
        "equity_curve": equity_curve,
        "trades": trades,
        "cost_schedule": asdict(costs),
        "slippage_bps_per_side": float(slippage_bps),
    }


def simulate_portfolio(
    forecasts: pd.DataFrame,
    prices: pd.DataFrame,
    membership: pd.DataFrame,
    config: StrategyConfig,
    costs: CostSchedule = CostSchedule(),
    slippage_bps: float = 10.0,
    initial_capital: float = 1_000_000.0,
    start_date=None,
    end_date=None,
) -> dict:
    validated = validate_calibrated_forecasts(forecasts)
    scores = validated.rename(columns={"probability": "score"})
    first = start_date or scores.signal_date.min()
    last = end_date or validate_prices(prices).date.max()
    scores = scores.loc[
        scores.signal_date.between(pd.Timestamp(first), pd.Timestamp(last), inclusive="left")
    ]
    return _simulate_scores(
        scores, prices, membership, config, costs, slippage_bps,
        initial_capital, first, last,
    )


def classify_nifty_regimes(index_prices: pd.DataFrame) -> pd.DataFrame:
    quotes = validate_prices(index_prices)
    index = quotes.loc[quotes.symbol.eq(INDEX_SYMBOL)].sort_values("date").copy()
    if index.empty:
        raise ValueError("NIFTY 50 index prices are required for regime classification.")
    returns = index["close"].pct_change()
    trailing_return = index["close"] / index["close"].shift(126) - 1
    annualized_volatility = returns.rolling(20, min_periods=20).std() * np.sqrt(252)
    regime = np.select(
        [
            annualized_volatility >= 0.30,
            trailing_return >= 0.10,
            trailing_return <= -0.10,
        ],
        ["high_volatility", "bull", "bear"],
        default="sideways",
    )
    regime = pd.Series(regime, index=index.index, dtype="object").shift(1)
    regime.loc[trailing_return.shift(1).isna() | annualized_volatility.shift(1).isna()] = (
        "insufficient_history"
    )
    return pd.DataFrame({"date": index["date"].to_numpy(), "regime": regime.to_numpy()})


def momentum_signals(
    prices: pd.DataFrame,
    membership: pd.DataFrame,
    lookback_sessions: int = 20,
) -> pd.DataFrame:
    if lookback_sessions < 1:
        raise ValueError("Momentum lookback must be positive.")
    quotes = validate_prices(prices)
    intervals = _membership_intervals(membership)
    rows = []
    for symbol, group in quotes.loc[~quotes.symbol.eq(INDEX_SYMBOL)].groupby("symbol"):
        group = group.sort_values("date")
        momentum = group["close"].pct_change(lookback_sessions)
        for date, value in zip(group["date"], momentum):
            if pd.notna(value) and _is_member(intervals, symbol, date):
                rows.append({
                    "signal_date": date,
                    "symbol": symbol,
                    "score": 1.0 if value > 0 else 0.0,
                })
    return pd.DataFrame(rows, columns=["signal_date", "symbol", "score"])


def simulate_momentum_baseline(
    prices: pd.DataFrame,
    membership: pd.DataFrame,
    start_date,
    end_date,
    costs: CostSchedule = CostSchedule(),
    slippage_bps: float = 10.0,
    initial_capital: float = 1_000_000.0,
    lookback_sessions: int = 20,
    holding_sessions: int = 20,
) -> dict:
    signals = momentum_signals(prices, membership, lookback_sessions)
    config = StrategyConfig(
        entry_threshold=0.5,
        exit_threshold=0.5,
        holding_sessions=holding_sessions,
        position_size=0.10,
        max_positions=10,
    )
    return _simulate_scores(
        signals.loc[signals.signal_date.between(
            pd.Timestamp(start_date), pd.Timestamp(end_date), inclusive="left"
        )],
        prices,
        membership,
        config,
        costs,
        slippage_bps,
        initial_capital,
        start_date,
        end_date,
    )


def _candidate_score(fold_metrics: Sequence[dict]) -> Optional[float]:
    if not fold_metrics:
        return None
    expectancies = [row["net_expectancy"] for row in fold_metrics]
    if any(value is None for value in expectancies):
        return None
    sharpe = [row["sharpe"] for row in fold_metrics if row["sharpe"] is not None]
    if not sharpe:
        return None
    worst_drawdown = max(row["maximum_drawdown"] for row in fold_metrics)
    sharpe_instability = float(np.std(sharpe))
    return float(np.median(sharpe) - 2 * worst_drawdown - 0.5 * sharpe_instability)


def nested_walk_forward(
    forecasts: pd.DataFrame,
    prices: pd.DataFrame,
    membership: pd.DataFrame,
    outer_folds: Sequence[OuterFold],
    candidates: Sequence[StrategyConfig],
    costs: CostSchedule = CostSchedule(),
    slippage_bps: float = 10.0,
    initial_capital: float = 1_000_000.0,
    purge_calendar_days: int = DEFAULT_LABEL_GAP_DAYS,
    minimum_trades: int = 20,
    minimum_positive_fold_share: float = 0.60,
    maximum_inner_drawdown: float = 0.25,
) -> dict:
    validated = validate_calibrated_forecasts(forecasts)
    if not candidates:
        raise ValueError("At least one predeclared strategy candidate is required.")
    if not outer_folds:
        raise ValueError("At least one outer test fold is required.")
    if not 0 <= minimum_positive_fold_share <= 1:
        raise ValueError("minimum_positive_fold_share must be between zero and one.")
    if minimum_trades < 0 or not 0 <= maximum_inner_drawdown <= 1:
        raise ValueError("Trade and drawdown eligibility limits must be non-negative.")
    if purge_calendar_days < DEFAULT_LABEL_GAP_DAYS:
        raise ValueError(
            f"Nested validation purge must be at least {DEFAULT_LABEL_GAP_DAYS} days."
        )
    for candidate in candidates:
        candidate.validate()
    ordered_folds = sorted(
        outer_folds, key=lambda fold: pd.Timestamp(fold.test_start).normalize()
    )
    for previous, current in zip(ordered_folds, ordered_folds[1:]):
        if pd.Timestamp(current.test_start).normalize() < pd.Timestamp(previous.test_end).normalize():
            raise ValueError("Outer test folds cannot overlap.")
    results = []
    for fold in outer_folds:
        test_start = pd.Timestamp(fold.test_start).normalize()
        test_end = pd.Timestamp(fold.test_end).normalize()
        if test_end <= test_start:
            raise ValueError("Outer test end must be after test start.")
        if test_start.year <= CONSUMED_HOLDOUT_YEAR <= test_end.year:
            raise ValueError("Outer folds cannot use the consumed 2026 holdout.")
        inner_windows = [TimeWindow(
            pd.Timestamp(window.start).strftime("%Y-%m-%d"),
            pd.Timestamp(window.end).strftime("%Y-%m-%d"),
        ) for window in fold.inner_windows]
        if not inner_windows:
            raise ValueError("Each outer fold needs inner validation windows.")
        ordered_inner = sorted(
            inner_windows, key=lambda window: pd.Timestamp(window.start)
        )
        for previous, current in zip(ordered_inner, ordered_inner[1:]):
            if pd.Timestamp(current.start) < pd.Timestamp(previous.end):
                raise ValueError("Inner validation windows cannot overlap.")
        for window in inner_windows:
            if pd.Timestamp(window.end) <= pd.Timestamp(window.start):
                raise ValueError("Inner validation end must be after its start.")
            if (
                pd.Timestamp(window.start).year
                <= CONSUMED_HOLDOUT_YEAR
                <= pd.Timestamp(window.end).year
            ):
                raise ValueError("Inner folds cannot use the consumed 2026 holdout.")
            if pd.Timestamp(window.end) + pd.Timedelta(days=purge_calendar_days) >= test_start:
                raise ValueError("Inner validation window is not purged from outer test.")

        candidate_rows = []
        for candidate in candidates:
            inner_results = []
            for window in inner_windows:
                part = validated.loc[
                    validated.signal_date.between(
                        pd.Timestamp(window.start),
                        pd.Timestamp(window.end),
                        inclusive="both",
                    )
                ]
                if part.empty:
                    continue
                result = simulate_portfolio(
                    part,
                    prices,
                    membership,
                    candidate,
                    costs=costs,
                    slippage_bps=slippage_bps,
                    initial_capital=initial_capital,
                    start_date=window.start,
                    end_date=window.end,
                )
                inner_results.append(result["metrics"])
            positive_share = (
                float(np.mean([
                    row["net_expectancy"] is not None and row["net_expectancy"] > 0
                    for row in inner_results
                ]))
                if inner_results else 0.0
            )
            expectancies = [row["net_expectancy"] for row in inner_results]
            median_expectancy = (
                float(np.median(expectancies))
                if expectancies and all(value is not None for value in expectancies)
                else None
            )
            trade_count = sum(row["trades"] for row in inner_results)
            worst_drawdown = max(
                (row["maximum_drawdown"] for row in inner_results),
                default=1.0,
            )
            score = _candidate_score(inner_results)
            eligible = (
                len(inner_results) == len(inner_windows)
                and trade_count >= minimum_trades
                and median_expectancy is not None
                and median_expectancy > 0
                and positive_share >= minimum_positive_fold_share
                and worst_drawdown <= maximum_inner_drawdown
                and score is not None
            )
            candidate_rows.append({
                "config": asdict(candidate),
                "inner_metrics": inner_results,
                "positive_fold_share": positive_share,
                "median_inner_net_expectancy": median_expectancy,
                "total_inner_trades": trade_count,
                "worst_inner_drawdown": worst_drawdown,
                "robust_score": score,
                "eligible": eligible,
            })
        eligible_rows = [row for row in candidate_rows if row["eligible"]]
        selected = max(
            eligible_rows,
            key=lambda row: (
                row["robust_score"],
                -row["worst_inner_drawdown"],
                -row["config"]["position_size"],
                -row["config"]["holding_sessions"],
            ),
            default=None,
        )
        outer_result = None
        if selected is not None:
            test_forecasts = validated.loc[
                validated.signal_date.between(test_start, test_end, inclusive="left")
            ]
            if not test_forecasts.empty:
                outer_result = simulate_portfolio(
                    test_forecasts,
                    prices,
                    membership,
                    StrategyConfig(**selected["config"]),
                    costs=costs,
                    slippage_bps=slippage_bps,
                    initial_capital=initial_capital,
                    start_date=test_start,
                    end_date=test_end,
                )
        results.append({
            "test_start": test_start.strftime("%Y-%m-%d"),
            "test_end": test_end.strftime("%Y-%m-%d"),
            "selected_config": selected["config"] if selected else None,
            "selection_status": "selected" if selected else "no_candidate_passed",
            "candidate_evidence": candidate_rows,
            "outer_metrics": outer_result["metrics"] if outer_result else None,
            "outer_trades": outer_result["trades"] if outer_result else None,
            "outer_equity_curve": (
                outer_result["equity_curve"] if outer_result else None
            ),
        })
    return {
        "folds": results,
        "selection_rule": (
            "Require positive median net expectancy, minimum trade count, "
            "positive expectancy in the configured share of inner folds, "
            "and capped worst-fold drawdown; rank eligible candidates by "
            "median Sharpe minus worst-drawdown and Sharpe-instability penalties."
        ),
        "out_of_sample_claim": False,
    }


def sensitivity_analysis(
    forecasts: pd.DataFrame,
    prices: pd.DataFrame,
    membership: pd.DataFrame,
    config: StrategyConfig,
    start_date,
    end_date,
    cost_multipliers=(1.0, 1.5, 2.0),
    slippage_scenarios_bps=(0.0, 5.0, 10.0, 20.0),
    costs: CostSchedule = CostSchedule(),
) -> list[dict]:
    cost_multipliers = tuple(cost_multipliers)
    slippage_scenarios_bps = tuple(slippage_scenarios_bps)
    if not cost_multipliers or not slippage_scenarios_bps:
        raise ValueError("Sensitivity analysis requires cost and slippage scenarios.")
    if any(not np.isfinite(value) or value < 0 for value in cost_multipliers):
        raise ValueError("Cost multipliers must be finite and non-negative.")
    if any(
        not np.isfinite(value) or value < 0
        for value in slippage_scenarios_bps
    ):
        raise ValueError("Slippage scenarios must be finite and non-negative.")
    rows = []
    for multiplier in cost_multipliers:
        scenario_costs = costs.scaled(float(multiplier))
        for slippage in slippage_scenarios_bps:
            result = simulate_portfolio(
                forecasts,
                prices,
                membership,
                config,
                costs=scenario_costs,
                slippage_bps=float(slippage),
                start_date=start_date,
                end_date=end_date,
            )
            rows.append({
                "cost_multiplier": float(multiplier),
                "slippage_bps_per_side": float(slippage),
                "metrics": result["metrics"],
            })
    return rows


def write_results_separately(results: dict, output_path: str | Path) -> Path:
    path = Path(output_path)
    serialized = json_dumps(results)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(serialized)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Refusing to overwrite existing research results: {path}"
        ) from exc
    return path


def json_dumps(value) -> str:
    return json.dumps(_json_safe(value), indent=2, allow_nan=False)


def _json_safe(value):
    if isinstance(value, pd.DataFrame):
        return [_json_safe(row) for row in value.to_dict(orient="records")]
    if isinstance(value, pd.Series):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (pd.Timestamp, datetime, date_type)):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported research result type: {type(value).__name__}")
