"""Pandas implementations of the technical indicators used by FractalEdge."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(close: pd.Series, length: int) -> pd.Series:
    """Simple moving average."""
    return close.rolling(length, min_periods=length).mean()


def rsi(close: pd.Series, length: int = 14) -> pd.Series:
    """Relative Strength Index using Wilder's moving average."""
    change = close.diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    relative_strength = avg_gain / avg_loss.replace(0, np.nan)
    result = 100 - 100 / (1 + relative_strength)
    result = result.mask((avg_loss == 0) & (avg_gain > 0), 100)
    return result.rename(f"RSI_{length}")


def macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """MACD line, histogram, and signal line in pandas-ta column order."""
    fast_ema = close.ewm(span=fast, min_periods=fast, adjust=False).mean()
    slow_ema = close.ewm(span=slow, min_periods=slow, adjust=False).mean()
    line = fast_ema - slow_ema
    signal_line = line.ewm(span=signal, min_periods=signal, adjust=False).mean()
    histogram = line - signal_line
    suffix = f"{fast}_{slow}_{signal}"
    return pd.concat(
        [
            line.rename(f"MACD_{suffix}"),
            histogram.rename(f"MACDh_{suffix}"),
            signal_line.rename(f"MACDs_{suffix}"),
        ],
        axis=1,
    )


def bbands(
    close: pd.Series,
    length: int = 20,
    std: float = 2.0,
) -> pd.DataFrame:
    """Bollinger lower, middle, upper, bandwidth, and percent-B columns."""
    middle = sma(close, length)
    deviation = close.rolling(length, min_periods=length).std(ddof=0)
    lower = middle - std * deviation
    upper = middle + std * deviation
    band_range = upper - lower
    suffix = f"{length}_{std}"
    return pd.concat(
        [
            lower.rename(f"BBL_{suffix}"),
            middle.rename(f"BBM_{suffix}"),
            upper.rename(f"BBU_{suffix}"),
            ((upper - lower) / middle * 100).rename(f"BBB_{suffix}"),
            ((close - lower) / band_range.replace(0, np.nan)).rename(f"BBP_{suffix}"),
        ],
        axis=1,
    )


def _true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    previous_close = close.shift(1)
    return pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()],
        axis=1,
    ).max(axis=1)


def atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    length: int = 14,
) -> pd.Series:
    """Average True Range smoothed with Wilder's moving average."""
    result = _true_range(high, low, close).ewm(
        alpha=1 / length, min_periods=length, adjust=False
    ).mean()
    return result.rename(f"ATRr_{length}")


def adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    length: int = 14,
) -> pd.DataFrame:
    """Average Directional Index and directional movement indicators."""
    up_move = high.diff()
    down_move = -low.diff()
    positive_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    negative_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    true_range = _true_range(high, low, close).ewm(
        alpha=1 / length, min_periods=length, adjust=False
    ).mean()
    positive_di = 100 * positive_dm.ewm(
        alpha=1 / length, min_periods=length, adjust=False
    ).mean() / true_range
    negative_di = 100 * negative_dm.ewm(
        alpha=1 / length, min_periods=length, adjust=False
    ).mean() / true_range
    denominator = (positive_di + negative_di).replace(0, np.nan)
    dx = 100 * (positive_di - negative_di).abs() / denominator
    adx_line = dx.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    suffix = f"{length}"
    return pd.concat(
        [
            adx_line.rename(f"ADX_{suffix}"),
            positive_di.rename(f"DMP_{suffix}"),
            negative_di.rename(f"DMN_{suffix}"),
        ],
        axis=1,
    )


def cci(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    length: int = 20,
    c: float = 0.015,
) -> pd.Series:
    """Commodity Channel Index."""
    typical = (high + low + close) / 3
    average = typical.rolling(length, min_periods=length).mean()
    mean_deviation = typical.rolling(length, min_periods=length).apply(
        lambda values: np.mean(np.abs(values - values.mean())), raw=True
    )
    result = (typical - average) / (c * mean_deviation.replace(0, np.nan))
    return result.rename(f"CCI_{length}_{c}")


def stoch(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k: int = 14,
    d: int = 3,
    smooth_k: int = 3,
) -> pd.DataFrame:
    """Stochastic oscillator with smoothed %K and %D."""
    lowest = low.rolling(k, min_periods=k).min()
    highest = high.rolling(k, min_periods=k).max()
    raw_k = 100 * (close - lowest) / (highest - lowest).replace(0, np.nan)
    smooth = raw_k.rolling(smooth_k, min_periods=smooth_k).mean()
    signal = smooth.rolling(d, min_periods=d).mean()
    suffix = f"{k}_{d}_{smooth_k}"
    return pd.concat(
        [
            smooth.rename(f"STOCHk_{suffix}"),
            signal.rename(f"STOCHd_{suffix}"),
        ],
        axis=1,
    )
