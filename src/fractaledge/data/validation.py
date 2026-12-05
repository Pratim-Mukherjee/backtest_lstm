"""OHLCV validation and cleaning."""

from __future__ import annotations

import pandas as pd


def validate_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and validate a daily OHLCV frame; raises on structural problems."""
    required = {"Open", "High", "Low", "Close", "Volume"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing OHLCV columns: {sorted(missing)}")

    out = df.copy()
    out.index = pd.to_datetime(out.index, utc=True).tz_convert(None)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.replace([float("inf"), float("-inf")], pd.NA).dropna(
        subset=["Open", "High", "Low", "Close"]
    )

    numeric = ["Open", "High", "Low", "Close", "Volume"]
    out[numeric] = out[numeric].apply(pd.to_numeric, errors="coerce")
    if (out["Close"] <= 0).any() or (out[numeric[:-1]] <= 0).any().any():
        raise ValueError("OHLC prices must be positive")
    if (out["High"] < out[["Open", "Close", "Low"]].max(axis=1)).any():
        raise ValueError("High is lower than another OHLC value")
    if (out["Low"] > out[["Open", "Close", "High"]].min(axis=1)).any():
        raise ValueError("Low is higher than another OHLC value")
    if (out["Volume"] < 0).any():
        raise ValueError("Volume cannot be negative")
    return out
