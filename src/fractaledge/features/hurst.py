"""Rescaled Range (R/S) Hurst exponent estimation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def rescaled_range(values: np.ndarray | pd.Series) -> float:
    """Return R/S for one contiguous sample window."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return float("nan")

    deviations = x - x.mean()
    cumulative = np.cumsum(deviations)
    range_value = float(np.ptp(cumulative))
    std = float(np.std(x, ddof=1))
    if std <= np.finfo(float).eps or range_value <= np.finfo(float).eps:
        return float("nan")
    return range_value / std


def hurst_exponent(
    values: np.ndarray | pd.Series,
    sub_windows: tuple[int, ...] | list[int] | None = None,
) -> dict[str, float]:
    """Estimate H by log(R/S) versus log(window size).

    The estimator does not clip results to [0, 1].  Invalid estimates are
    reported as NaN rather than presented as valid Hurst exponents.
    """
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 8:
        return {"H": float("nan"), "intercept": float("nan"), "r_squared": float("nan")}

    if sub_windows is None:
        sub_windows = tuple(sorted({
            n for n in (8, 16, 32, 64, 128)
            if n * 2 <= x.size
        }))
    valid_lengths: list[int] = []
    valid_rs: list[float] = []
    for n in sub_windows:
        if n < 2 or n > x.size:
            continue
        estimates = []
        for start in range(0, x.size - n + 1, n):
            rs = rescaled_range(x[start:start + n])
            if np.isfinite(rs) and rs > 0:
                estimates.append(rs)
        remainder = x.size % n
        if remainder >= 2:
            rs = rescaled_range(x[-remainder:])
            if np.isfinite(rs) and rs > 0:
                estimates.append(rs)
        if estimates:
            valid_lengths.append(n)
            valid_rs.append(float(np.median(estimates)))

    if len(valid_lengths) < 2:
        return {"H": float("nan"), "intercept": float("nan"), "r_squared": float("nan")}

    log_n = np.log(valid_lengths)
    log_rs = np.log(valid_rs)
    slope, intercept = np.polyfit(log_n, log_rs, 1)
    fitted = intercept + slope * log_n
    ss_res = float(np.sum((log_rs - fitted) ** 2))
    ss_tot = float(np.sum((log_rs - log_rs.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"H": float(slope), "intercept": float(intercept), "r_squared": float(r_squared)}


def rolling_hurst(
    values: np.ndarray | pd.Series,
    window: int = 252,
    sub_windows: tuple[int, ...] | list[int] | None = None,
) -> pd.Series:
    """Causal rolling Hurst estimate; only observations through time t are used."""
    series = pd.Series(values, copy=True) if not isinstance(values, pd.Series) else values
    if window < 8:
        raise ValueError("window must be at least 8")
    result = pd.Series(index=series.index, dtype=float, name="hurst")
    for i in range(window - 1, len(series)):
        past = series.iloc[i - window + 1:i + 1].dropna()
        if len(past) >= window:
            result.iloc[i] = hurst_exponent(past.to_numpy(), sub_windows)["H"]
    return result
