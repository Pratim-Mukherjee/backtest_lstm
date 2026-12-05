"""Rescaled-range (R/S) analysis and Hurst exponent, with the Anis-Lloyd small-sample correction.

H = 0.5 + slope(observed log R/S) - slope(expected log R/S of independent noise).
Only returns up to and including day t are used for H at day t.
"""
import numpy as np
from math import lgamma

SIZES = (8, 16, 32, 64, 128)

def expected_rs(n):
    r = np.arange(1, n)
    s = np.sqrt((n - r) / r).sum()
    c = np.exp(lgamma((n - 1) / 2) - lgamma(n / 2)) / np.sqrt(np.pi)
    return c * s

def mean_rs(x, n):
    """Average R/S over non-overlapping chunks of length n, aligned to the newest value."""
    k = len(x) // n
    c = x[len(x) - k * n:].reshape(k, n)
    sd = c.std(axis=1)
    z = np.cumsum(c - c.mean(axis=1, keepdims=True), axis=1)
    rng = z.max(axis=1) - z.min(axis=1)
    ok = sd > 1e-12
    return (rng[ok] / sd[ok]).mean() if ok.any() else np.nan

def hurst(x):
    sizes = [n for n in SIZES if n <= len(x) // 2]
    lx = np.log(sizes)
    obs = np.log([mean_rs(x, n) for n in sizes])
    exp = np.log([expected_rs(n) for n in sizes])
    lx = lx - lx.mean()
    return float(0.5 + (lx @ (obs - exp)) / (lx @ lx))

def rolling_hurst(x, window):
    out = np.full(len(x), np.nan)
    for t in range(window - 1, len(x)):
        w = x[t - window + 1: t + 1]
        if not np.isnan(w).any():
            out[t] = hurst(w)
    return out
