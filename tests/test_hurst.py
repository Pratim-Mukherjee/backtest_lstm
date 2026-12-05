import numpy as np
import pandas as pd

from fractaledge.features.hurst import hurst_exponent, rescaled_range, rolling_hurst


def test_rescaled_range_constant_is_invalid():
    assert np.isnan(rescaled_range(np.ones(32)))


def test_rescaled_range_positive_for_noise():
    rng = np.random.default_rng(42)
    rs = rescaled_range(rng.normal(size=256))
    assert np.isfinite(rs)
    assert rs > 0


def test_white_noise_hurst_near_half():
    rng = np.random.default_rng(7)
    estimate = hurst_exponent(rng.normal(size=4096),
                              sub_windows=(8, 16, 32, 64, 128, 256, 512))["H"]
    assert np.isfinite(estimate)
    assert 0.35 < estimate < 0.75


def test_persistent_process_tends_above_half():
    rng = np.random.default_rng(11)
    noise = rng.normal(size=4096)
    persistent = np.convolve(noise, np.ones(8) / 8, mode="same")
    estimate = hurst_exponent(persistent,
                              sub_windows=(8, 16, 32, 64, 128, 256, 512))["H"]
    assert np.isfinite(estimate)
    assert estimate > 0.45


def test_rolling_hurst_is_causal():
    rng = np.random.default_rng(3)
    series = pd.Series(rng.normal(size=500))
    result = rolling_hurst(series, window=128, sub_windows=(8, 16, 32, 64))
    assert result.iloc[:127].isna().all()
    assert np.isfinite(result.iloc[127])
