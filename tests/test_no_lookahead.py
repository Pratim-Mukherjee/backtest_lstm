import numpy as np
import pandas as pd

from fractaledge.features.hurst import rolling_hurst


def test_future_observation_does_not_change_past_hurst():
    rng = np.random.default_rng(42)
    base = pd.Series(rng.normal(size=400))
    modified = base.copy()
    modified.iloc[-1] = 1000.0

    first = rolling_hurst(base, window=128, sub_windows=(8, 16, 32, 64))
    second = rolling_hurst(modified, window=128, sub_windows=(8, 16, 32, 64))
    assert np.allclose(first.iloc[:398].to_numpy(), second.iloc[:398].to_numpy(),
                       equal_nan=True)
