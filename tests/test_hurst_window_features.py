import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "research"))

from features import stock_features


def test_additional_hurst_windows_use_only_observations_available_at_date():
    rng = np.random.default_rng(42)
    count = 330
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, count)))
    frame = pd.DataFrame(
        {
            "Open": close,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": rng.integers(1000, 10000, count),
        },
        index=pd.bdate_range("2020-01-01", periods=count),
    )
    changed = frame.copy()
    changed.loc[changed.index[281]:, "Close"] *= 1.1

    original_features = stock_features(frame, additional_hurst_windows=(50, 100))
    changed_features = stock_features(changed, additional_hurst_windows=(50, 100))
    point_in_time = frame.index[280]
    columns = ["h50", "h100", "h50_change", "h100_vol", "h100_trend"]

    np.testing.assert_allclose(
        original_features.loc[point_in_time, columns],
        changed_features.loc[point_in_time, columns],
    )
    assert original_features.loc[frame.index[-1], columns].notna().all()
