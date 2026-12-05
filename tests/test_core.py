import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "research"))
import numpy as np, pandas as pd
from fractal import hurst
from features import stock_features, BASE, HURST

def test_noise_is_half_and_persistence_orders():
    g = np.random.default_rng(0)
    def mean_h(phi):
        vals = []
        for _ in range(200):
            e = g.standard_normal(356); x = np.empty(356); x[0] = e[0]
            for i in range(1, 356): x[i] = phi * x[i-1] + e[i]
            vals.append(hurst(x[100:]))
        return np.mean(vals)
    lo, mid, hi = mean_h(-0.4), mean_h(0.0), mean_h(0.4)
    assert abs(mid - 0.5) < 0.03
    assert lo < mid < hi

def test_no_lookahead():
    g = np.random.default_rng(1); n = 600
    c = 100 * np.exp(np.cumsum(g.normal(0, .01, n)))
    df = pd.DataFrame({"Open": c, "High": c*(1+g.random(n)/100), "Low": c*(1-g.random(n)/100),
                       "Close": c, "Volume": g.integers(1000, 9000, n)}, index=pd.bdate_range("2020-01-01", periods=n))
    full, cut = stock_features(df), stock_features(df.iloc[:450])
    cols = [c for c in BASE + HURST if c in full]
    pd.testing.assert_frame_equal(full[cols].iloc[:450], cut[cols])
