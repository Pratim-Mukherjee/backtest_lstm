import pandas as pd

from fractaledge.features.fractals import confirmed_williams_fractals


def test_williams_fractal_is_confirmed_at_t_plus_two():
    low = pd.Series([10, 9, 8, 9, 10, 11], dtype=float)
    high = pd.Series([12, 13, 14, 13, 12, 11], dtype=float)
    bull, bear = confirmed_williams_fractals(high, low)

    # Centre is index 2, confirmed at index 4.
    assert bull.iloc[4] == 1
    assert bull.iloc[2] == 0
    assert bear.iloc[4] == 1
