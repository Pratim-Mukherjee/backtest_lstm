"""Williams fractal detection with explicit confirmation timing."""

import pandas as pd


def confirmed_williams_fractals(
    high: pd.Series,
    low: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Return bull/bear fractal flags available at each date.

    A five-candle pattern centred at t is confirmed by the close of t+2.
    Therefore the original bull/bear signal is shifted two bars forward.
    """
    bull = pd.Series(0, index=high.index, dtype="int8")
    bear = pd.Series(0, index=high.index, dtype="int8")

    for i in range(2, len(high) - 2):
        if (low.iloc[i] < low.iloc[i - 2] and
                low.iloc[i] < low.iloc[i - 1] and
                low.iloc[i] < low.iloc[i + 1] and
                low.iloc[i] < low.iloc[i + 2]):
            bull.iloc[i + 2] = 1
        if (high.iloc[i] > high.iloc[i - 2] and
                high.iloc[i] > high.iloc[i - 1] and
                high.iloc[i] > high.iloc[i + 1] and
                high.iloc[i] > high.iloc[i + 2]):
            bear.iloc[i + 2] = 1
    return bull, bear
