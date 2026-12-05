import numpy as np
import pandas as pd

from fractaledge.features import technical_indicators as ta


def test_technical_indicators_return_expected_shapes_and_columns():
    close = pd.Series(np.linspace(100, 140, 80))
    high = close + 2
    low = close - 2

    assert ta.sma(close, 10).notna().sum() == 71
    assert ta.rsi(close).iloc[-1] == 100
    assert ta.macd(close).columns.tolist() == [
        "MACD_12_26_9", "MACDh_12_26_9", "MACDs_12_26_9"
    ]
    assert ta.bbands(close).shape == (80, 5)
    assert ta.atr(high, low, close).notna().any()
    assert ta.adx(high, low, close).columns[0] == "ADX_14"
    assert ta.cci(high, low, close).notna().any()
    assert ta.stoch(high, low, close).columns.tolist() == [
        "STOCHk_14_3_3", "STOCHd_14_3_3"
    ]
