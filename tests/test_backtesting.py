import numpy as np
import pandas as pd

from strategy import backtest_strategy


def test_signal_is_not_used_at_same_closing_bar():
    index = pd.date_range("2024-01-01", periods=4, freq="D")
    frame = pd.DataFrame({
        "Close": [100.0, 100.0, 100.0, 100.0],
        "ATR_14": [1.0, 1.0, 1.0, 1.0],
        "ADX_14": [20.0, 20.0, 20.0, 20.0],
    }, index=index)
    # A final-session BUY can only execute after this test frame ends.
    signals = np.array([0, 0, 0, 1])
    result = backtest_strategy(
        frame, signals, initial_capital=1000, use_realistic_costs=False,
        fee=0.0, stop_loss_pct=0.5, take_profit_pct=1.0,
        slippage_pct=0.0,
    )
    assert result["trades"] == 0
