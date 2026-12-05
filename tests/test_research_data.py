import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "research"))
from data import clean


def test_research_market_data_is_cleaned_and_validated():
    csv = (
        "Date,Open,High,Low,Close,Volume\n"
        "2024-01-03,101,106,100,105,1200\n"
        "2024-01-02,100,104,99,103,1100\n"
        "2024-01-03,101,106,100,105,1200\n"
    )
    frame = clean(csv)
    assert frame.index.is_monotonic_increasing
    assert not frame.index.duplicated().any()
    assert len(frame) == 2


def test_research_market_data_discards_prefix_through_last_bad_candle(capsys):
    csv = (
        "Date,Open,High,Low,Close,Volume\n"
        "2024-01-01,100,102,99,101,1000\n"
        "2024-01-02,101,98,100,105,1200\n"
        "2024-01-03,105,108,104,107,1300\n"
        "2024-01-04,107,109,106,108,1400\n"
    )
    frame = clean(csv)

    assert frame.index.tolist() == [pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-04")]
    assert "discarding 2 rows through 2024-01-02" in capsys.readouterr().err


def test_research_market_data_rejects_bad_final_candle():
    csv = (
        "Date,Open,High,Low,Close,Volume\n"
        "2024-01-01,100,102,99,101,1000\n"
        "2024-01-02,101,98,100,105,1200\n"
    )
    with pytest.raises(ValueError, match="Invalid OHLC"):
        clean(csv)
