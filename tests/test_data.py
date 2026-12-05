import pandas as pd
import pytest

from fractaledge.data.validation import validate_ohlcv


def sample_frame():
    return pd.DataFrame({
        "Open": [100, 101],
        "High": [105, 106],
        "Low": [99, 100],
        "Close": [104, 105],
        "Volume": [1000, 1100],
    }, index=pd.to_datetime(["2024-01-02", "2024-01-03"]))


def test_validation_removes_duplicate_dates_and_sorts():
    frame = pd.concat([sample_frame(), sample_frame().iloc[[1]]])
    cleaned = validate_ohlcv(frame)
    assert not cleaned.index.duplicated().any()
    assert len(cleaned) == 2


def test_validation_rejects_inconsistent_high():
    frame = sample_frame()
    frame.loc[:, "High"] = 90
    with pytest.raises(ValueError, match="High"):
        validate_ohlcv(frame)
