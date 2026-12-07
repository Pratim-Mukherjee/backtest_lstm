import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "research"))

from experiment import expected_calibration_error, summarise
from train import _assert_no_label_overlap


def test_walkforward_metrics_report_rows_and_distinct_dates():
    predictions = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2020-01-02", "2020-01-02", "2020-01-03", "2020-01-03"]
            ),
            "target": ["up5"] * 4,
            "y": [0, 1, 1, 0],
            "base": [0.5] * 4,
            "logistic|without_h": [0.2, 0.8, 0.7, 0.4],
            "logistic|with_h": [0.2, 0.8, 0.7, 0.4],
        }
    )

    result = summarise(predictions, ["logistic"])["up5"]
    model_result = result["logistic|with_h"]

    assert result["n"] == 4
    assert result["n_trading_days"] == 2
    assert result["base_rate"] == 0.5
    assert result["observed_rate"] == 0.5
    assert model_result["n_trading_days"] == 2
    assert np.isfinite(model_result["brier"])
    assert model_result["date_start"] == "2020-01-02"
    assert model_result["date_end"] == "2020-01-03"


def test_training_labels_must_end_before_the_next_split():
    frame = pd.DataFrame(
        {
            "symbol": ["TEST"] * 30,
            "date": pd.bdate_range("2020-01-01", periods=30),
        }
    )
    train = pd.Series([i < 3 for i in range(len(frame))])
    calibration = pd.Series([15 <= i < 18 for i in range(len(frame))])
    holdout = pd.Series([25 <= i < 28 for i in range(len(frame))])

    _assert_no_label_overlap(frame, "up5", train, calibration, holdout)

    overlapping_calibration = pd.Series([5 <= i < 8 for i in range(len(frame))])
    with pytest.raises(RuntimeError, match="training labels overlap the calibration"):
        _assert_no_label_overlap(
            frame, "up5", train, overlapping_calibration, holdout
        )


def test_expected_calibration_error_is_zero_for_balanced_half_probabilities():
    assert expected_calibration_error([0, 1], [0.5, 0.5]) == 0
