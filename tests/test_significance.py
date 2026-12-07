import sys
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parents[1] / "research"))

from significance import _build_auc_quarter_tables, _weighted_auc, check


def test_weighted_auc_matches_sklearn_with_ties_and_repeated_quarters():
    labels = np.array([0, 1, 0, 1, 1, 0])
    probability = np.array([0.2, 0.2, 0.5, 0.8, 0.8, 0.5])
    quarters = np.array([0, 0, 1, 1, 2, 2])
    multiplicity = np.array([2, 0, 1])
    tables = _build_auc_quarter_tables(labels, probability, quarters, 3)

    actual = _weighted_auc(tables, multiplicity)
    expected = roc_auc_score(
        labels,
        probability,
        sample_weight=multiplicity[quarters],
    )

    assert np.isclose(actual, expected)


def test_paired_quarter_bootstrap_is_deterministic_and_excludes_later_years():
    rows = []
    for year in (2024, 2025, 2026):
        for month in (1, 4, 7, 10):
            for label, probability in ((0, 0.2), (1, 0.8)):
                rows.append({
                    "date": pd.Timestamp(year, month, 1),
                    "target": "up20",
                    "y": label,
                    "logistic|with_h": probability,
                    "logistic|without_h": probability,
                })
    predictions = pd.DataFrame(rows)

    comparisons = [(
        "logistic|with_h-vs-no-H",
        "logistic|with_h",
        "logistic|without_h",
    )]
    first = check(predictions, n_boot=50, max_year=2025, comparisons=comparisons)
    second = check(predictions, n_boot=50, max_year=2025, comparisons=comparisons)

    result = first["up20|logistic|with_h-vs-no-H"]
    assert first == second
    assert result["years"] == 2
    assert result["last_test_year"] == 2025
    assert result["auc_gain"] == 0
    assert result["ci95"] == [0, 0]
