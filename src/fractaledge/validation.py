"""Helpers for leakage-safe chronological validation."""


def purged_train_stop(test_start: int, label_horizon: int) -> int:
    if test_start < 0:
        raise ValueError("test_start must be non-negative")
    if label_horizon < 0:
        raise ValueError("label_horizon must be non-negative")
    return max(0, test_start - label_horizon)
