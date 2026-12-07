import pytest

from fractaledge.validation import purged_train_stop


def test_purged_train_stop_keeps_training_labels_before_test_start():
    test_start = 100
    horizon = 5

    train_stop = purged_train_stop(test_start, horizon)

    assert train_stop == 95
    assert train_stop - 1 + horizon < test_start


@pytest.mark.parametrize(
    ("test_start", "horizon"),
    [(-1, 5), (10, -1)],
)
def test_purged_train_stop_rejects_negative_inputs(test_start, horizon):
    with pytest.raises(ValueError):
        purged_train_stop(test_start, horizon)
