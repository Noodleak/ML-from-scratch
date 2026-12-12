import numpy as np

from ml_from_scratch.utils.metrics import mean_squared_error


def test_perfect_prediction_gives_zero():
    y = np.array([1.0, 2.0, 3.0])
    assert mean_squared_error(y, y) == 0.0


def test_known_value():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([2.0, 2.0, 4.0])
    # errors: -1, 0, -1 -> squared: 1, 0, 1 -> mean: 2/3
    assert abs(mean_squared_error(y_true, y_pred) - 2 / 3) < 1e-9