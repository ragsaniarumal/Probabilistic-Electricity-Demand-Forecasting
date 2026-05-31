import numpy as np
from src.metrics import interval_metrics, point_metrics


def test_point_metrics_zero_for_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0])
    result = point_metrics(y, y)
    assert result['mae'] == 0.0
    assert result['rmse'] == 0.0


def test_interval_coverage():
    y = np.array([10.0, 20.0, 30.0])
    result = interval_metrics(y, y - 2, y, y + 2)
    assert result['coverage'] == 1.0
    assert result['mean_interval_width'] == 4.0
