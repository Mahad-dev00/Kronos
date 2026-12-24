import numpy as np
import pytest

from examples.zero_shot_walkforward_demo import metric_row


def test_metric_row_uses_each_origin_for_direction_accuracy():
    actual = np.array([110.0, 90.0, 105.0, 95.0])
    predicted = np.array([112.0, 95.0, 104.0, 96.0])
    persistence = np.array([100.0, 100.0, 100.0, 100.0])
    origins = np.array([100.0, 100.0, 100.0, 100.0])

    result = metric_row(actual, predicted, persistence, origins)

    assert result["mae"] == pytest.approx(1.75)
    assert result["directional_accuracy_pct"] == pytest.approx(100.0)
    assert result["persistence_mae"] == pytest.approx(5.0)


def test_metric_row_rejects_misaligned_origin_prices():
    with pytest.raises(ValueError, match="one value per actual"):
        metric_row(np.array([101.0, 99.0]), np.array([102.0, 98.0]),
                   np.array([100.0, 100.0]), np.array([100.0]))
