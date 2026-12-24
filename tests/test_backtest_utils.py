import numpy as np
import pytest

from finetune.backtest_utils import compound_returns, forecast_close_returns


def test_forecast_returns_restore_each_instrument_price_scale():
    # Two assets have different price levels and standard deviations. The helper
    # should return percentage moves, not incomparable normalized/raw deltas.
    predictions = np.zeros((2, 2, 6), dtype=np.float64)
    predictions[0, :, 3] = [1.0, 2.0]
    predictions[1, :, 3] = [1.0, 2.0]

    returns = forecast_close_returns(
        predictions,
        close_means=np.array([100.0, 1000.0]),
        close_stds=np.array([10.0, 100.0]),
        last_closes=np.array([100.0, 1000.0]),
    )

    np.testing.assert_allclose(returns[0], returns[1], rtol=1e-6)
    np.testing.assert_allclose(returns[:, 0], [0.100001, 0.100001], rtol=1e-5)


def test_compound_returns_multiply_period_growth():
    result = compound_returns([0.10, -0.10])
    assert result[-1] == pytest.approx(-0.01)


def test_compound_returns_reject_loss_below_total_capital():
    with pytest.raises(ValueError, match="below -100%"):
        compound_returns([0.1, -1.01])


def test_forecast_returns_reject_zero_last_close():
    predictions = np.zeros((1, 2, 6))
    with pytest.raises(ValueError, match="non-zero"):
        forecast_close_returns(predictions, [1.0], [1.0], [0.0])
