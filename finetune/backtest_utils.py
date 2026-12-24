"""Small, dependency-light helpers for reliable Kronos backtest calculations."""

import numpy as np


def forecast_close_returns(predictions, close_means, close_stds, last_closes, close_index=3):
    """Convert normalized close forecasts into per-instrument percentage returns."""
    predictions = np.asarray(predictions, dtype=np.float64)
    means = np.asarray(close_means, dtype=np.float64)
    stds = np.asarray(close_stds, dtype=np.float64)
    last = np.asarray(last_closes, dtype=np.float64)

    if predictions.ndim != 3:
        raise ValueError("predictions must have shape (batch, horizon, features)")
    batch_size = predictions.shape[0]
    if means.shape != (batch_size,) or stds.shape != (batch_size,) or last.shape != (batch_size,):
        raise ValueError("close scaling metadata must have one value per prediction")
    if not np.all(np.isfinite(predictions)) or not np.all(np.isfinite(means)):
        raise ValueError("predictions and close means must be finite")
    if not np.all(np.isfinite(stds)) or not np.all(np.isfinite(last)):
        raise ValueError("close standard deviations and last closes must be finite")
    if np.any(stds < 0):
        raise ValueError("close standard deviations cannot be negative")
    if np.any(np.abs(last) <= 1e-12):
        raise ValueError("last close must be non-zero")

    raw_close = predictions[:, :, close_index] * (stds[:, None] + 1e-5) + means[:, None]
    return (raw_close - last[:, None]) / np.abs(last[:, None])


def compound_returns(periodic_returns):
    """Convert a sequence of simple periodic returns into cumulative returns."""
    values = np.asarray(periodic_returns, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("periodic returns must be finite")
    if np.any(values < -1.0):
        raise ValueError("periodic returns cannot be below -100%")
    return np.cumprod(1.0 + values) - 1.0
