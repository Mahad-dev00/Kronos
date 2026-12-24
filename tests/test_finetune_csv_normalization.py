"""Regression tests for custom-CSV fine-tuning data preparation."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "finetune_csv"))
from finetune_base_model import CustomKlineDataset


FEATURES = ["open", "high", "low", "close", "volume", "amount"]
TIME_FEATURES = ["minute", "hour", "weekday", "day", "month"]


def _dataset(values):
    dataset = CustomKlineDataset.__new__(CustomKlineDataset)
    dataset.data_type = "val"
    dataset.lookback_window = 3
    dataset.window = 5
    dataset.clip = 100.0
    dataset.feature_list = FEATURES
    dataset.time_feature_list = TIME_FEATURES
    frame = pd.DataFrame(values, columns=FEATURES)
    for column in TIME_FEATURES:
        frame[column] = 0.0
    dataset.data = frame
    return dataset


def test_future_target_values_do_not_change_historical_normalization():
    values = np.array(
        [
            [10, 11, 9, 10, 100, 1000],
            [12, 13, 11, 12, 120, 1200],
            [14, 15, 13, 14, 140, 1400],
            [16, 17, 15, 16, 160, 1600],
            [18, 19, 17, 18, 180, 1800],
        ],
        dtype=np.float32,
    )
    changed_future = values.copy()
    changed_future[3:] *= 1000

    original_x, _ = _dataset(values)[0]
    changed_x, _ = _dataset(changed_future)[0]

    np.testing.assert_allclose(original_x[:3].numpy(), changed_x[:3].numpy())


def test_dataset_with_exactly_one_complete_window_is_valid():
    values = np.arange(5 * len(FEATURES), dtype=np.float32).reshape(5, len(FEATURES))
    x, stamps = _dataset(values)[0]

    assert tuple(x.shape) == (5, len(FEATURES))
    assert tuple(stamps.shape) == (5, len(TIME_FEATURES))
