"""Regression tests for deterministic Qlib sliding-window indexing."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "finetune"))
from dataset import QlibDataset


def _dataset():
    dataset = QlibDataset.__new__(QlibDataset)
    dataset.n_samples = 2
    dataset.sampled_indices = [("TEST", 0), ("TEST", 1)]
    dataset.window = 4
    dataset.feature_list = ["open", "close"]
    dataset.time_feature_list = ["minute", "hour", "weekday", "day", "month"]
    dataset.config = SimpleNamespace(lookback_window=2, clip=10.0)
    frame = pd.DataFrame(
        {
            "open": [10.0, 12.0, 14.0, 16.0, 20.0],
            "close": [20.0, 22.0, 24.0, 26.0, 38.0],
            "minute": [0, 1, 2, 3, 4],
            "hour": [1, 1, 1, 1, 1],
            "weekday": [0, 0, 0, 0, 0],
            "day": [1, 1, 1, 1, 1],
            "month": [1, 1, 1, 1, 1],
        }
    )
    dataset.data = {"TEST": frame}
    return dataset


def test_dataset_index_selects_the_corresponding_window():
    dataset = _dataset()

    first, _ = dataset[0]
    second, _ = dataset[1]

    assert not np.array_equal(first.numpy(), second.numpy())


def test_dataset_index_is_repeatable():
    dataset = _dataset()

    first_a, stamps_a = dataset[0]
    first_b, stamps_b = dataset[0]

    np.testing.assert_array_equal(first_a.numpy(), first_b.numpy())
    np.testing.assert_array_equal(stamps_a.numpy(), stamps_b.numpy())


def test_dataset_rejects_out_of_range_indices():
    dataset = _dataset()

    with pytest.raises(IndexError):
        dataset[2]
