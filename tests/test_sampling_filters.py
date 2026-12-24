"""Regression tests for Kronos token sampling filters."""

import torch

from model.kronos import sample_from_logits, top_k_top_p_filtering


def test_top_p_filter_accepts_omitted_top_k():
    logits = torch.tensor([[5.0, 4.0, 3.0, 2.0]])

    sampled = sample_from_logits(
        logits.clone(), temperature=1.0, top_k=None, top_p=0.8, sample_logits=False
    )

    assert sampled.shape == (1, 1)
    assert sampled.item() == 0


def test_top_k_and_top_p_are_both_applied():
    logits = torch.tensor([[10.0, 9.0, 8.0, 7.0]])

    filtered = top_k_top_p_filtering(logits, top_k=3, top_p=0.7)

    assert torch.isfinite(filtered).sum().item() == 2
    assert torch.isneginf(filtered[0, 2])
    assert torch.isneginf(filtered[0, 3])


def test_sampling_rejects_non_positive_temperature():
    logits = torch.tensor([[1.0, 0.0]])

    try:
        sample_from_logits(logits, temperature=0)
    except ValueError as exc:
        assert "temperature" in str(exc)
    else:
        raise AssertionError("Expected ValueError for zero temperature")
