"""Tests for the BaseSignalForecaster contract."""

import torch

from .mocks import _TinyForecaster


def test_forecaster_forward_with_future():
    model = _TinyForecaster(pred_len=10)
    past = torch.randn(2, 1, 200)
    future = torch.randn(2, 1, 10)
    out = model(past, future=future)
    assert out["loss"] is not None
    assert out["predictions"].shape == (2, 1, 10)


def test_forecaster_forward_without_future():
    model = _TinyForecaster(pred_len=10)
    out = model(torch.randn(2, 1, 200))
    assert out["loss"] is None
    assert out["predictions"].shape == (2, 1, 10)


def test_forecaster_mse_loss_used():
    model = _TinyForecaster(pred_len=10)
    past = torch.randn(2, 1, 200)
    future = torch.randn(2, 1, 10)
    out = model(past, future=future)
    assert out["loss"].item() > 0
