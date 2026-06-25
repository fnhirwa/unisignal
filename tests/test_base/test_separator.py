"""Tests for the BaseSignalSeparator contract."""

import torch

from .mocks import _TinySeparator


def test_separator_forward_with_sources():
    model = _TinySeparator(num_sources=2)
    mixture = torch.randn(4, 1, 1000)
    sources = torch.randn(4, 2, 1000)
    out = model(mixture, sources=sources)
    assert out["loss"] is not None
    assert out["estimates"].shape == (4, 2, 1000)


def test_separator_forward_without_sources():
    model = _TinySeparator(num_sources=3)
    out = model(torch.randn(2, 1, 500))
    assert out["loss"] is None
    assert out["estimates"].shape[1] == 3


def test_separator_si_snr_loss_used():
    model = _TinySeparator()
    mixture = torch.randn(2, 1, 256)
    sources = torch.randn(2, 2, 256)
    out = model(mixture, sources=sources)
    assert torch.isfinite(out["loss"])
