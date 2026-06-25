"""Tests for the BaseSignalDenoiser contract."""

import torch

from .mocks import _TinyDenoiser


def test_denoiser_forward_with_clean():
    model = _TinyDenoiser()
    noisy = torch.randn(3, 1, 1000)
    clean = torch.randn(3, 1, 1000)
    out = model(noisy, clean=clean)
    assert out["loss"] is not None
    assert out["enhanced"].shape == (3, 1, 1000)


def test_denoiser_forward_without_clean():
    model = _TinyDenoiser()
    out = model(torch.randn(2, 1, 500))
    assert out["loss"] is None
    assert out["enhanced"].shape == (2, 1, 500)


def test_denoiser_enhanced_shape_matches_input():
    model = _TinyDenoiser()
    x = torch.randn(4, 2, 800)
    out = model(x)
    assert out["enhanced"].shape == x.shape
