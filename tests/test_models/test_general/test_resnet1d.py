"""Tests for the ResNet1D model."""

import torch

from unisignal.models import ResNet1D, ResNet1DConfig

from .general_helpers import count_params, make_model_and_input


def test_resnet1d_multichannel():
    config = ResNet1DConfig(in_channels=6, num_classes=10, num_blocks=3)
    model = ResNet1D(config)
    x = torch.randn(4, 6, 1000)
    out = model(x)
    assert out["logits"].shape == (4, 10)


def test_resnet1d_different_kernel_sizes():
    for ks in [3, 5, 11, 15]:
        config = ResNet1DConfig(in_channels=1, num_classes=3, kernel_size=ks)
        model = ResNet1D(config)
        out = model(torch.randn(2, 1, 256))
        assert out["logits"].shape == (2, 3)


def test_param_count_reasonable_size():
    model, _, _ = make_model_and_input("resnet1d")
    n = count_params(model)
    assert 1_000 < n < 10_000_000
