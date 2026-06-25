"""Tests for the InceptionTime model."""

import torch

from signalkit.models import InceptionTime, InceptionTimeConfig

from .general_helpers import count_params, make_model_and_input


def test_inception_time_multichannel_ecg():
    config = InceptionTimeConfig(in_channels=12, num_classes=5, depth=4, num_filters=32)
    model = InceptionTime(config)
    x = torch.randn(2, 12, 5000)
    out = model(x)
    assert out["logits"].shape == (2, 5)


def test_inception_time_short_signal():
    config = InceptionTimeConfig(in_channels=1, num_classes=3, depth=2, kernel_sizes=[9, 5, 3])
    model = InceptionTime(config)
    x = torch.randn(2, 1, 16)
    out = model(x)
    assert out["logits"].shape == (2, 3)


def test_inception_time_variable_length():
    config = InceptionTimeConfig(in_channels=1, num_classes=3, depth=2)
    model = InceptionTime(config)
    out1 = model(torch.randn(2, 1, 256))
    out2 = model(torch.randn(2, 1, 1024))
    assert out1["logits"].shape == out2["logits"].shape == (2, 3)


def test_param_count_reasonable_size():
    model, _, _ = make_model_and_input("inception_time")
    n = count_params(model)
    assert 1_000 < n < 10_000_000
