"""Tests for the Temporal Convolutional Network (TCN) model."""

import torch

from signalkit.models import TCN, TCNConfig

from .general_helpers import count_params, make_model_and_input


def test_tcn_causality_property():
    """Changing future inputs should not change past outputs.

    TCN is causal: output[t] depends only on input[:t+1].
    We verify this by checking that changing a late timestep
    does not affect earlier outputs.
    """
    config = TCNConfig(in_channels=1, num_classes=5, hidden_channels=[16, 16])
    model = TCN(config)
    model.eval()

    x1 = torch.randn(1, 1, 256)
    x2 = x1.clone()
    x2[:, :, 200:] = torch.randn(1, 1, 56)  # Change last 56 samples

    # Run through backbone only (before GAP)
    with torch.no_grad():
        out1 = model.backbone(x1)
        out2 = model.backbone(x2)

    # Outputs before the modification point should be identical
    assert torch.allclose(out1[:, :, :100], out2[:, :, :100], atol=1e-5)


def test_tcn_multichannel():
    config = TCNConfig(in_channels=4, num_classes=3, hidden_channels=[16, 16, 16])
    model = TCN(config)
    out = model(torch.randn(2, 4, 512))
    assert out["logits"].shape == (2, 3)


def test_tcn_deep_network():
    config = TCNConfig(
        in_channels=1,
        num_classes=5,
        hidden_channels=[32, 32, 32, 32, 32, 32],
    )
    model = TCN(config)
    out = model(torch.randn(2, 1, 1024))
    assert out["logits"].shape == (2, 5)


def test_param_count_reasonable_size():
    model, _, _ = make_model_and_input("tcn")
    n = count_params(model)
    assert 1_000 < n < 10_000_000
