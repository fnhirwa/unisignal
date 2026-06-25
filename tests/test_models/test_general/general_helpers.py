"""Shared factories and helpers for general model tests."""

import torch

from signalkit.models import (
    TCN,
    InceptionTime,
    InceptionTimeConfig,
    PatchTST,
    PatchTSTConfig,
    ResNet1D,
    ResNet1DConfig,
    TCNConfig,
)

MODEL_FACTORIES = {
    "inception_time": lambda: (
        InceptionTimeConfig(
            in_channels=1, num_classes=5, depth=2, num_filters=16, kernel_sizes=[9, 5, 3]
        ),
        512,
    ),
    "resnet1d": lambda: (
        ResNet1DConfig(in_channels=1, num_classes=5, base_filters=32, num_blocks=2),
        512,
    ),
    "tcn": lambda: (
        TCNConfig(in_channels=1, num_classes=5, hidden_channels=[32, 32]),
        512,
    ),
    "patch_tst": lambda: (
        PatchTSTConfig(
            in_channels=1,
            num_classes=5,
            seq_length=512,
            patch_length=16,
            stride=8,
            d_model=32,
            n_heads=2,
            n_layers=2,
            d_ff=64,
        ),
        512,
    ),
}

MODEL_CLASSES = {
    "inception_time": InceptionTime,
    "resnet1d": ResNet1D,
    "tcn": TCN,
    "patch_tst": PatchTST,
}


def make_model_and_input(name, batch_size=4, in_channels=None, seq_length=None):
    config, default_seq = MODEL_FACTORIES[name]()
    if in_channels is not None:
        config.in_channels = in_channels
        if hasattr(config, "seq_length") and seq_length is not None:
            config.seq_length = seq_length
    sl = seq_length or default_seq
    if hasattr(config, "seq_length"):
        config.seq_length = sl
    model = MODEL_CLASSES[name](config)
    x = torch.randn(batch_size, config.in_channels, sl)
    return model, x, config


def count_params(model):
    """Helper to count trainable parameters."""
    return sum(p.numel() for p in model.parameters())
