"""Shared fixtures for UniSignal test suite."""

import pytest
import torch

from unisignal.models import (
    TCN,
    InceptionTime,
    InceptionTimeConfig,
    PatchTST,
    PatchTSTConfig,
    ResNet1D,
    ResNet1DConfig,
    TCNConfig,
)

# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def seed_everything():
    """Fix random seeds for reproducible tests."""
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)


# ---------------------------------------------------------------------------
# Common tensor fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def batch_1ch():
    """(batch=4, channels=1, time=512) real-valued signal."""
    return torch.randn(4, 1, 512)


@pytest.fixture
def batch_multichannel():
    """(batch=4, channels=12, time=1000) multi-channel signal (e.g. 12-lead ECG)."""
    return torch.randn(4, 12, 1000)


@pytest.fixture
def batch_complex():
    """(batch=4, channels=2, time=256, 2) complex IQ signal."""
    return torch.randn(4, 2, 256, 2)


@pytest.fixture
def labels_5class():
    return torch.randint(0, 5, (4,))


@pytest.fixture
def labels_10class():
    return torch.randint(0, 10, (4,))


# ---------------------------------------------------------------------------
# Model config fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def inception_config():
    return InceptionTimeConfig(
        in_channels=1,
        num_classes=5,
        depth=2,
        num_filters=16,
        kernel_sizes=[9, 5, 3],
    )


@pytest.fixture
def resnet_config():
    return ResNet1DConfig(
        in_channels=1,
        num_classes=5,
        base_filters=32,
        num_blocks=2,
    )


@pytest.fixture
def tcn_config():
    return TCNConfig(
        in_channels=1,
        num_classes=5,
        hidden_channels=[32, 32],
    )


@pytest.fixture
def patch_tst_config():
    return PatchTSTConfig(
        in_channels=1,
        num_classes=5,
        seq_length=512,
        patch_length=16,
        stride=8,
        d_model=32,
        n_heads=2,
        n_layers=2,
        d_ff=64,
    )


# ---------------------------------------------------------------------------
# Model fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def inception_model(inception_config):
    return InceptionTime(inception_config)


@pytest.fixture
def resnet_model(resnet_config):
    return ResNet1D(resnet_config)


@pytest.fixture
def tcn_model(tcn_config):
    return TCN(tcn_config)


@pytest.fixture
def patch_tst_model(patch_tst_config):
    return PatchTST(patch_tst_config)
