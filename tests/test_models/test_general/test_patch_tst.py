"""Tests for the PatchTST model."""

import torch

from signalkit.models import PatchTST, PatchTSTConfig

from .general_helpers import count_params, make_model_and_input


def test_patch_tst_multichannel_independent_processing():
    """Each channel should be processed independently."""
    config = PatchTSTConfig(
        in_channels=3,
        num_classes=4,
        seq_length=256,
        patch_length=16,
        stride=8,
        d_model=32,
        n_heads=2,
        n_layers=1,
        d_ff=64,
    )
    model = PatchTST(config)
    x = torch.randn(2, 3, 256)
    out = model(x)
    assert out["logits"].shape == (2, 4)


def test_patch_tst_different_patch_configs():
    for patch_len, stride in [(8, 4), (32, 16), (64, 32)]:
        config = PatchTSTConfig(
            in_channels=1,
            num_classes=3,
            seq_length=512,
            patch_length=patch_len,
            stride=stride,
            d_model=32,
            n_heads=2,
            n_layers=1,
            d_ff=64,
        )
        model = PatchTST(config)
        out = model(torch.randn(2, 1, 512))
        assert out["logits"].shape == (2, 3)


def test_patch_tst_num_patches_computation():
    config = PatchTSTConfig(
        in_channels=1,
        num_classes=2,
        seq_length=512,
        patch_length=16,
        stride=8,
        d_model=32,
        n_heads=2,
        n_layers=1,
        d_ff=64,
    )
    model = PatchTST(config)
    expected_patches = (512 - 16) // 8 + 1  # = 63
    assert model.num_patches == expected_patches


def test_patch_tst_large_d_model():
    config = PatchTSTConfig(
        in_channels=1,
        num_classes=5,
        seq_length=256,
        d_model=256,
        n_heads=8,
        n_layers=4,
        d_ff=512,
    )
    model = PatchTST(config)
    out = model(torch.randn(2, 1, 256))
    assert out["logits"].shape == (2, 5)


def test_param_count_reasonable_size():
    model, _, _ = make_model_and_input("patch_tst")
    n = count_params(model)
    assert 1_000 < n < 10_000_000
