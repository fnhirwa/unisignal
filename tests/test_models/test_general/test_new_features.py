"""Tests for ensembles, forecasters, masking and config validation."""

import pytest
import torch

from signalkit.models import (
    TCN,
    InceptionTime,
    InceptionTimeConfig,
    InceptionTimeEnsemble,
    PatchTST,
    PatchTSTConfig,
    PatchTSTForecaster,
    PatchTSTForecasterConfig,
    ResNet1D,
    ResNet1DConfig,
    TCNConfig,
    TCNForecaster,
    TCNForecasterConfig,
)
from signalkit.models.general.tcn import receptive_field


def _small_inception(**kw):
    return InceptionTimeConfig(
        in_channels=2, num_classes=3, depth=3, num_filters=8, kernel_sizes=[10, 5, 2], **kw
    )


def test_inception_even_kernels_preserve_length():
    model = InceptionTime(_small_inception())
    assert model(torch.randn(2, 2, 101))["logits"].shape == (2, 3)


def test_inception_ensemble_save_load_round_trip(tmp_path):
    from signalkit.models import AutoModel, InceptionTimeEnsembleConfig

    cfg = InceptionTimeEnsembleConfig.from_dict(
        {**_small_inception().to_dict(), "ensemble_size": 2}
    )
    ens = InceptionTimeEnsemble(cfg)
    ens.save_pretrained(tmp_path)
    loaded = AutoModel.from_pretrained(tmp_path)
    assert isinstance(loaded, InceptionTimeEnsemble)
    assert len(loaded.members) == 2


def test_inception_ensemble_probabilities_are_member_average():
    cfg = _small_inception(ensemble_size=3)
    ens = InceptionTimeEnsemble(cfg).eval()
    x = torch.randn(4, 2, 64)
    member_probs = torch.stack([m.predict_proba(x) for m in ens.members]).mean(0)
    assert torch.allclose(ens.predict_proba(x), member_probs, atol=1e-5)


def test_inception_ensemble_loss_is_sum_of_members():
    cfg = _small_inception(ensemble_size=2)
    ens = InceptionTimeEnsemble(cfg).eval()
    x, y = torch.randn(4, 2, 64), torch.randint(0, 3, (4,))
    out = ens(x, labels=y)
    expected = sum(m(x, labels=y)["loss"] for m in ens.members)
    assert torch.allclose(out["loss"], expected, atol=1e-5)


def test_inception_ensemble_multi_label():
    cfg = _small_inception(ensemble_size=2, problem_type="multi_label")
    ens = InceptionTimeEnsemble(cfg).eval()
    x = torch.randn(2, 2, 32)
    probs = ens.predict_proba(x)
    member = torch.stack([torch.sigmoid(m._forward_features(x)) for m in ens.members]).mean(0)
    assert torch.allclose(probs, member, atol=1e-4)


def test_tcn_mask_makes_padding_irrelevant():
    cfg = TCNConfig(in_channels=1, num_classes=4, hidden_channels=[8, 8], kernel_size=3)
    model = TCN(cfg).eval()
    x = torch.randn(1, 1, 50)
    padded = torch.cat([x, torch.randn(1, 1, 30)], dim=-1)
    mask = torch.zeros(1, 80, dtype=torch.bool)
    mask[:, :50] = True
    a = model(x)["logits"]
    b = model(padded, attention_mask=mask)["logits"]
    assert torch.allclose(a, b, atol=1e-5)


def test_tcn_last_pooling_with_mask():
    cfg = TCNConfig(in_channels=1, num_classes=2, hidden_channels=[8], pooling="last")
    model = TCN(cfg).eval()
    x = torch.randn(1, 1, 40)
    padded = torch.cat([x, torch.zeros(1, 1, 10)], dim=-1)
    mask = torch.arange(50).unsqueeze(0) < 40
    assert torch.allclose(model(x)["logits"], model(padded, attention_mask=mask)["logits"])


def test_tcn_receptive_field():
    assert receptive_field(3, 1) == 5
    model = TCN(TCNConfig(hidden_channels=[4, 4, 4], kernel_size=3))
    assert model.receptive_field == 1 + 2 * 2 * 7


def test_tcn_forecaster_shapes_and_loss():
    cfg = TCNForecasterConfig(
        in_channels=3, context_length=64, prediction_length=12, hidden_channels=[8, 8]
    )
    model = TCNForecaster(cfg)
    past, future = torch.randn(2, 3, 64), torch.randn(2, 3, 12)
    out = model(past, future=future)
    assert out["predictions"].shape == (2, 3, 12)
    out["loss"].backward()


def test_patch_tst_forecaster_shapes_and_revin():
    cfg = PatchTSTForecasterConfig(
        in_channels=2,
        context_length=96,
        prediction_length=24,
        patch_length=16,
        stride=8,
        d_model=16,
        n_heads=2,
        n_layers=1,
        d_ff=32,
        padding_patch=True,
    )
    model = PatchTSTForecaster(cfg)
    assert model.backbone.num_patches == (96 - 16) // 8 + 2
    past = torch.randn(3, 2, 96) * 10 + 50
    out = model(past, future=torch.randn(3, 2, 24))
    assert out["predictions"].shape == (3, 2, 24)
    # RevIN restores the input scale
    assert (out["predictions"].mean() - 50).abs() < 10
    with pytest.raises(ValueError):
        model(torch.randn(1, 2, 80))


def test_patch_tst_forecaster_config_requires_horizon():
    with pytest.raises(ValueError):
        PatchTSTForecasterConfig(prediction_length=0)


def test_patch_tst_batched_channels_equals_per_channel():
    cfg = PatchTSTConfig(
        in_channels=3, num_classes=2, seq_length=64, d_model=16, n_heads=2, n_layers=1, d_ff=32
    )
    model = PatchTST(cfg).eval()
    x = torch.randn(2, 3, 64)
    z, _ = model.encode(x)
    for c in range(3):
        zc = model.backbone(x[:, c])
        assert torch.allclose(z[:, c], zc, atol=1e-5)


def test_patch_tst_mask_and_longer_input():
    cfg = PatchTSTConfig(
        in_channels=1, num_classes=2, seq_length=64, d_model=16, n_heads=2, n_layers=1, d_ff=32
    )
    model = PatchTST(cfg).eval()
    x = torch.randn(2, 1, 128)  # longer than seq_length -> interpolated positions
    mask = torch.ones(2, 128, dtype=torch.bool)
    mask[0, 70:] = False
    out_masked = model(x, attention_mask=mask)["logits"]
    out_plain = model(x)["logits"]
    assert out_masked.shape == (2, 2)
    assert torch.allclose(out_masked[1], out_plain[1], atol=1e-5)
    assert not torch.allclose(out_masked[0], out_plain[0])


@pytest.mark.parametrize(
    "factory",
    [
        lambda: InceptionTimeConfig(depth=0),
        lambda: InceptionTimeConfig(kernel_sizes=[]),
        lambda: ResNet1DConfig(num_blocks=0),
        lambda: TCNConfig(hidden_channels=[]),
        lambda: TCNConfig(pooling="max"),
        lambda: PatchTSTConfig(d_model=30, n_heads=4),
        lambda: PatchTSTConfig(seq_length=8, patch_length=16),
    ],
)
def test_invalid_configs_raise(factory):
    with pytest.raises(ValueError):
        factory()


def test_resnet_dropout_config():
    model = ResNet1D(ResNet1DConfig(num_blocks=1, base_filters=8, dropout=0.5))
    assert model.dropout.p == 0.5
