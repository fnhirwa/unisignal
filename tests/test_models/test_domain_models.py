"""Tests for the domain models: ComplexCNN, ECG-ResNet, AST, Conv-TasNet."""

import pytest
import torch
import torch.nn.functional as F

from signalkit.models import (
    AST,
    ASTConfig,
    AutoModel,
    ComplexCNN,
    ComplexCNNConfig,
    ConvTasNet,
    ConvTasNetConfig,
    ECGResNet,
    ECGResNetConfig,
)
from signalkit.models.audio.conv_tasnet import CumulativeLayerNorm
from signalkit.models.rf.complex_cnn import ComplexConv1d, to_complex_channels


def small_ast(**kw):
    base = dict(num_classes=5, d_model=32, n_heads=4, n_layers=2, d_ff=64, max_frames=101)
    return ASTConfig(**{**base, **kw})


def small_tasnet(**kw):
    base = dict(num_filters=32, bottleneck=16, hidden=32, skip=16, num_blocks=3, num_repeats=2)
    return ConvTasNetConfig(**{**base, **kw})


SMALL = {
    "complex_cnn": (
        lambda: ComplexCNN(ComplexCNNConfig(num_classes=4, channels=[8, 16])),
        lambda: torch.randn(2, 1, 128, 2),
    ),
    "ecg_resnet": (
        lambda: ECGResNet(ECGResNetConfig(stem_filters=8, filters=[8, 16, 16, 16])),
        lambda: torch.randn(2, 12, 1024),
    ),
    "ast": (lambda: AST(small_ast()), lambda: torch.randn(2, 16000)),
    "conv_tasnet": (lambda: ConvTasNet(small_tasnet()), lambda: torch.randn(2, 400)),
}


@pytest.mark.parametrize("name", SMALL)
def test_save_load_round_trip(name, tmp_path):
    make_model, make_x = SMALL[name]
    model = make_model().eval()
    x = make_x()
    model.save_pretrained(tmp_path)
    loaded = AutoModel.from_pretrained(tmp_path).eval()
    assert type(loaded) is type(model)
    key = "estimates" if name == "conv_tasnet" else "logits"
    assert torch.allclose(model(x)[key], loaded(x)[key], atol=1e-5)


@pytest.mark.parametrize("name", SMALL)
def test_gradients_reach_every_parameter(name):
    make_model, make_x = SMALL[name]
    model = make_model()
    x = make_x()
    if name == "conv_tasnet":
        out = model(x, sources=torch.randn(2, 2, 400))
    else:
        nc = model.config.num_classes
        labels = (
            torch.randint(0, 2, (2, nc)).float()
            if model.is_multi_label
            else torch.randint(0, nc, (2,))
        )
        out = model(x, labels=labels)
    out["loss"].backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing


# -- ComplexCNN --------------------------------------------------------------


def test_complex_conv_matches_native_complex_convolution():
    conv = ComplexConv1d(3, 5, kernel_size=7, bias=False)
    z = torch.randn(2, 3, 64, dtype=torch.cfloat)
    w = torch.complex(conv.weight_re, conv.weight_im)
    ref = F.conv1d(z, w, padding=3)
    out = conv(to_complex_channels(z))
    assert torch.allclose(out[:, :5], ref.real, atol=1e-5)
    assert torch.allclose(out[:, 5:], ref.imag, atol=1e-5)


def test_complex_conv_even_kernel_keeps_length():
    conv = ComplexConv1d(1, 2, kernel_size=4)
    assert conv(torch.randn(1, 2, 50)).shape == (1, 4, 50)


def test_complex_cnn_input_layouts_agree():
    model = ComplexCNN(ComplexCNNConfig(in_channels=2, num_classes=3, channels=[8])).eval()
    z = torch.randn(4, 2, 64, dtype=torch.cfloat)
    interleaved = torch.stack([z.real, z.imag], dim=-1)
    stacked = torch.cat([z.real, z.imag], dim=1)
    a, b, c = (model(x)["logits"] for x in (z, interleaved, stacked))
    assert torch.allclose(a, b) and torch.allclose(a, c)


def test_complex_cnn_rejects_wrong_channel_count():
    model = ComplexCNN(ComplexCNNConfig(in_channels=2, num_classes=3, channels=[8]))
    with pytest.raises(ValueError, match="complex channels"):
        model(torch.randn(1, 1, 64, 2))
    with pytest.raises(ValueError, match="expects complex"):
        model(torch.randn(1, 3, 64))


def test_complex_cnn_modrelu_and_real_head():
    cfg = ComplexCNNConfig(
        num_classes=3, channels=[8, 8], activation="modrelu", magnitude_head=False
    )
    model = ComplexCNN(cfg)
    assert model.classifier.in_features == 16
    assert model(torch.randn(2, 1, 64, 2))["logits"].shape == (2, 3)


def test_complex_cnn_config_validation():
    with pytest.raises(ValueError):
        ComplexCNNConfig(activation="tanh")
    with pytest.raises(ValueError):
        ComplexCNNConfig(channels=[])


def test_complex_cnn_learns_modulations():
    from signalkit.data.rf.radioml import SyntheticModulationDataset

    torch.manual_seed(0)
    mods = ("BPSK", "QPSK", "OOK")
    ds = SyntheticModulationDataset(
        num_samples=240, length=128, modulations=mods, snr_range=(15.0, 20.0), seed=0
    )
    x = torch.stack([ds[i]["signal"] for i in range(len(ds))])
    y = torch.tensor([ds[i]["labels"] for i in range(len(ds))])
    model = ComplexCNN(ComplexCNNConfig(num_classes=len(mods), channels=[16, 32], dropout=0.0))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(60):
        idx = torch.randint(0, 180, (32,))
        loss = model(x[idx], labels=y[idx])["loss"]
        opt.zero_grad()
        loss.backward()
        opt.step()
    acc = (model.predict(x[180:]) == y[180:]).float().mean()
    assert acc > 0.8


# -- ECG-ResNet --------------------------------------------------------------


def test_ecg_resnet_downsamples_by_product_of_factors():
    model = ECGResNet(ECGResNetConfig(stem_filters=8, filters=[8, 8, 8, 8]))
    x = model.stem(torch.randn(1, 12, 4096))
    y = x
    for block in model.blocks:
        x, y = block(x, y)
    assert x.shape == (1, 8, 4096 // 256)


def test_ecg_resnet_handles_lengths_not_divisible_by_stride():
    model = ECGResNet(ECGResNetConfig(stem_filters=8, filters=[8, 8], downsample=[4, 4]))
    assert model(torch.randn(2, 12, 1001))["logits"].shape == (2, 6)


def test_ecg_resnet_defaults_to_multilabel_bce():
    model = ECGResNet(ECGResNetConfig(stem_filters=8, filters=[8, 8, 8, 8]))
    assert model.is_multi_label
    x, y = torch.randn(2, 12, 512), torch.randint(0, 2, (2, 6)).float()
    out = model(x, labels=y)
    expected = F.binary_cross_entropy_with_logits(out["logits"], y)
    assert torch.allclose(out["loss"], expected)


def test_ecg_resnet_flatten_head_is_fixed_length():
    cfg = ECGResNetConfig(stem_filters=8, filters=[8, 8, 8, 8], pooling="flatten", seq_length=4096)
    model = ECGResNet(cfg)
    assert model.get_tag("variable_length") is False
    assert model.get_tag("signal_length") == 4096
    assert model.classifier.in_features == 8 * 16
    with pytest.raises(ValueError, match="divisible"):
        ECGResNetConfig(pooling="flatten", seq_length=1000)
    with pytest.raises(ValueError):
        ECGResNetConfig(filters=[8, 8], downsample=[4])


# -- AST ---------------------------------------------------------------------


def test_ast_waveform_and_spectrogram_inputs_agree():
    torch.manual_seed(0)
    wave_model = AST(small_ast()).eval()
    spec_model = AST(small_ast(input_type="spectrogram")).eval()
    spec_model.load_state_dict(wave_model.state_dict())
    wav = torch.randn(2, 16000)
    spec = wave_model.log_mel(wav)
    assert spec.shape == (2, 128, AST.frames_for(1.0))
    assert spec_model.get_tag("input_type") == "spectrogram"
    out_w = wave_model(wav.unsqueeze(1))["logits"]
    out_s = spec_model(spec.unsqueeze(1))["logits"]
    assert torch.allclose(out_w, out_s, atol=1e-5)


def test_ast_position_embeddings_resize():
    model = AST(small_ast()).eval()
    full = model._positions(model.t_patches)
    assert full is model.pos_embed
    shorter = model._positions(3)
    grid = model.pos_embed[:, 2:].reshape(1, model.f_patches, model.t_patches, -1)
    expected = grid[:, :, :3].reshape(1, -1, grid.shape[-1])
    assert torch.equal(shorter[:, 2:], expected)
    assert model._positions(25).shape[1] == 2 + model.f_patches * 25
    # clips shorter than one patch and longer than max_frames both work
    assert model(torch.randn(1, 800))["logits"].shape == (1, 5)
    assert model(torch.randn(1, 48000))["logits"].shape == (1, 5)


def test_ast_validation_and_shape_errors():
    with pytest.raises(ValueError):
        small_ast(input_type="mfcc")
    with pytest.raises(ValueError):
        small_ast(d_model=30)
    model = AST(small_ast(input_type="spectrogram"))
    with pytest.raises(ValueError, match="mel bins"):
        model(torch.randn(1, 64, 100))
    with pytest.raises(ValueError, match="mono"):
        AST(small_ast())(torch.randn(1, 2, 16000))


# -- Conv-TasNet ---------------------------------------------------------------


@pytest.mark.parametrize("length", [1, 7, 16, 100, 1001])
def test_conv_tasnet_output_length_matches_input(length):
    model = ConvTasNet(small_tasnet(num_sources=3))
    assert model(torch.randn(2, 1, length))["estimates"].shape == (2, 3, length)


def test_cumulative_layer_norm_last_frame_matches_global():
    torch.manual_seed(0)
    x = torch.randn(2, 6, 40)
    cln = CumulativeLayerNorm(6)
    gln = torch.nn.GroupNorm(1, 6, eps=1e-8)
    assert torch.allclose(cln(x)[..., -1], gln(x)[..., -1], atol=1e-4)
    # and it never looks ahead
    y = x.clone()
    y[..., 20:] += 5.0
    assert torch.allclose(cln(x)[..., :20], cln(y)[..., :20])


def test_causal_conv_tasnet_ignores_the_future():
    torch.manual_seed(0)
    cfg = small_tasnet(causal=True, norm="cLN")
    model = ConvTasNet(cfg).eval()
    assert model.get_tag("causal") is True
    x = torch.randn(1, 1, 800)
    y = x.clone()
    t0 = 500
    y[..., t0:] = torch.randn(1, 1, 300)
    a, b = model(x)["estimates"], model(y)["estimates"]
    safe = t0 - cfg.filter_length  # one encoder window of look-ahead
    assert torch.allclose(a[..., :safe], b[..., :safe], atol=1e-5)
    assert not torch.allclose(a[..., t0:], b[..., t0:])


def test_conv_tasnet_config_validation():
    with pytest.raises(ValueError, match="cLN"):
        small_tasnet(causal=True)
    with pytest.raises(ValueError):
        small_tasnet(filter_length=15)
    with pytest.raises(ValueError):
        small_tasnet(mask_activation="tanh")


@pytest.mark.parametrize("mask_activation", ["sigmoid", "softmax"])
def test_conv_tasnet_mask_activations(mask_activation):
    model = ConvTasNet(small_tasnet(mask_activation=mask_activation, skip=0))
    assert model(torch.randn(1, 300))["estimates"].shape == (1, 2, 300)


def test_conv_tasnet_learns_to_separate_tones():
    torch.manual_seed(0)
    t = torch.arange(800) / 8000.0

    def batch(n):
        f1 = 200 + 200 * torch.rand(n, 1)
        f2 = 1500 + 500 * torch.rand(n, 1)
        s1 = torch.sin(2 * torch.pi * f1 * t)
        s2 = 0.5 * torch.sign(torch.sin(2 * torch.pi * f2 * t))
        src = torch.stack([s1, s2], dim=1)
        return src.sum(1, keepdim=True), src

    model = ConvTasNet(small_tasnet())
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    mix, src = batch(8)
    start = model(mix, sources=src)["loss"].item()
    for _ in range(60):
        mix, src = batch(8)
        loss = model(mix, sources=src)["loss"]
        opt.zero_grad()
        loss.backward()
        opt.step()
    mix, src = batch(8)
    with torch.no_grad():
        end = model(mix, sources=src)["loss"].item()
    # loss is negative SI-SNR (dB): require a large improvement
    assert end < start - 10.0


def test_conv_tasnet_receptive_field():
    cfg = ConvTasNetConfig()
    model = ConvTasNet(cfg)
    # paper: R=3, X=8, P=3 -> 1 + 3*2*255 = 1531 frames at hop 8
    assert model.receptive_field == 1530 * 8 + 16
