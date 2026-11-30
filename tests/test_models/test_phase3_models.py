"""Tests for ECAPA-TDNN, EEG-Conformer, ModernTCN and Medformer."""

import pytest
import torch
import torch.nn.functional as F

from unisignal.models import (
    ECAPATDNN,
    AutoModel,
    ECAPATDNNConfig,
    EEGConformer,
    EEGConformerConfig,
    Medformer,
    MedformerConfig,
    ModernTCN,
    ModernTCNConfig,
    ModernTCNForecaster,
    ModernTCNForecasterConfig,
)
from unisignal.models.audio.ecapa_tdnn import AttentiveStatsPool, Res2Conv1d
from unisignal.models.general.modern_tcn import ModernTCNBlock


def small_ecapa(**kw):
    base = dict(
        num_classes=5,
        channels=32,
        mfa_channels=48,
        se_bottleneck=8,
        attention_channels=8,
        embedding_dim=16,
        res2_scale=4,
    )
    return ECAPATDNNConfig(**{**base, **kw})


def small_eeg(**kw):
    return EEGConformerConfig(**{**dict(n_layers=2, d_ff=40, num_filters=8), **kw})


def small_mtcn(**kw):
    base = dict(in_channels=3, num_classes=4, d_model=8, kernel_size=13, small_kernel=3)
    return ModernTCNConfig(**{**base, **kw})


def small_medformer(**kw):
    base = dict(
        in_channels=4,
        num_classes=3,
        d_model=16,
        n_heads=2,
        n_layers=2,
        d_ff=32,
        patch_lengths=[2, 4, 4, 8],
    )
    return MedformerConfig(**{**base, **kw})


SMALL = {
    "ecapa_tdnn": (lambda: ECAPATDNN(small_ecapa()), lambda: torch.randn(2, 4000)),
    "eeg_conformer": (lambda: EEGConformer(small_eeg()), lambda: torch.randn(2, 22, 400)),
    "modern_tcn": (lambda: ModernTCN(small_mtcn()), lambda: torch.randn(2, 3, 120)),
    "modern_tcn_forecaster": (
        lambda: ModernTCNForecaster(
            ModernTCNForecasterConfig(
                in_channels=2, context_length=64, prediction_length=16, d_model=8, kernel_size=9
            )
        ),
        lambda: torch.randn(2, 2, 64),
    ),
    "medformer": (lambda: Medformer(small_medformer()), lambda: torch.randn(2, 4, 100)),
}


def _out(model, x):
    out = model(x)
    return out["predictions"] if "predictions" in out else out["logits"]


@pytest.mark.parametrize("name", SMALL)
def test_save_load_round_trip(name, tmp_path):
    make_model, make_x = SMALL[name]
    model = make_model().eval()
    x = make_x()
    model.save_pretrained(tmp_path)
    loaded = AutoModel.from_pretrained(tmp_path).eval()
    assert type(loaded) is type(model)
    assert torch.allclose(_out(model, x), _out(loaded, x), atol=1e-5)


@pytest.mark.parametrize("name", SMALL)
def test_every_parameter_gets_a_gradient(name):
    make_model, make_x = SMALL[name]
    model = make_model()
    x = make_x()
    if name == "modern_tcn_forecaster":
        out = model(x, future=torch.randn(2, 2, 16))
    else:
        out = model(x, labels=torch.randint(0, model.config.num_classes, (2,)))
    out["loss"].backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing


# -- ECAPA-TDNN ----------------------------------------------------------------


def test_aam_loss_with_zero_margin_is_scaled_cross_entropy():
    model = ECAPATDNN(small_ecapa(aam_margin=0.0)).eval()
    x, y = torch.randn(3, 4000), torch.tensor([0, 1, 4])
    out = model(x, labels=y)
    assert torch.allclose(out["loss"], F.cross_entropy(out["logits"], y), atol=1e-5)


def test_aam_margin_increases_loss_and_logits_are_bounded():
    torch.manual_seed(0)
    plain = ECAPATDNN(small_ecapa(aam_margin=0.0)).eval()
    margin = ECAPATDNN(small_ecapa(aam_margin=0.3)).eval()
    margin.load_state_dict(plain.state_dict())
    x, y = torch.randn(3, 4000), torch.tensor([0, 1, 4])
    assert margin(x, labels=y)["loss"] > plain(x, labels=y)["loss"]
    logits = plain(x)["logits"]
    assert logits.abs().max() <= plain.config.aam_scale + 1e-4


def test_softmax_head_option():
    model = ECAPATDNN(small_ecapa(loss="softmax"))
    assert model.classifier is not None
    x, y = torch.randn(2, 4000), torch.tensor([0, 1])
    out = model(x, labels=y)
    assert torch.allclose(out["loss"], F.cross_entropy(out["logits"], y))


def test_attentive_stats_pool_ignores_padding():
    torch.manual_seed(0)
    pool = AttentiveStatsPool(6, 4).eval()
    x = torch.randn(1, 6, 30)
    padded = torch.cat([x, 100 * torch.randn(1, 6, 10)], dim=-1)
    mask = torch.zeros(1, 40, dtype=torch.bool)
    mask[:, :30] = True
    assert torch.allclose(pool(x, None), pool(padded, mask), atol=1e-5)


def test_res2conv_first_split_is_identity():
    conv = Res2Conv1d(16, 3, dilation=2, scale=4)
    x = torch.randn(2, 16, 20)
    assert torch.equal(conv(x)[:, :4], x[:, :4])


def test_ecapa_embedding_and_spectrogram_input():
    torch.manual_seed(0)
    wav_model = ECAPATDNN(small_ecapa()).eval()
    spec_model = ECAPATDNN(small_ecapa(input_type="spectrogram")).eval()
    spec_model.load_state_dict(wav_model.state_dict())
    wav = torch.randn(2, 4000)
    feats = wav_model.fbank(wav)
    assert feats.shape[1] == 80
    assert torch.allclose(feats.mean(-1), torch.zeros(2, 80), atol=1e-4)
    assert torch.allclose(wav_model.embed(wav), spec_model.embed(feats), atol=1e-5)
    with pytest.raises(ValueError, match="mono"):
        wav_model(torch.randn(1, 2, 4000))


def test_ecapa_config_validation():
    with pytest.raises(ValueError):
        small_ecapa(channels=30)
    with pytest.raises(ValueError):
        small_ecapa(problem_type="multi_label")
    with pytest.raises(ValueError):
        small_ecapa(loss="triplet")


# -- EEG-Conformer ---------------------------------------------------------------


def test_eeg_conformer_token_count_matches_front_end():
    cfg = small_eeg()
    model = EEGConformer(cfg).eval()
    for length in (400, 1000, 1337):
        assert model.embed(torch.randn(1, 22, length)).shape[1] == cfg.num_tokens(length)


def test_eeg_conformer_flatten_head():
    cfg = small_eeg(pooling="flatten", seq_length=1000)
    model = EEGConformer(cfg)
    assert model.get_tag("variable_length") is False
    assert model.head[0].in_features == cfg.d_model * 61  # paper: 61 tokens at 1000 samples
    assert model(torch.randn(2, 22, 1000))["logits"].shape == (2, 4)


def test_eeg_conformer_mask_and_errors():
    model = EEGConformer(small_eeg()).eval()
    mask = torch.ones(2, 500, dtype=torch.bool)
    mask[1, 300:] = False
    assert model(torch.randn(2, 22, 500), attention_mask=mask)["logits"].shape == (2, 4)
    with pytest.raises(ValueError, match="too short"):
        model(torch.randn(1, 22, 50))
    with pytest.raises(ValueError):
        small_eeg(pooling="flatten")
    with pytest.raises(ValueError):
        small_eeg(d_model=42)


# -- ModernTCN -------------------------------------------------------------------


def _train_a_bit(model, make_batch, steps=5):
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    model.train()
    for _ in range(steps):
        out = model(*make_batch())
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
    return model.eval()


def test_reparameterize_is_exact_after_training():
    torch.manual_seed(0)
    model = _train_a_bit(
        ModernTCN(small_mtcn(dropout=0.0)),
        lambda: (torch.randn(8, 3, 96), torch.randint(0, 4, (8,))),
    )
    x = torch.randn(4, 3, 96)
    before = model(x)["logits"]
    model.reparameterize()
    after = model(x)["logits"]
    assert torch.allclose(before, after, atol=1e-5)
    fused = [m for m in model.modules() if m.__class__.__name__ == "ReparamLargeKernelConv"]
    assert all(m.fused is not None and m.large is None for m in fused)
    model.reparameterize()  # idempotent


def test_forecaster_reparameterize_and_revin():
    torch.manual_seed(0)
    cfg = ModernTCNForecasterConfig(
        in_channels=2, context_length=64, prediction_length=16, d_model=8, kernel_size=9
    )
    model = _train_a_bit(
        ModernTCNForecaster(cfg), lambda: (torch.randn(8, 2, 64), torch.randn(8, 2, 16))
    )
    x = 50 + 10 * torch.randn(3, 2, 64)
    before = model(x)["predictions"]
    assert (before.mean() - 50).abs() < 10  # RevIN restores the input scale
    assert torch.allclose(before, model.reparameterize()(x)["predictions"], atol=1e-4)
    with pytest.raises(ValueError, match="context"):
        model(torch.randn(1, 2, 63))


def test_modern_tcn_block_channel_layout_round_trip():
    block = ModernTCNBlock(3, 5, 7, 3, 1, 0.0)
    x = torch.randn(2, 15, 9)
    assert torch.equal(block._swap(block._swap(x, 3, 5), 5, 3), x)


def test_ffn1_does_not_mix_variables():
    block = ModernTCNBlock(
        num_vars=3, d_model=4, kernel_size=5, small_kernel=None, ffn_ratio=2, dropout=0.0
    ).eval()
    x = torch.randn(1, 12, 10)
    y = x.clone()
    y[:, :4] += 1.0  # perturb variable 0 only
    diff = (block.ffn1(block.dw(x)) - block.ffn1(block.dw(y))).abs().sum(-1)[0]
    assert diff[:4].sum() > 0 and diff[4:].sum() == 0


def test_modern_tcn_lengths_and_validation():
    model = ModernTCN(small_mtcn()).eval()
    for length in (3, 8, 101):
        assert model(torch.randn(1, 3, length))["logits"].shape == (1, 4)
    with pytest.raises(ValueError, match="variables"):
        model(torch.randn(1, 2, 64))
    with pytest.raises(ValueError):
        small_mtcn(kernel_size=12)
    with pytest.raises(ValueError):
        small_mtcn(patch_stride=16)
    with pytest.raises(ValueError):
        small_mtcn(small_kernel=15)


# -- Medformer ----------------------------------------------------------------


def test_medformer_handles_any_length_and_short_inputs():
    model = Medformer(small_medformer()).eval()
    for length in (5, 64, 101):
        assert model(torch.randn(2, 4, length))["logits"].shape == (2, 3)


def test_medformer_granularities_interact_through_routers():
    torch.manual_seed(0)
    model = Medformer(small_medformer(n_layers=1, patch_lengths=[2, 8], dropout=0.0)).eval()
    x = torch.randn(1, 4, 32)
    seqs = [emb(x) for emb in model.embeddings]
    base = model.layers[0](seqs)
    # perturb a patch of granularity 1: granularity 0's router must change
    # (via inter-granularity attention) but its patches must not
    seqs2 = [seqs[0], seqs[1].clone()]
    seqs2[1][:, 1] += 1.0
    out = model.layers[0](seqs2)
    assert (out[0][:, 0] - base[0][:, 0]).abs().max() > 0
    assert torch.allclose(out[0][:, 1:], base[0][:, 1:])


def test_medformer_validation():
    with pytest.raises(ValueError):
        small_medformer(patch_lengths=[])
    with pytest.raises(ValueError):
        small_medformer(d_model=15)
