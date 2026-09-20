"""Tests for signalkit.nn building blocks."""

import pytest
import torch
import torch.nn as nn

from signalkit.nn import (
    CausalConv1d,
    ConvNormAct1d,
    MaskedGlobalAvgPool1d,
    MultiHeadSelfAttention,
    RevIN,
    SqueezeExcitation1d,
    TransformerEncoder,
    TransformerEncoderLayer,
    masked_mean,
    resize_mask,
    sinusoidal_positions,
)


def test_attention_matches_reference_mha():
    torch.manual_seed(0)
    d, h = 32, 4
    ours = MultiHeadSelfAttention(d, h).eval()
    ref = nn.MultiheadAttention(d, h, batch_first=True).eval()
    ref.in_proj_weight.data.copy_(ours.qkv.weight.data)
    ref.in_proj_bias.data.copy_(ours.qkv.bias.data)
    ref.out_proj.weight.data.copy_(ours.proj.weight.data)
    ref.out_proj.bias.data.copy_(ours.proj.bias.data)
    x = torch.randn(2, 10, d)
    expected, _ = ref(x, x, x, need_weights=False)
    assert torch.allclose(ours(x), expected, atol=1e-5)

    mask = torch.ones(2, 10, dtype=torch.bool)
    mask[0, 6:] = False
    expected, _ = ref(x, x, x, key_padding_mask=~mask, need_weights=False)
    assert torch.allclose(ours(x, key_padding_mask=mask), expected, atol=1e-5)


def test_attention_causal_ignores_future():
    attn = MultiHeadSelfAttention(16, 2).eval()
    x = torch.randn(1, 8, 16)
    y1 = attn(x, is_causal=True)
    x2 = x.clone()
    x2[:, 5:] = torch.randn(1, 3, 16)
    y2 = attn(x2, is_causal=True)
    assert torch.allclose(y1[:, :5], y2[:, :5], atol=1e-6)
    # Causal + padding mask path
    mask = torch.ones(1, 8, dtype=torch.bool)
    y3 = attn(x, key_padding_mask=mask, is_causal=True)
    assert torch.allclose(y1, y3, atol=1e-6)


def test_attention_bad_heads():
    with pytest.raises(ValueError):
        MultiHeadSelfAttention(30, 4)


@pytest.mark.parametrize("norm", ["layer", "batch"])
@pytest.mark.parametrize("norm_first", [True, False])
def test_encoder_layer_shapes(norm, norm_first):
    layer = TransformerEncoderLayer(32, 4, 64, norm=norm, norm_first=norm_first)
    x = torch.randn(3, 7, 32)
    assert layer(x).shape == x.shape


def test_encoder_stack_and_bad_norm():
    enc = TransformerEncoder(2, d_model=16, n_heads=2, d_ff=32)
    assert enc(torch.randn(2, 5, 16)).shape == (2, 5, 16)
    with pytest.raises(ValueError):
        TransformerEncoderLayer(16, 2, 32, norm="group")


def test_causal_conv_is_causal_and_preserves_length():
    conv = CausalConv1d(1, 1, kernel_size=3, dilation=2)
    x = torch.randn(1, 1, 50)
    y = conv(x)
    assert y.shape == x.shape
    x2 = x.clone()
    x2[..., 30:] += 10
    assert torch.allclose(conv(x2)[..., :30], y[..., :30])


def test_conv_norm_act():
    blk = ConvNormAct1d(3, 8, kernel_size=4)  # even kernel, 'same' padding
    assert blk(torch.randn(2, 3, 33)).shape == (2, 8, 33)
    blk = ConvNormAct1d(3, 8, kernel_size=5, stride=2, activation=None)
    assert blk(torch.randn(2, 3, 32)).shape == (2, 8, 16)


def test_masked_mean_ignores_padding():
    x = torch.ones(2, 3, 10)
    x[0, :, 5:] = 100.0
    mask = torch.ones(2, 10, dtype=torch.bool)
    mask[0, 5:] = False
    out = masked_mean(x, mask)
    assert torch.allclose(out, torch.ones(2, 3))
    assert torch.allclose(MaskedGlobalAvgPool1d()(x, None), x.mean(-1))


def test_resize_mask():
    mask = torch.tensor([[True] * 6 + [False] * 2])
    assert resize_mask(mask, 4).tolist() == [[True, True, True, False]]
    assert resize_mask(mask, 8) is mask


def test_squeeze_excitation():
    se = SqueezeExcitation1d(16, 4)
    assert se(torch.randn(2, 16, 20)).shape == (2, 16, 20)


def test_revin_round_trip():
    rev = RevIN(3)
    x = torch.randn(4, 3, 100) * 5 + 2
    z = rev.normalize(x)
    assert torch.allclose(z.mean(-1), torch.zeros(4, 3), atol=1e-4)
    assert torch.allclose(rev.denormalize(z), x, atol=1e-4)
    with pytest.raises(RuntimeError):
        RevIN(1).denormalize(x)


def test_sinusoidal_positions():
    pe = sinusoidal_positions(20, 8)
    assert pe.shape == (20, 8)
    assert torch.allclose(pe[0, 0::2], torch.zeros(4))
    assert sinusoidal_positions(5, 7).shape == (5, 7)
