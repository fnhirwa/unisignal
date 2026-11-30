"""Tests for RF / IQ transforms."""

import math

import pytest
import torch

from unisignal.core.signal import SignalData, SignalMetadata
from unisignal.transforms import (
    AWGN,
    AddChannelImpairment,
    ComplexToReal,
    IQNormalize,
    RealToComplex,
)
from unisignal.transforms.rf import as_complex, as_interleaved


def _tone(n=1024, channels=1, batch=None, f=0.05):
    t = torch.arange(n, dtype=torch.float32)
    z = torch.exp(1j * 2 * math.pi * f * t).repeat(channels, 1)
    x = as_interleaved(z)
    return x if batch is None else x.expand(batch, *x.shape).contiguous()


def test_iq_normalize_unit_power():
    x = torch.randn(3, 2, 500, 2) * 7
    y = IQNormalize()(x)
    power = y.pow(2).sum(-1).mean(-1)
    assert torch.allclose(power, torch.ones(3, 2), atol=1e-4)


def test_iq_shape_check():
    with pytest.raises(ValueError):
        IQNormalize()(torch.randn(2, 100))


@pytest.mark.parametrize(
    "method,channels",
    [("concat_iq", 4), ("interleave", 4), ("magnitude_phase", 4), ("magnitude", 2)],
)
def test_complex_to_real_shapes(method, channels):
    x = torch.randn(2, 128, 2)
    assert ComplexToReal(method)(x).shape == (channels, 128)


def test_complex_to_real_layouts():
    x = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]])  # (C=2, T=1, 2)
    assert ComplexToReal("concat_iq")(x).flatten().tolist() == [1, 3, 2, 4]
    assert ComplexToReal("interleave")(x).flatten().tolist() == [1, 2, 3, 4]
    mp = ComplexToReal("magnitude_phase")(x)
    assert torch.allclose(mp[0, 0], torch.tensor(math.sqrt(5)))
    with pytest.raises(ValueError):
        ComplexToReal("polar")


def test_complex_to_real_round_trip_and_metadata():
    x = torch.randn(3, 64, 2)
    sd = SignalData(x, SignalMetadata(is_complex=True, num_channels=3))
    real = ComplexToReal("concat_iq")(sd)
    assert not real.metadata.is_complex
    assert real.metadata.num_channels == 6
    back = RealToComplex()(real)
    assert back.metadata.is_complex and back.metadata.num_channels == 3
    assert torch.equal(back.tensor, x)
    with pytest.raises(ValueError):
        RealToComplex()(torch.randn(3, 10))


def test_awgn_hits_target_snr():
    x = _tone(n=20000, channels=1, batch=8)
    y = AWGN((10.0, 10.0))(x)
    noise = y - x
    snr = 10 * torch.log10(x.pow(2).sum(-1).mean(-1) / noise.pow(2).sum(-1).mean(-1))
    assert torch.allclose(snr, torch.full_like(snr, 10.0), atol=0.3)


def test_phase_and_freq_offset_preserve_power():
    x = _tone(n=2048, channels=2)
    imp = AddChannelImpairment(phase_offset_range=(0.5, 0.5), freq_offset_range=(0.01, 0.01))
    y = imp(x)
    assert torch.allclose(y.pow(2).sum(-1), x.pow(2).sum(-1), atol=1e-4)
    # frequency offset of 0.01 cycles/sample moves the tone from 0.05 to 0.06
    spec = torch.fft.fft(as_complex(y)[0]).abs()
    assert abs(spec.argmax().item() / 2048 - 0.06) < 1e-3
    # phase offset applied to first sample
    assert torch.allclose(as_complex(y)[0, 0].angle(), torch.tensor(0.5), atol=1e-4)


def test_fading_iq_imbalance_and_noise():
    x = _tone(n=512, channels=1, batch=16)
    for fading in ["rayleigh", "rician"]:
        y = AddChannelImpairment(fading=fading, snr_range=(20, 20), iq_imbalance_range=(1.0, 0.1))(
            x
        )
        assert y.shape == x.shape
        assert torch.isfinite(y).all()
        assert not torch.allclose(y, x)
    with pytest.raises(ValueError):
        AddChannelImpairment(fading="nakagami")


def test_impairment_disabled_components_identity():
    x = _tone(n=128)
    y = AddChannelImpairment(phase_offset_range=None, freq_offset_range=None)(x)
    assert torch.allclose(x, y, atol=1e-6)


def test_complex_aware_receives_raw_layout_with_signaldata():
    sd = SignalData(torch.randn(1, 100, 2), SignalMetadata(is_complex=True))
    out = IQNormalize()(sd)
    assert out.tensor.shape == (1, 100, 2)
