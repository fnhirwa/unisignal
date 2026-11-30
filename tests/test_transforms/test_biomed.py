"""Tests for biomedical transforms."""

import pytest
import torch

from unisignal.core.signal import SignalData, SignalMetadata
from unisignal.transforms import (
    BandpassFilter,
    BaselineWanderRemoval,
    HighpassFilter,
    LowpassFilter,
    NotchFilter,
    ReferenceElectrode,
)

from .helpers import requires_cuda, sine

FS = 500


def _rms(x):
    return x.pow(2).mean(-1).sqrt()


@pytest.mark.parametrize("backend", ["scipy", "fft"])
def test_bandpass_attenuates_out_of_band(backend):
    inband = sine(10.0, FS, 4)
    low = sine(0.1, FS, 4)
    high = sine(120.0, FS, 4)
    bp = BandpassFilter(0.5, 40.0, sample_rate=FS, backend=backend)
    # filtfilt has unavoidable edge transients; measure the interior
    core = slice(500, 1500)  # 0.5 Hz high-pass edge transients last ~1 s
    assert _rms(bp(inband)[..., core]).item() == pytest.approx(
        _rms(inband[..., core]).item(), rel=0.05
    )
    assert _rms(bp(high)[..., core]).item() < 0.01
    assert _rms(bp(low)[..., 500:1500]).item() < 0.1


def test_scipy_and_fft_backends_agree():
    x = torch.randn(2, 3, 4000)
    a = BandpassFilter(1.0, 40.0, sample_rate=FS, backend="scipy")(x)
    b = BandpassFilter(1.0, 40.0, sample_rate=FS, backend="fft")(x)
    core = slice(500, 3500)
    assert torch.allclose(a[..., core], b[..., core], atol=5e-2)
    assert a.dtype == x.dtype and b.dtype == x.dtype


def test_highpass_lowpass_and_causal():
    x = sine(5.0, FS, 2) + sine(100.0, FS, 2)
    lp = LowpassFilter(20.0, sample_rate=FS)(x)
    hp = HighpassFilter(50.0, sample_rate=FS)(x)
    core = slice(100, -100)
    assert _rms((lp - sine(5.0, FS, 2))[..., core]).item() < 0.02
    assert _rms((hp - sine(100.0, FS, 2))[..., core]).item() < 0.02
    causal = LowpassFilter(20.0, sample_rate=FS, zero_phase=False)(x)
    assert causal.shape == x.shape
    causal_fft = LowpassFilter(20.0, sample_rate=FS, zero_phase=False, backend="fft")(x)
    assert causal_fft.shape == x.shape


def test_notch_removes_powerline():
    sig = sine(8.0, FS, 4)
    noisy = sig + 0.5 * sine(50.0, FS, 4)
    clean = NotchFilter(50.0, q=30.0, sample_rate=FS)(noisy)
    core = slice(500, 1500)
    assert _rms((clean - sig)[..., core]).item() < 0.03


def test_filter_uses_metadata_and_validates():
    sd = SignalData(torch.randn(1, 2000), SignalMetadata(sample_rate=FS))
    assert BandpassFilter(1.0, 30.0)(sd).tensor.shape == (1, 2000)
    with pytest.raises(ValueError, match="sample rate"):
        BandpassFilter(1.0, 30.0)(torch.randn(1, 100))
    with pytest.raises(ValueError):
        BandpassFilter(1.0, 300.0, sample_rate=FS)(torch.randn(1, 100))
    with pytest.raises(ValueError):
        BandpassFilter(30.0, 1.0)
    with pytest.raises(ValueError):
        BandpassFilter(1.0, 30.0, backend="cuda")


@pytest.mark.parametrize("method", ["median", "highpass"])
def test_baseline_wander_removal(method):
    t = torch.arange(10 * FS) / FS
    ecg_like = sine(8.0, FS, 10)
    drift = 2.0 * torch.sin(2 * torch.pi * 0.15 * t)
    out = BaselineWanderRemoval(method, sample_rate=FS)(ecg_like + drift)
    core = slice(FS, 9 * FS)
    residual = out[..., core].mean().abs().item()
    assert residual < 0.2
    corr = torch.corrcoef(torch.stack([out[0, core], ecg_like[0, core]]))[0, 1]
    assert corr > 0.9
    with pytest.raises(ValueError):
        BaselineWanderRemoval("wavelet")


def test_median_filter_torch_matches_scipy():
    from unisignal.transforms.biomed import _median_filter, _median_filter_torch

    x = torch.randn(2, 300)
    assert torch.allclose(_median_filter(x, 31), _median_filter_torch(x, 31))


def test_reference_average():
    x = torch.randn(4, 8, 100)
    out = ReferenceElectrode("average")(x)
    assert torch.allclose(out.mean(-2), torch.zeros(4, 100), atol=1e-6)


def test_reference_channel_by_name_and_drop():
    meta = SignalMetadata(num_channels=3, channel_names=["Fz", "Cz", "Pz"])
    x = torch.randn(3, 50)
    out = ReferenceElectrode("channel", ref_channel="Cz", drop_ref=True)(SignalData(x, meta))
    assert out.tensor.shape == (2, 50)
    assert out.metadata.channel_names == ["Fz", "Pz"]
    assert torch.allclose(out.tensor[0], x[0] - x[1])
    with pytest.raises(ValueError):
        ReferenceElectrode("channel", ref_channel="Oz")(SignalData(x, meta))


def test_reference_bipolar():
    meta = SignalMetadata(num_channels=3, channel_names=["Fp1", "F3", "C3"])
    x = torch.randn(3, 20)
    out = ReferenceElectrode("bipolar", pairs=[("Fp1", "F3"), (1, 2)])(SignalData(x, meta))
    assert out.metadata.channel_names == ["Fp1-F3", "F3-C3"]
    assert torch.allclose(out.tensor[1], x[1] - x[2])
    for kwargs in [{"method": "bad"}, {"method": "channel"}, {"method": "bipolar"}]:
        with pytest.raises(ValueError):
            ReferenceElectrode(**kwargs)


@requires_cuda
def test_filters_on_cuda():
    x = torch.randn(2, 12, 5000)
    cpu = BandpassFilter(0.5, 40.0, sample_rate=FS)(x)
    gpu = BandpassFilter(0.5, 40.0, sample_rate=FS)(x.cuda())
    assert gpu.is_cuda
    core = slice(1000, 4000)
    assert torch.allclose(cpu[..., core], gpu.cpu()[..., core], atol=5e-2)
    bw = BaselineWanderRemoval(sample_rate=FS)(x[:, :2].cuda())
    assert bw.is_cuda
