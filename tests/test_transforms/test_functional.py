"""Numerical tests for unisignal.transforms.functional and common transforms."""

import numpy as np
import pytest
import torch

from unisignal.core.signal import SignalData, SignalMetadata
from unisignal.transforms import (
    Frame,
    Lambda,
    PadOrTrim,
    RandomCrop,
    RandomGain,
    RandomTimeShift,
    Resample,
    Spectrogram,
    ToDtype,
)
from unisignal.transforms import functional as SF

from .helpers import dominant_freq, requires_cuda, sine


@pytest.mark.parametrize("orig,new", [(16000, 8000), (8000, 16000), (44100, 16000), (500, 360)])
def test_resample_matches_scipy_resample_poly(orig, new):
    from scipy.signal import resample_poly

    x = sine(60.0, orig, 0.5) + 0.3 * sine(110.0, orig, 0.5)
    ours = SF.resample(x, orig, new).numpy()[0]
    g = np.gcd(orig, new)
    ref = resample_poly(x.numpy()[0], new // g, orig // g)
    n = min(len(ours), len(ref))
    trim = n // 10  # ignore edges where filter conventions differ
    err = np.abs(ours[trim : n - trim] - ref[trim : n - trim]).max()
    assert err < 2e-2
    assert abs(len(ours) - len(ref)) <= 1


def test_resample_preserves_frequency():
    x = sine(440.0, 16000)
    y = SF.resample(x, 16000, 22050)
    assert abs(dominant_freq(y, 22050).item() - 440.0) < 2.0


def test_resample_leading_dims_and_errors():
    x = torch.randn(2, 3, 1600)
    assert SF.resample(x, 16000, 8000).shape == (2, 3, 800)
    with pytest.raises(ValueError):
        SF.resample(x, 16000.5, 8000)
    with pytest.raises(ValueError):
        SF.resample(x, 0, 8000)


def test_resample_kernel_cache_reused():
    x = torch.randn(1, 100)
    SF.resample(x, 3, 2)
    n = len(SF._DEVICE_CACHE)
    SF.resample(x, 3, 2)
    assert len(SF._DEVICE_CACHE) == n


def test_resample_signaldata_uses_and_updates_metadata():
    sd = SignalData(torch.randn(1, 16000), SignalMetadata(sample_rate=16000))
    out = Resample(8000)(sd)
    assert out.tensor.shape[-1] == 8000
    assert out.metadata.sample_rate == 8000
    assert out.metadata.duration_seconds == pytest.approx(1.0)
    assert sd.metadata.sample_rate == 16000  # input untouched


def test_resample_call_time_source_rate():
    out = Resample(8000)(torch.randn(1, 1600), source_sr=16000)
    assert out.shape[-1] == 800


def test_complex_signaldata_through_time_transform():
    sd = SignalData(torch.randn(2, 300, 2), SignalMetadata(is_complex=True))
    out = RandomCrop(100)(sd)
    assert out.tensor.shape == (2, 100, 2)


def test_stft_istft_round_trip():
    x = torch.randn(2, 4000)
    spec = SF.stft(x, 256, 64)
    assert spec.shape[:2] == (2, 129)
    y = SF.istft(spec, 256, 64, length=4000)
    assert torch.allclose(x, y, atol=1e-4)


def test_spectrogram_power_and_complex():
    x = sine(1000.0, 8000)
    p = Spectrogram(n_fft=256, power=2.0)(x)
    m = Spectrogram(n_fft=256, power=1.0)(x)
    c = Spectrogram(n_fft=256, power=None)(x)
    assert torch.allclose(p, m**2, rtol=1e-4, atol=1e-4)
    assert c.is_complex()
    peak_bin = p[0].mean(-1).argmax().item()
    assert abs(peak_bin * 8000 / 256 - 1000) < 8000 / 256
    sd = Spectrogram(n_fft=256, hop_length=64)(SignalData(x, SignalMetadata(sample_rate=8000)))
    assert sd.metadata.extra["frame_rate"] == 125.0
    assert Spectrogram(n_fft=64, normalized=True)(x).shape[-2] == 33


def test_window_kinds():
    for kind in ["hann", "hamming", "blackman", "rect"]:
        assert SF.get_window(kind, 16).shape == (16,)
    with pytest.raises(ValueError):
        SF.get_window("kaiser9", 16)


def test_time_stretch_length_and_pitch():
    x = sine(500.0, 8000, 1.0)
    y = SF.time_stretch(x, 2.0, n_fft=512)
    assert y.shape[-1] == 4000
    assert abs(dominant_freq(y, 8000).item() - 500) < 10
    assert torch.equal(
        SF.phase_vocoder(torch.ones(3, 4, dtype=torch.cfloat), 1.0, 2).real, torch.ones(3, 4)
    )


def test_pitch_shift_moves_frequency():
    x = sine(400.0, 8000, 1.0)
    y = SF.pitch_shift(x, 12.0)  # one octave up
    assert y.shape == x.shape
    assert abs(dominant_freq(y, 8000).item() - 800) < 20
    assert SF.pitch_shift(x, 0) is x


def test_pad_or_trim_modes():
    x = torch.arange(5.0).unsqueeze(0)
    assert PadOrTrim(3)(x).tolist() == [[0, 1, 2]]
    assert PadOrTrim(7, value=-1)(x).tolist() == [[0, 1, 2, 3, 4, -1, -1]]
    assert PadOrTrim(7, mode="reflect")(x).tolist() == [[0, 1, 2, 3, 4, 3, 2]]
    assert PadOrTrim(12, mode="wrap")(x).shape == (1, 12)
    with pytest.raises(ValueError):
        PadOrTrim(0)


def test_random_gain_and_shift():
    x = torch.ones(4, 100)
    g = RandomGain((6.0, 6.0))(x)
    assert torch.allclose(g, torch.full_like(x, 10 ** (6 / 20)))
    y = torch.arange(10.0)
    shifted = RandomTimeShift(3)(y)
    assert sorted(shifted.tolist()) == y.tolist()
    assert torch.equal(RandomTimeShift(0.01)(y), y)  # rounds to zero shift


def test_frame_and_window():
    x = torch.arange(10.0).unsqueeze(0)
    frames = Frame(4, 2)(x)
    assert frames.shape == (1, 4, 4)
    assert Frame(16)(x).shape == (1, 1, 16)
    assert Frame(4, 2, window="hann")(x)[0, 0, 0] == 0


def test_lambda_and_dtype():
    assert torch.equal(Lambda(lambda t: t * 2)(torch.ones(2)), torch.full((2,), 2.0))
    assert ToDtype("float16")(torch.ones(2)).dtype == torch.float16


def test_random_transform_probability():
    x = torch.randn(1, 50)
    assert torch.equal(RandomGain((10, 10), p=0.0)(x), x)
    with pytest.raises(ValueError):
        RandomGain(p=1.5)


def test_transform_repr_and_to_dict():
    r = Resample(8000, source_sr=16000)
    assert "target_sr=8000" in repr(r)
    assert r.to_dict() == {
        "name": "resample",
        "params": {
            "target_sr": 8000,
            "source_sr": 16000,
            "lowpass_filter_width": 6,
            "rolloff": 0.99,
        },
    }


@requires_cuda
def test_resample_on_cuda_matches_cpu():
    x = torch.randn(2, 4000)
    cpu = SF.resample(x, 16000, 11025)
    gpu = SF.resample(x.cuda(), 16000, 11025).cpu()
    assert torch.allclose(cpu, gpu, atol=1e-4)
