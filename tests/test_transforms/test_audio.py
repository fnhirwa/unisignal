"""Tests for audio transforms."""

import pytest
import torch

from signalkit.core.signal import SignalData, SignalMetadata
from signalkit.transforms import (
    MFCC,
    AmplitudeToDB,
    FrequencyMask,
    MelSpectrogram,
    PitchShift,
    SpeedPerturb,
    TimeStretch,
)
from signalkit.transforms import functional as SF

from .helpers import requires_cuda, sine


def test_mel_filterbank_properties():
    fb = SF.mel_filterbank(257, 40, 16000)
    assert fb.shape == (257, 40)
    assert (fb >= 0).all()
    # Every filter has some support and peaks at most 1 (unnormalized HTK)
    assert (fb.sum(0) > 0).all()
    assert fb.max() <= 1.0 + 1e-6
    slaney = SF.mel_filterbank(257, 40, 16000, scale="slaney", norm="slaney")
    assert slaney.shape == (257, 40)


def test_mel_scale_round_trip():
    f = torch.tensor([0.0, 200.0, 1000.0, 4000.0, 8000.0], dtype=torch.float64)
    for scale in ["htk", "slaney"]:
        back = SF.mel_to_hz(SF.hz_to_mel(f, scale), scale)
        assert torch.allclose(back, f, atol=1e-6)


def test_mel_spectrogram_peak_at_tone():
    sr = 16000
    x = sine(1000.0, sr)
    mel = MelSpectrogram(sample_rate=sr, n_fft=512, n_mels=64)(x)
    assert mel.shape[:2] == (1, 64)
    peak = mel[0].mean(-1).argmax().item()
    m_pts = torch.linspace(SF.hz_to_mel(0.0), SF.hz_to_mel(sr / 2), 66)
    centre_hz = SF.mel_to_hz(m_pts[peak + 1]).item()
    assert abs(centre_hz - 1000) < 150


def test_mel_spectrogram_requires_sample_rate():
    with pytest.raises(ValueError, match="sample rate"):
        MelSpectrogram()(torch.randn(1, 1000))
    sd = SignalData(torch.randn(1, 8000), SignalMetadata(sample_rate=8000))
    out = MelSpectrogram(n_fft=256, n_mels=32)(sd)
    assert out.tensor.shape[-2] == 32
    assert out.metadata.extra["representation"] == "mel_spectrogram"


def test_mel_db_and_batched():
    x = torch.randn(4, 2, 8000)
    mel = MelSpectrogram(8000, n_fft=256, n_mels=40, to_db=True, top_db=80.0)(x)
    assert mel.shape[:3] == (4, 2, 40)
    span = mel.amax(dim=(-2, -1)) - mel.amin(dim=(-2, -1))
    assert (span <= 80.0 + 1e-3).all()


def test_mfcc_shape_and_dct_orthonormal():
    dct = SF.dct_matrix(40, 40)
    assert torch.allclose(dct.t() @ dct, torch.eye(40), atol=1e-5)
    out = MFCC(sample_rate=16000, n_mfcc=13, n_mels=40, n_fft=512)(torch.randn(2, 16000))
    assert out.shape[:2] == (2, 13)
    with pytest.raises(ValueError):
        MFCC(n_mfcc=50, n_mels=40)


def test_amplitude_to_db():
    x = torch.tensor([[[1.0, 10.0, 100.0]]])
    assert torch.allclose(AmplitudeToDB("power", top_db=None)(x), torch.tensor([[[0.0, 10, 20]]]))
    assert torch.allclose(
        AmplitudeToDB("magnitude", top_db=None)(x), torch.tensor([[[0.0, 20, 40]]])
    )
    assert AmplitudeToDB("power", top_db=5.0)(x).min() == 15.0
    with pytest.raises(ValueError):
        AmplitudeToDB("phase")


def test_frequency_mask():
    spec = torch.ones(1, 64, 100)
    out = FrequencyMask(max_mask=20, num_masks=2)(spec)
    assert out.shape == spec.shape
    rows_zeroed = (out[0].sum(-1) == 0).sum().item()
    assert 0 <= rows_zeroed <= 40
    assert spec.min() == 1  # input not modified


def test_time_stretch_and_pitch_shift_transforms():
    x = sine(300.0, 8000)
    y = TimeStretch((2.0, 2.0))(x)
    assert y.shape[-1] == 4000
    sd = TimeStretch((0.5, 0.5))(SignalData(x, SignalMetadata(sample_rate=8000)))
    assert sd.metadata.duration_seconds == pytest.approx(2.0)
    assert PitchShift((-1, 1))(x).shape == x.shape
    with pytest.raises(ValueError):
        TimeStretch((0.0, 1.0))


def test_speed_perturb():
    x = torch.randn(2, 1000)
    out = SpeedPerturb(factors=(2.0,))(x)
    assert out.shape == (2, 500)
    assert torch.equal(SpeedPerturb(factors=(1.0,))(x), x)


@requires_cuda
def test_mel_on_cuda():
    x = torch.randn(2, 16000)
    cpu = MelSpectrogram(16000, n_fft=512, n_mels=64)(x)
    gpu = MelSpectrogram(16000, n_fft=512, n_mels=64)(x.cuda()).cpu()
    assert torch.allclose(cpu, gpu, rtol=1e-3, atol=1e-3)
