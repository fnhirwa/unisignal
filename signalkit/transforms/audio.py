"""Audio transforms: mel spectrograms, MFCC, SpecAugment, stretch/pitch."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from signalkit.core.registry import register_transform
from signalkit.transforms import functional as SF
from signalkit.transforms.base import RandomTransform, Transform, resolve_sample_rate
from signalkit.transforms.common import Spectrogram


@register_transform("mel_spectrogram", domains=["audio"])
class MelSpectrogram(Transform):
    """Mel-scaled spectrogram: ``(..., time) -> (..., n_mels, frames)``.

    The filterbank is built once per (params, device, dtype) and applied as a
    single matmul over the STFT power.
    """

    _tags = {"changes_representation": True}

    def __init__(
        self,
        sample_rate: Optional[int] = None,
        n_fft: int = 1024,
        hop_length: Optional[int] = None,
        win_length: Optional[int] = None,
        n_mels: int = 128,
        f_min: float = 0.0,
        f_max: Optional[float] = None,
        power: float = 2.0,
        mel_scale: str = "htk",
        norm: Optional[str] = None,
        to_db: bool = False,
        top_db: Optional[float] = 80.0,
    ):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length or n_fft // 4
        self.win_length = win_length or n_fft
        self.n_mels = n_mels
        self.f_min = f_min
        self.f_max = f_max
        self.power = power
        self.mel_scale = mel_scale
        self.norm = norm
        self.to_db = to_db
        self.top_db = top_db
        self._spec = Spectrogram(n_fft, self.hop_length, self.win_length, power=power)

    def apply(self, x, metadata=None):
        sr = resolve_sample_rate(self.sample_rate, metadata, "MelSpectrogram")
        spec = self._spec.apply(x)  # (..., n_freqs, frames)
        fb = SF.mel_filterbank(
            spec.shape[-2],
            self.n_mels,
            sr,
            self.f_min,
            self.f_max,
            self.mel_scale,
            self.norm,
            device=x.device,
            dtype=spec.dtype,
        )
        mel = torch.matmul(fb.t(), spec)  # (..., n_mels, frames)
        if self.to_db:
            mel = SF.amplitude_to_db(mel, 10.0 if self.power == 2.0 else 20.0, top_db=self.top_db)
        return mel

    def update_metadata(self, metadata, out):
        metadata.extra = {**metadata.extra, "representation": "mel_spectrogram"}
        return metadata


@register_transform("mfcc", domains=["audio"])
class MFCC(Transform):
    """Mel-frequency cepstral coefficients: ``(..., time) -> (..., n_mfcc, frames)``."""

    _tags = {"changes_representation": True}

    def __init__(
        self,
        sample_rate: Optional[int] = None,
        n_mfcc: int = 40,
        n_mels: int = 128,
        n_fft: int = 1024,
        hop_length: Optional[int] = None,
        f_min: float = 0.0,
        f_max: Optional[float] = None,
        top_db: Optional[float] = 80.0,
    ):
        if n_mfcc > n_mels:
            raise ValueError("n_mfcc must be <= n_mels")
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length or n_fft // 4
        self.f_min = f_min
        self.f_max = f_max
        self.top_db = top_db
        self._mel = MelSpectrogram(
            sample_rate, n_fft, self.hop_length, n_mels=n_mels, f_min=f_min, f_max=f_max
        )

    def apply(self, x, metadata=None):
        mel = self._mel.apply(x, metadata)
        log_mel = SF.amplitude_to_db(mel, 10.0, top_db=self.top_db)
        dct = SF.dct_matrix(self.n_mfcc, self.n_mels, x.device, log_mel.dtype)
        # (..., n_mels, T) -> (..., T, n_mels) @ (n_mels, n_mfcc) -> (..., n_mfcc, T)
        return torch.matmul(log_mel.transpose(-1, -2), dct).transpose(-1, -2)

    def update_metadata(self, metadata, out):
        metadata.extra = {**metadata.extra, "representation": "mfcc"}
        return metadata


@register_transform("amplitude_to_db", domains=["audio"])
class AmplitudeToDB(Transform):
    """Convert a power (``stype='power'``) or magnitude spectrogram to dB."""

    def __init__(self, stype: str = "power", top_db: Optional[float] = 80.0):
        if stype not in ("power", "magnitude"):
            raise ValueError("stype must be 'power' or 'magnitude'")
        self.stype = stype
        self.top_db = top_db

    def apply(self, x, metadata=None):
        return SF.amplitude_to_db(x, 10.0 if self.stype == "power" else 20.0, top_db=self.top_db)


@register_transform("frequency_mask", domains=["audio"])
class FrequencyMask(RandomTransform):
    """SpecAugment frequency masking on ``(..., freq, frames)`` spectrograms."""

    def __init__(self, max_mask: int = 27, num_masks: int = 1, p: float = 1.0):
        super().__init__(p)
        self.max_mask = max_mask
        self.num_masks = num_masks

    def apply(self, x, metadata=None):
        n_freq = x.shape[-2]
        out = x.clone()
        for _ in range(self.num_masks):
            width = int(torch.randint(0, min(self.max_mask, n_freq) + 1, ()).item())
            if width == 0:
                continue
            start = int(torch.randint(0, n_freq - width + 1, ()).item())
            out[..., start : start + width, :] = 0
        return out


@register_transform("time_stretch", domains=["audio"])
class TimeStretch(RandomTransform):
    """Phase-vocoder time stretch with a random rate; pitch is preserved.

    Output length is ``round(T / rate)``; combine with `PadOrTrim` for
    fixed-size batches.
    """

    def __init__(
        self, rate_range: tuple[float, float] = (0.8, 1.25), n_fft: int = 512, p: float = 1.0
    ):
        super().__init__(p)
        if min(rate_range) <= 0:
            raise ValueError("rates must be positive")
        self.rate_range = tuple(float(r) for r in rate_range)
        self.n_fft = n_fft

    def apply(self, x, metadata=None):
        lo, hi = self.rate_range
        rate = float(torch.empty(()).uniform_(lo, hi))
        return SF.time_stretch(x, rate, self.n_fft)

    def update_metadata(self, metadata, out):
        if metadata.sample_rate:
            metadata.duration_seconds = out.shape[-1] / metadata.sample_rate
        return metadata


@register_transform("pitch_shift", domains=["audio"])
class PitchShift(RandomTransform):
    """Random pitch shift in semitones, preserving duration."""

    def __init__(
        self,
        semitone_range: tuple[float, float] = (-2.0, 2.0),
        n_fft: int = 512,
        p: float = 1.0,
    ):
        super().__init__(p)
        self.semitone_range = tuple(float(s) for s in semitone_range)
        self.n_fft = n_fft

    def apply(self, x, metadata=None):
        lo, hi = self.semitone_range
        steps = float(torch.empty(()).uniform_(lo, hi))
        return SF.pitch_shift(x, steps, n_fft=self.n_fft)


@register_transform("speed_perturb", domains=["audio"])
class SpeedPerturb(RandomTransform):
    """Kaldi-style speed perturbation (changes tempo *and* pitch)."""

    def __init__(self, factors: tuple[float, ...] = (0.9, 1.0, 1.1), p: float = 1.0):
        super().__init__(p)
        self.factors = tuple(float(f) for f in factors)

    def apply(self, x, metadata=None):
        factor = self.factors[int(torch.randint(len(self.factors), ()).item())]
        if factor == 1.0:
            return x
        shape = x.shape
        new_len = max(1, int(round(shape[-1] / factor)))
        out = F.interpolate(x.reshape(-1, 1, shape[-1]), size=new_len, mode="linear")
        return out.reshape(*shape[:-1], new_len)
