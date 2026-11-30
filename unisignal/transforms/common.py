"""Common signal transforms shared across all domains.

All transforms operate on ``(..., time)`` tensors (CPU or GPU) or on
`SignalData`; see `unisignal.transforms.base`.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F

from unisignal.core.registry import register_transform
from unisignal.core.signal import SignalMetadata
from unisignal.transforms import functional as SF
from unisignal.transforms.base import RandomTransform, Transform, resolve_sample_rate

NORMALIZE_METHODS = ("zscore", "minmax", "peak", "rms")


def _with_duration(metadata: SignalMetadata, length: int) -> SignalMetadata:
    if metadata.sample_rate:
        metadata.duration_seconds = length / metadata.sample_rate
    return metadata


@register_transform("normalize", domains=["all"])
class Normalize(Transform):
    """Normalize amplitude along time, independently per channel.

    Methods:
        "zscore": zero mean, unit variance
        "minmax": scale to [0, 1]
        "peak":   divide by max absolute value
        "rms":    divide by root-mean-square
    """

    def __init__(self, method: str = "zscore", eps: float = 1e-8):
        if method not in NORMALIZE_METHODS:
            raise ValueError(f"Unknown normalization method: {method}; use {NORMALIZE_METHODS}")
        self.method = method
        self.eps = eps

    def apply(self, x, metadata=None):
        if self.method == "zscore":
            mean = x.mean(dim=-1, keepdim=True)
            std = x.std(dim=-1, keepdim=True, unbiased=False)
            return (x - mean) / (std + self.eps)
        if self.method == "minmax":
            lo = x.amin(dim=-1, keepdim=True)
            hi = x.amax(dim=-1, keepdim=True)
            return (x - lo) / (hi - lo + self.eps)
        if self.method == "peak":
            return x / (x.abs().amax(dim=-1, keepdim=True) + self.eps)
        return x / (x.pow(2).mean(dim=-1, keepdim=True).sqrt() + self.eps)


@register_transform("pad_or_trim", domains=["all"])
class PadOrTrim(Transform):
    """Force a fixed length: trim the end or pad with ``value`` (or 'reflect')."""

    def __init__(self, length: int, mode: str = "constant", value: float = 0.0):
        if length < 1:
            raise ValueError("length must be >= 1")
        self.length = length
        self.mode = mode
        self.value = value

    def apply(self, x, metadata=None):
        total = x.shape[-1]
        if total >= self.length:
            return x[..., : self.length]
        pad = self.length - total
        if self.mode == "constant":
            return F.pad(x, (0, pad), value=self.value)
        shape = x.shape
        flat = x.reshape(-1, 1, total)
        # reflect padding needs pad < length; fall back to circular repeats.
        if self.mode == "reflect" and pad < total:
            out = F.pad(flat, (0, pad), mode="reflect")
        else:
            reps = -(-self.length // total)
            out = flat.repeat(1, 1, reps)[..., : self.length]
        return out.reshape(*shape[:-1], self.length)

    def update_metadata(self, metadata, out):
        return _with_duration(metadata, out.shape[-1])


@register_transform("random_crop", domains=["all"])
class RandomCrop(RandomTransform):
    """Randomly crop a fixed-length segment (zero-pads shorter signals)."""

    def __init__(self, length: int, p: float = 1.0):
        super().__init__(p)
        self.length = length

    def apply(self, x, metadata=None):
        total = x.shape[-1]
        if total <= self.length:
            return F.pad(x, (0, self.length - total))
        start = int(torch.randint(0, total - self.length + 1, ()).item())
        return x[..., start : start + self.length]

    def update_metadata(self, metadata, out):
        return _with_duration(metadata, out.shape[-1])


@register_transform("center_crop", domains=["all"])
class CenterCrop(Transform):
    """Crop a fixed-length segment from the center (zero-pads shorter signals)."""

    def __init__(self, length: int):
        self.length = length

    def apply(self, x, metadata=None):
        total = x.shape[-1]
        if total <= self.length:
            return F.pad(x, (0, self.length - total))
        start = (total - self.length) // 2
        return x[..., start : start + self.length]

    def update_metadata(self, metadata, out):
        return _with_duration(metadata, out.shape[-1])


@register_transform("add_gaussian_noise", domains=["all"])
class AddGaussianNoise(RandomTransform):
    """Add white Gaussian noise at an SNR drawn uniformly from ``snr_range`` (dB).

    The SNR is drawn independently for every leading index (e.g. per batch
    item and channel), so a single call augments a whole GPU batch.
    """

    def __init__(self, snr_range: tuple[float, float] = (10.0, 30.0), p: float = 1.0):
        super().__init__(p)
        lo, hi = snr_range
        if lo > hi:
            raise ValueError("snr_range must be (low, high)")
        self.snr_range = (float(lo), float(hi))

    def apply(self, x, metadata=None):
        lo, hi = self.snr_range
        snr = torch.empty(*x.shape[:-1], 1, device=x.device, dtype=x.dtype).uniform_(lo, hi)
        return SF.add_noise_snr(x, snr)


@register_transform("time_mask", domains=["all"])
class TimeMask(RandomTransform):
    """Zero a random contiguous segment (SpecAugment-style time masking).

    Works on waveforms (time on the last axis) and spectrograms (frames on
    the last axis). Never modifies the input in place.
    """

    def __init__(self, max_mask_length: int = 100, num_masks: int = 1, p: float = 1.0):
        super().__init__(p)
        self.max_mask_length = max_mask_length
        self.num_masks = num_masks

    def apply(self, x, metadata=None):
        total = x.shape[-1]
        out = x.clone()
        for _ in range(self.num_masks):
            mask_len = int(torch.randint(1, min(self.max_mask_length, total) + 1, ()).item())
            start = int(torch.randint(0, total - mask_len + 1, ()).item())
            out[..., start : start + mask_len] = 0
        return out


@register_transform("random_gain", domains=["all"])
class RandomGain(RandomTransform):
    """Multiply by a gain drawn uniformly in dB."""

    def __init__(self, gain_db_range: tuple[float, float] = (-6.0, 6.0), p: float = 1.0):
        super().__init__(p)
        self.gain_db_range = tuple(float(v) for v in gain_db_range)

    def apply(self, x, metadata=None):
        lo, hi = self.gain_db_range
        g = torch.empty(*x.shape[:-1], 1, device=x.device, dtype=x.dtype).uniform_(lo, hi)
        return x * 10.0 ** (g / 20.0)


@register_transform("random_time_shift", domains=["all"])
class RandomTimeShift(RandomTransform):
    """Circularly shift by up to ``max_shift`` samples (fraction if < 1)."""

    def __init__(self, max_shift: float = 0.1, p: float = 1.0):
        super().__init__(p)
        self.max_shift = max_shift

    def apply(self, x, metadata=None):
        total = x.shape[-1]
        m = int(self.max_shift * total) if self.max_shift < 1 else int(self.max_shift)
        if m == 0:
            return x
        shift = int(torch.randint(-m, m + 1, ()).item())
        return torch.roll(x, shifts=shift, dims=-1)


@register_transform("resample", domains=["all"])
class Resample(Transform):
    """Band-limited (windowed-sinc, polyphase) resampling to ``target_sr``.

    The source rate comes from ``source_sr``, a per-call ``source_sr``
    argument, or `SignalData` metadata. With a plain tensor and no known
    source rate it is a no-op.
    """

    def __init__(
        self,
        target_sr: int,
        source_sr: Optional[int] = None,
        lowpass_filter_width: int = 6,
        rolloff: float = 0.99,
    ):
        self.target_sr = target_sr
        self.source_sr = source_sr
        self.lowpass_filter_width = lowpass_filter_width
        self.rolloff = rolloff

    def __call__(self, signal, source_sr: Optional[int] = None):
        if source_sr is not None and isinstance(signal, torch.Tensor):
            return self._resample(signal, source_sr)
        return super().__call__(signal)

    def _resample(self, x, sr):
        if sr is None or sr == self.target_sr:
            return x
        return SF.resample(x, sr, self.target_sr, self.lowpass_filter_width, self.rolloff)

    def apply(self, x, metadata=None):
        sr = self.source_sr
        if sr is None and metadata is not None:
            sr = metadata.sample_rate
        return self._resample(x, sr)

    def update_metadata(self, metadata, out):
        metadata.sample_rate = self.target_sr
        return _with_duration(metadata, out.shape[-1])


@register_transform("spectrogram", domains=["all"])
class Spectrogram(Transform):
    """STFT magnitude (``power=1``) or power (``power=2``) spectrogram.

    ``(..., time) -> (..., n_fft//2 + 1, frames)``. ``power=None`` returns the
    complex STFT.
    """

    _tags = {"changes_representation": True}

    def __init__(
        self,
        n_fft: int = 512,
        hop_length: Optional[int] = None,
        win_length: Optional[int] = None,
        window: str = "hann",
        power: Optional[float] = 2.0,
        center: bool = True,
        normalized: bool = False,
    ):
        self.n_fft = n_fft
        self.hop_length = hop_length or n_fft // 4
        self.win_length = win_length or n_fft
        self.window = window
        self.power = power
        self.center = center
        self.normalized = normalized

    def apply(self, x, metadata=None):
        spec = SF.stft(x, self.n_fft, self.hop_length, self.win_length, self.window, self.center)
        if self.normalized:
            spec = spec / SF.get_window(self.window, self.win_length, x.device).pow(2).sum().sqrt()
        if self.power is None:
            return spec
        mag = spec.abs()
        return mag if self.power == 1.0 else mag.pow(self.power)

    def update_metadata(self, metadata, out):
        metadata.extra = {**metadata.extra, "representation": "spectrogram"}
        if metadata.sample_rate:
            metadata.extra["frame_rate"] = metadata.sample_rate / self.hop_length
        return metadata


@register_transform("frame", domains=["all"])
class Frame(Transform):
    """Slice into (possibly overlapping) windows: ``(..., T) -> (..., n, size)``."""

    _tags = {"changes_representation": True}

    def __init__(self, size: int, hop: Optional[int] = None, window: Optional[str] = None):
        self.size = size
        self.hop = hop or size
        self.window = window

    def apply(self, x, metadata=None):
        if x.shape[-1] < self.size:
            x = F.pad(x, (0, self.size - x.shape[-1]))
        frames = x.unfold(-1, self.size, self.hop)
        if self.window is not None:
            frames = frames * SF.get_window(self.window, self.size, x.device, x.dtype)
        return frames


@register_transform("lambda", domains=["all"])
class Lambda(Transform):
    """Wrap an arbitrary tensor function (not serializable)."""

    def __init__(self, fn: Callable[[torch.Tensor], torch.Tensor], name: str = "lambda"):
        self.fn = fn
        self.name = name

    def apply(self, x, metadata=None):
        return self.fn(x)

    def get_params(self) -> dict[str, Any]:
        return {"name": self.name}


@register_transform("to_dtype", domains=["all"])
class ToDtype(Transform):
    """Cast to a floating dtype (e.g. 'float32', 'float16', 'bfloat16')."""

    def __init__(self, dtype: str = "float32"):
        self.dtype = dtype
        self._torch_dtype = getattr(torch, dtype)

    def apply(self, x, metadata=None):
        return x.to(self._torch_dtype)


__all__ = [
    "AddGaussianNoise",
    "CenterCrop",
    "Frame",
    "Lambda",
    "Normalize",
    "PadOrTrim",
    "RandomCrop",
    "RandomGain",
    "RandomTimeShift",
    "Resample",
    "Spectrogram",
    "TimeMask",
    "ToDtype",
    "resolve_sample_rate",
]
