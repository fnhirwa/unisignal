"""Common signal transforms shared across all domains.

All transforms are callables that operate on torch.Tensor signals.
They follow the convention: input (channels, time) -> output (channels, time)
unless the transform changes the representation (e.g., spectrogram).
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import torch
import torch.nn.functional as F


class TransformPipeline:
    """Compose multiple transforms into a sequential pipeline."""

    def __init__(self, transforms: List[Callable]):
        self.transforms = transforms

    def __call__(self, signal: torch.Tensor) -> torch.Tensor:
        for t in self.transforms:
            signal = t(signal)
        return signal

    def __repr__(self) -> str:
        names = [t.__class__.__name__ for t in self.transforms]
        return f"TransformPipeline([{', '.join(names)}])"

    @classmethod
    def default_for(cls, domain: str, task: str = "classification") -> "TransformPipeline":
        """Return a sensible default pipeline for a domain/task pair."""
        defaults = {
            ("audio", "classification"): [Normalize("peak")],
            ("rf", "classification"): [Normalize("zscore")],
            ("biomedical", "classification"): [Normalize("zscore")],
            ("general", "classification"): [Normalize("zscore")],
        }
        transforms = defaults.get((domain, task), [Normalize("zscore")])
        return cls(transforms)


class Normalize:
    """Normalize signal amplitude.

    Methods:
        "zscore": zero mean, unit variance (per-channel)
        "minmax": scale to [0, 1]
        "peak":   divide by max absolute value
    """

    def __init__(self, method: str = "zscore", eps: float = 1e-8):
        self.method = method
        self.eps = eps

    def __call__(self, signal: torch.Tensor) -> torch.Tensor:
        if self.method == "zscore":
            mean = signal.mean(dim=-1, keepdim=True)
            std = signal.std(dim=-1, keepdim=True) + self.eps
            return (signal - mean) / std

        elif self.method == "minmax":
            smin = signal.min(dim=-1, keepdim=True).values
            smax = signal.max(dim=-1, keepdim=True).values
            return (signal - smin) / (smax - smin + self.eps)

        elif self.method == "peak":
            peak = signal.abs().max(dim=-1, keepdim=True).values + self.eps
            return signal / peak

        raise ValueError(f"Unknown normalization method: {self.method}")


class RandomCrop:
    """Randomly crop a fixed-length segment from the signal."""

    def __init__(self, length: int):
        self.length = length

    def __call__(self, signal: torch.Tensor) -> torch.Tensor:
        total = signal.shape[-1]
        if total <= self.length:
            # Pad if signal is shorter
            pad_amount = self.length - total
            return F.pad(signal, (0, pad_amount))
        start = torch.randint(0, total - self.length, (1,)).item()
        return signal[..., start : start + self.length]


class CenterCrop:
    """Crop a fixed-length segment from the center."""

    def __init__(self, length: int):
        self.length = length

    def __call__(self, signal: torch.Tensor) -> torch.Tensor:
        total = signal.shape[-1]
        if total <= self.length:
            pad_amount = self.length - total
            return F.pad(signal, (0, pad_amount))
        start = (total - self.length) // 2
        return signal[..., start : start + self.length]


class AddGaussianNoise:
    """Add Gaussian noise at a random SNR in the given range."""

    def __init__(self, snr_range: Tuple[float, float] = (10.0, 30.0)):
        self.snr_low, self.snr_high = snr_range

    def __call__(self, signal: torch.Tensor) -> torch.Tensor:
        snr_db = torch.empty(1).uniform_(self.snr_low, self.snr_high).item()
        signal_power = signal.pow(2).mean()
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = torch.randn_like(signal) * noise_power.sqrt()
        return signal + noise


class TimeMask:
    """Mask a random contiguous segment of the signal (set to zero).

    Inspired by SpecAugment time masking.
    """

    def __init__(self, max_mask_length: int = 100):
        self.max_mask_length = max_mask_length

    def __call__(self, signal: torch.Tensor) -> torch.Tensor:
        total = signal.shape[-1]
        mask_len = torch.randint(1, min(self.max_mask_length, total) + 1, (1,)).item()
        start = torch.randint(0, total - mask_len + 1, (1,)).item()
        signal = signal.clone()
        signal[..., start : start + mask_len] = 0
        return signal


class Resample:
    """Resample signal to a target sample rate.

    Requires knowing the source sample rate. In practice, this is usually
    set by the dataset loader.
    """

    def __init__(self, target_sr: int, source_sr: Optional[int] = None):
        self.target_sr = target_sr
        self.source_sr = source_sr

    def __call__(self, signal: torch.Tensor, source_sr: Optional[int] = None) -> torch.Tensor:
        sr = source_sr or self.source_sr
        if sr is None or sr == self.target_sr:
            return signal

        ratio = self.target_sr / sr
        new_length = int(signal.shape[-1] * ratio)

        # Use linear interpolation for resampling
        if signal.dim() == 1:
            signal = signal.unsqueeze(0).unsqueeze(0)
            resampled = F.interpolate(signal, size=new_length, mode="linear", align_corners=False)
            return resampled.squeeze(0).squeeze(0)
        else:
            signal = signal.unsqueeze(0)
            resampled = F.interpolate(signal, size=new_length, mode="linear", align_corners=False)
            return resampled.squeeze(0)
