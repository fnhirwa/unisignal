"""RF / communications transforms for interleaved IQ tensors.

IQ layout: ``(..., time, 2)`` with ``[..., 0] = I`` and ``[..., 1] = Q``.
All ops are vectorized over leading dims and run on GPU.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from unisignal.core.registry import register_transform
from unisignal.transforms.base import RandomTransform, Transform

COMPLEX_TO_REAL_METHODS = ("concat_iq", "interleave", "magnitude_phase", "magnitude")


def _check_iq(x: torch.Tensor) -> None:
    if x.shape[-1] != 2:
        raise ValueError(f"Expected interleaved IQ with last dim 2, got shape {tuple(x.shape)}")


def as_complex(x: torch.Tensor) -> torch.Tensor:
    """(..., T, 2) float -> (..., T) complex (zero-copy view when contiguous)."""
    _check_iq(x)
    x = x.contiguous()
    if x.dtype not in (torch.float32, torch.float64):
        x = x.float()
    return torch.view_as_complex(x)


def as_interleaved(z: torch.Tensor) -> torch.Tensor:
    return torch.view_as_real(z.contiguous())


@register_transform("iq_normalize", domains=["rf"])
class IQNormalize(Transform):
    """Scale each IQ series to unit average power (|I + jQ|^2 mean = 1)."""

    _tags = {"complex_aware": True}

    def __init__(self, eps: float = 1e-8):
        self.eps = eps

    def apply(self, x, metadata=None):
        _check_iq(x)
        power = x.pow(2).sum(-1).mean(-1, keepdim=True)  # (..., 1)
        return x / (power.sqrt().unsqueeze(-1) + self.eps)


@register_transform("complex_to_real", domains=["rf"])
class ComplexToReal(Transform):
    """Convert ``(C, T, 2)`` IQ into a real ``(C', T)`` tensor for real-valued models.

    Methods:
        "concat_iq":       (C, T, 2) -> (2C, T): [I_0..I_C, Q_0..Q_C]
        "interleave":      (C, T, 2) -> (2C, T): [I_0, Q_0, I_1, Q_1, ...]
        "magnitude_phase": (C, T, 2) -> (2C, T): [|z|..., angle(z)...]
        "magnitude":       (C, T, 2) -> (C, T)
    """

    _tags = {"complex_aware": True, "changes_representation": True}

    def __init__(self, method: str = "concat_iq"):
        if method not in COMPLEX_TO_REAL_METHODS:
            raise ValueError(f"method must be one of {COMPLEX_TO_REAL_METHODS}")
        self.method = method

    def apply(self, x, metadata=None):
        _check_iq(x)
        i, q = x[..., 0], x[..., 1]  # (..., C, T)
        if self.method == "concat_iq":
            return torch.cat([i, q], dim=-2)
        if self.method == "interleave":
            return torch.stack([i, q], dim=-2).flatten(-3, -2)
        mag = torch.sqrt(i * i + q * q)
        if self.method == "magnitude":
            return mag
        return torch.cat([mag, torch.atan2(q, i)], dim=-2)

    def update_metadata(self, metadata, out):
        metadata.is_complex = False
        metadata.num_channels = out.shape[-2]
        return metadata


@register_transform("real_to_complex", domains=["rf"])
class RealToComplex(Transform):
    """Inverse of ``ComplexToReal("concat_iq")``: ``(2C, T) -> (C, T, 2)``."""

    _tags = {"complex_aware": True, "changes_representation": True}

    def apply(self, x, metadata=None):
        if x.shape[-2] % 2:
            raise ValueError("Expected an even number of channels [I..., Q...]")
        i, q = x.chunk(2, dim=-2)
        return torch.stack([i, q], dim=-1)

    def update_metadata(self, metadata, out):
        metadata.is_complex = True
        metadata.num_channels = out.shape[-3]
        return metadata


@register_transform("awgn", domains=["rf"])
class AWGN(RandomTransform):
    """Complex AWGN at a random SNR (dB); noise power split evenly over I and Q."""

    _tags = {"complex_aware": True}

    def __init__(self, snr_range: tuple[float, float] = (0.0, 20.0), p: float = 1.0):
        super().__init__(p)
        self.snr_range = tuple(float(s) for s in snr_range)

    def apply(self, x, metadata=None):
        _check_iq(x)
        lo, hi = self.snr_range
        snr = torch.empty(*x.shape[:-2], 1, 1, device=x.device, dtype=x.dtype).uniform_(lo, hi)
        power = x.pow(2).sum(-1, keepdim=True).mean(-2, keepdim=True)
        noise_power = power / (10.0 ** (snr / 10.0))
        return x + torch.randn_like(x) * (noise_power / 2).sqrt()


@register_transform("add_channel_impairment", domains=["rf"])
class AddChannelImpairment(RandomTransform):
    """Random channel impairments on IQ data.

    Applied in order: IQ imbalance, flat Rayleigh/Rician fading, carrier
    frequency offset, phase offset, AWGN. Each component is disabled when
    its range is ``None``.

    Args:
        phase_offset_range: radians.
        freq_offset_range: normalized frequency offset (cycles/sample).
        snr_range: dB; ``None`` disables noise.
        fading: None, "rayleigh" or "rician".
        rician_k: K-factor (linear) for Rician fading.
        iq_imbalance_range: (max amplitude imbalance in dB, max phase imbalance in rad).
    """

    _tags = {"complex_aware": True}

    def __init__(
        self,
        phase_offset_range: Optional[tuple[float, float]] = (-math.pi, math.pi),
        freq_offset_range: Optional[tuple[float, float]] = (-0.01, 0.01),
        snr_range: Optional[tuple[float, float]] = None,
        fading: Optional[str] = None,
        rician_k: float = 3.0,
        iq_imbalance_range: Optional[tuple[float, float]] = None,
        p: float = 1.0,
    ):
        super().__init__(p)
        if fading not in (None, "rayleigh", "rician"):
            raise ValueError("fading must be None, 'rayleigh' or 'rician'")
        self.phase_offset_range = phase_offset_range
        self.freq_offset_range = freq_offset_range
        self.snr_range = snr_range
        self.fading = fading
        self.rician_k = rician_k
        self.iq_imbalance_range = iq_imbalance_range
        self._awgn = AWGN(snr_range) if snr_range is not None else None

    def _u(self, shape, rng, device):
        lo, hi = rng
        return torch.empty(shape, device=device).uniform_(lo, hi)

    def apply(self, x, metadata=None):
        _check_iq(x)
        z = as_complex(x)  # (..., T)
        lead, t = z.shape[:-1], z.shape[-1]
        dev = z.device
        real_dtype = z.real.dtype

        if self.iq_imbalance_range is not None:
            amp_db, phase = self.iq_imbalance_range
            g = 10 ** (self._u((*lead, 1), (-amp_db, amp_db), dev) / 20)
            ph = self._u((*lead, 1), (-phase, phase), dev)
            i, q = z.real, z.imag
            q2 = g * (q * torch.cos(ph) + i * torch.sin(ph))
            z = torch.complex(i, q2.to(real_dtype))

        if self.fading is not None:
            h = torch.randn((*lead, 1), dtype=z.dtype, device=dev) / math.sqrt(2)
            if self.fading == "rician":
                k = self.rician_k
                los = torch.exp(1j * self._u((*lead, 1), (0, 2 * math.pi), dev)).to(z.dtype)
                h = math.sqrt(k / (k + 1)) * los + math.sqrt(1 / (k + 1)) * h
            z = z * h

        rot = torch.zeros((*lead, t), device=dev, dtype=real_dtype)
        if self.freq_offset_range is not None:
            fo = self._u((*lead, 1), self.freq_offset_range, dev)
            n = torch.arange(t, device=dev, dtype=real_dtype)
            rot = rot + 2 * math.pi * fo * n
        if self.phase_offset_range is not None:
            rot = rot + self._u((*lead, 1), self.phase_offset_range, dev)
        if self.freq_offset_range is not None or self.phase_offset_range is not None:
            z = z * torch.polar(torch.ones_like(rot), rot)

        out = as_interleaved(z).to(x.dtype)
        if self._awgn is not None:
            out = self._awgn.apply(out)
        return out
