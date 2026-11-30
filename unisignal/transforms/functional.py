"""Stateless, device-agnostic signal kernels used by the transform classes.

Everything operates on tensors with time on the last axis and arbitrary
leading dims, and runs on CPU or GPU. Expensive constant tensors (resampling
kernels, mel filterbanks, DCT matrices, windows) are cached per
(parameters, dtype, device) so repeated calls do not rebuild them.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Resampling (polyphase windowed-sinc)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _sinc_kernel_cpu(
    orig: int, new: int, lowpass_filter_width: int, rolloff: float
) -> tuple[torch.Tensor, int]:
    base_freq = min(orig, new) * rolloff
    width = math.ceil(lowpass_filter_width * orig / base_freq)
    idx = torch.arange(-width, width + orig, dtype=torch.float64)[None, None] / orig
    t = torch.arange(0, -new, -1, dtype=torch.float64)[:, None, None] / new + idx
    t = (t * base_freq).clamp(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t = t * math.pi
    scale = base_freq / orig
    sinc = torch.where(t == 0, torch.ones_like(t), torch.sin(t) / t)
    return (sinc * window * scale), width


_DEVICE_CACHE: dict[tuple, torch.Tensor] = {}


def _cached(key: tuple, build) -> torch.Tensor:
    t = _DEVICE_CACHE.get(key)
    if t is None:
        if len(_DEVICE_CACHE) > 256:
            _DEVICE_CACHE.clear()
        t = build()
        _DEVICE_CACHE[key] = t
    return t


def resample(
    x: torch.Tensor,
    orig_freq: float,
    new_freq: float,
    lowpass_filter_width: int = 6,
    rolloff: float = 0.99,
) -> torch.Tensor:
    """Band-limited resampling along the last axis.

    Reduces the rate ratio by its GCD and runs one strided ``conv1d`` with a
    bank of ``new`` polyphase windowed-sinc filters (Hann window), so cost is
    linear in signal length.
    """
    if orig_freq <= 0 or new_freq <= 0:
        raise ValueError("Sample rates must be positive")
    if int(orig_freq) != orig_freq or int(new_freq) != new_freq:
        raise ValueError("resample requires integer sample rates")
    orig, new = int(orig_freq), int(new_freq)
    if orig == new:
        return x
    g = math.gcd(orig, new)
    orig, new = orig // g, new // g

    shape = x.shape
    length = shape[-1]
    dtype = x.dtype if x.is_floating_point() else torch.float32
    key = ("sinc", orig, new, lowpass_filter_width, rolloff, dtype, x.device)
    kernel_cpu, width = _sinc_kernel_cpu(orig, new, lowpass_filter_width, rolloff)
    kernel = _cached(key, lambda: kernel_cpu.to(device=x.device, dtype=dtype))

    flat = x.reshape(-1, 1, length).to(dtype)
    flat = F.pad(flat, (width, width + orig))
    out = F.conv1d(flat, kernel, stride=orig)  # (N, new, frames)
    out = out.transpose(1, 2).reshape(flat.shape[0], -1)
    target = math.ceil(new * length / orig)
    return out[..., :target].reshape(*shape[:-1], target)


# ---------------------------------------------------------------------------
# Spectral helpers
# ---------------------------------------------------------------------------


def get_window(
    kind: str, length: int, device=None, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    key = ("win", kind, length, dtype, device)

    def build():
        if kind == "hann":
            w = torch.hann_window(length, periodic=True, dtype=dtype)
        elif kind == "hamming":
            w = torch.hamming_window(length, periodic=True, dtype=dtype)
        elif kind == "blackman":
            w = torch.blackman_window(length, periodic=True, dtype=dtype)
        elif kind in ("rect", "boxcar", "ones"):
            w = torch.ones(length, dtype=dtype)
        else:
            raise ValueError(f"Unknown window '{kind}'")
        return w.to(device)

    return _cached(key, build)


def stft(
    x: torch.Tensor,
    n_fft: int,
    hop_length: Optional[int] = None,
    win_length: Optional[int] = None,
    window: str = "hann",
    center: bool = True,
    pad_mode: str = "reflect",
) -> torch.Tensor:
    """Complex STFT of ``(..., time)`` -> ``(..., n_fft//2+1, frames)``."""
    hop_length = hop_length or n_fft // 4
    win_length = win_length or n_fft
    shape = x.shape
    w = get_window(window, win_length, x.device, x.dtype)
    spec = torch.stft(
        x.reshape(-1, shape[-1]),
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=w,
        center=center,
        pad_mode=pad_mode,
        return_complex=True,
    )
    return spec.reshape(*shape[:-1], *spec.shape[-2:])


def istft(
    spec: torch.Tensor,
    n_fft: int,
    hop_length: Optional[int] = None,
    win_length: Optional[int] = None,
    window: str = "hann",
    length: Optional[int] = None,
) -> torch.Tensor:
    hop_length = hop_length or n_fft // 4
    win_length = win_length or n_fft
    shape = spec.shape
    w = get_window(window, win_length, spec.device, spec.real.dtype)
    out = torch.istft(
        spec.reshape(-1, *shape[-2:]),
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=w,
        length=length,
    )
    return out.reshape(*shape[:-2], out.shape[-1])


def hz_to_mel(f, scale: str = "htk"):
    if scale == "htk":
        return 2595.0 * torch.log10(1.0 + torch.as_tensor(f, dtype=torch.float64) / 700.0)
    # Slaney: linear below 1 kHz, log above
    f = torch.as_tensor(f, dtype=torch.float64)
    f_sp = 200.0 / 3
    min_log_hz, logstep = 1000.0, math.log(6.4) / 27.0
    min_log_mel = min_log_hz / f_sp
    return torch.where(
        f >= min_log_hz,
        min_log_mel + torch.log(f.clamp_min(1e-10) / min_log_hz) / logstep,
        f / f_sp,
    )


def mel_to_hz(m, scale: str = "htk"):
    m = torch.as_tensor(m, dtype=torch.float64)
    if scale == "htk":
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    f_sp = 200.0 / 3
    min_log_hz, logstep = 1000.0, math.log(6.4) / 27.0
    min_log_mel = min_log_hz / f_sp
    return torch.where(
        m >= min_log_mel, min_log_hz * torch.exp(logstep * (m - min_log_mel)), f_sp * m
    )


@lru_cache(maxsize=32)
def _mel_fb_cpu(
    n_freqs: int,
    n_mels: int,
    sample_rate: float,
    f_min: float,
    f_max: float,
    scale: str,
    norm: Optional[str],
) -> torch.Tensor:
    all_freqs = torch.linspace(0, sample_rate / 2, n_freqs, dtype=torch.float64)
    m_pts = torch.linspace(hz_to_mel(f_min, scale), hz_to_mel(f_max, scale), n_mels + 2)
    f_pts = mel_to_hz(m_pts, scale)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)  # (n_freqs, n_mels+2)
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    fb = torch.clamp(torch.minimum(down, up), min=0.0)
    if norm == "slaney":
        enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])
        fb = fb * enorm.unsqueeze(0)
    return fb.float()  # (n_freqs, n_mels)


def mel_filterbank(
    n_freqs: int,
    n_mels: int,
    sample_rate: float,
    f_min: float = 0.0,
    f_max: Optional[float] = None,
    scale: str = "htk",
    norm: Optional[str] = None,
    device=None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Triangular mel filterbank of shape ``(n_freqs, n_mels)``."""
    f_max = f_max if f_max is not None else sample_rate / 2
    key = ("mel", n_freqs, n_mels, sample_rate, f_min, f_max, scale, norm, dtype, device)
    return _cached(
        key,
        lambda: _mel_fb_cpu(n_freqs, n_mels, float(sample_rate), f_min, f_max, scale, norm).to(
            device=device, dtype=dtype
        ),
    )


def dct_matrix(n_mfcc: int, n_mels: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Orthonormal DCT-II matrix of shape ``(n_mels, n_mfcc)``."""

    def build():
        n = torch.arange(n_mels, dtype=torch.float64)
        k = torch.arange(n_mfcc, dtype=torch.float64).unsqueeze(1)
        dct = torch.cos(math.pi / n_mels * (n + 0.5) * k)  # (n_mfcc, n_mels)
        dct[0] *= 1.0 / math.sqrt(2.0)
        dct *= math.sqrt(2.0 / n_mels)
        return dct.t().to(device=device, dtype=dtype)

    return _cached(("dct", n_mfcc, n_mels, dtype, device), build)


def amplitude_to_db(
    x: torch.Tensor,
    multiplier: float = 10.0,
    amin: float = 1e-10,
    top_db: Optional[float] = 80.0,
) -> torch.Tensor:
    """Power (multiplier=10) or amplitude (multiplier=20) to decibels.

    ``top_db`` clamps each spectrogram (last two dims) to ``max - top_db``.
    """
    db = multiplier * torch.log10(x.clamp_min(amin))
    if top_db is not None:
        peak = db.amax(dim=(-2, -1), keepdim=True)
        db = torch.maximum(db, peak - top_db)
    return db


def phase_vocoder(spec: torch.Tensor, rate: float, hop_length: int) -> torch.Tensor:
    """Time-stretch a complex STFT ``(..., freq, frames)`` by ``rate``.

    rate > 1 speeds up (fewer frames); rate < 1 slows down.
    """
    if rate == 1.0:
        return spec
    n_freq = spec.shape[-2]
    phase_advance = torch.linspace(
        0, math.pi * hop_length, n_freq, device=spec.device, dtype=spec.real.dtype
    )[..., None]
    time_steps = torch.arange(0, spec.shape[-1], rate, device=spec.device, dtype=spec.real.dtype)
    alphas = time_steps % 1.0
    phase_0 = spec[..., :1].angle()
    spec = F.pad(spec, [0, 2])
    spec_0 = spec.index_select(-1, time_steps.long())
    spec_1 = spec.index_select(-1, (time_steps + 1).long())
    phase = spec_1.angle() - spec_0.angle() - phase_advance
    phase = phase - 2 * math.pi * torch.round(phase / (2 * math.pi))
    phase = phase + phase_advance
    phase = torch.cat([phase_0, phase[..., :-1]], dim=-1)
    phase_acc = torch.cumsum(phase, -1)
    mag = alphas * spec_1.abs() + (1 - alphas) * spec_0.abs()
    return torch.polar(mag, phase_acc)


def time_stretch(
    x: torch.Tensor, rate: float, n_fft: int = 512, hop_length: Optional[int] = None
) -> torch.Tensor:
    """Change duration by 1/rate without changing pitch."""
    hop_length = hop_length or n_fft // 4
    length = x.shape[-1]
    spec = stft(x, n_fft, hop_length)
    stretched = phase_vocoder(spec, rate, hop_length)
    return istft(stretched, n_fft, hop_length, length=int(round(length / rate)))


def pitch_shift(
    x: torch.Tensor, n_steps: float, bins_per_octave: int = 12, n_fft: int = 512
) -> torch.Tensor:
    """Shift pitch by ``n_steps`` semitones, preserving duration."""
    if n_steps == 0:
        return x
    ratio = 2.0 ** (n_steps / bins_per_octave)
    length = x.shape[-1]
    stretched = time_stretch(x, 1.0 / ratio, n_fft)  # longer by `ratio`
    shape = stretched.shape
    out = F.interpolate(
        stretched.reshape(-1, 1, shape[-1]), size=length, mode="linear", align_corners=False
    )
    return out.reshape(*shape[:-1], length)


def add_noise_snr(x: torch.Tensor, snr_db: torch.Tensor) -> torch.Tensor:
    """Add white Gaussian noise so each series (last axis) has the given SNR."""
    power = x.pow(2).mean(dim=-1, keepdim=True)
    noise_power = power / (10.0 ** (snr_db / 10.0))
    return x + torch.randn_like(x) * noise_power.sqrt()
