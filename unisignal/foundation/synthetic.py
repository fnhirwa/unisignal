"""Synthetic series for pretraining forecasting foundation models.

Real pretraining corpora (LOTSA, GIFT-Eval pretrain, Chronos data) are large
and carry mixed licenses; synthetic data is unlimited, license-free and has
been shown to carry most of the zero-shot signal (Chronos' KernelSynth,
ForecastPFN, TiRex's augmentation). Three generator families:

* `kernel_synth` - Gaussian-process samples from randomly composed kernels
  (periodic, RBF, rational quadratic, linear, white noise), as in Chronos.
* `structural_series` - level + trend + multi-period Fourier seasonality +
  AR(1) noise, with occasional level shifts and spikes.
* `oscillatory_series` - signal-processing shapes: chirps, AM/FM tones,
  damped bursts, square/sawtooth waves.

`tsmixup` blends several series (Chronos' TSMixup); `SyntheticForecastingDataset`
draws a fresh, reproducible sample per index with random scale, missing
values and short contexts so models learn scale invariance and NaN handling.
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Sequence

import torch
from torch.utils.data import Dataset

from unisignal.nn.scan import linear_scan

__all__ = [
    "kernel_synth",
    "structural_series",
    "oscillatory_series",
    "tsmixup",
    "GENERATORS",
    "SyntheticForecastingDataset",
]

_PERIODS = (4, 6, 7, 12, 14, 24, 30, 48, 52, 60, 96, 168, 365)


def _choice(seq, g: torch.Generator):
    return seq[int(torch.randint(len(seq), (1,), generator=g))]


def _uniform(lo: float, hi: float, g: torch.Generator) -> float:
    return lo + (hi - lo) * float(torch.rand((), generator=g))


def _log_uniform(lo: float, hi: float, g: torch.Generator) -> float:
    return math.exp(_uniform(math.log(lo), math.log(hi), g))


def _random_kernel(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    d = x[:, None] - x[None, :]
    kind = _choice(("periodic", "rbf", "rq", "linear", "white", "const"), g)
    n = len(x)
    if kind == "periodic":
        periods = [p for p in _PERIODS if p <= n // 2] or [max(2, n // 2)]
        p = _choice(periods, g) / n
        ls = _choice((0.5, 1.0, 2.0), g)
        return torch.exp(-2 * torch.sin(math.pi * d.abs() / p) ** 2 / ls**2)
    if kind == "rbf":
        ls = _choice((0.01, 0.03, 0.1, 0.3, 1.0), g)
        return torch.exp(-0.5 * (d / ls) ** 2)
    if kind == "rq":
        ls, alpha = _choice((0.05, 0.1, 0.5, 1.0), g), _choice((0.1, 1.0, 10.0), g)
        return (1 + d**2 / (2 * alpha * ls**2)) ** (-alpha)
    if kind == "linear":
        c = _choice((0.0, 0.5, 1.0), g)
        return (x[:, None] - c) * (x[None, :] - c)
    if kind == "white":
        return _choice((0.01, 0.05, 0.1), g) * torch.eye(n, dtype=x.dtype)
    return torch.full((n, n), _choice((0.1, 1.0), g), dtype=x.dtype)


def kernel_synth(length: int, generator: torch.Generator, max_kernels: int = 5) -> torch.Tensor:
    """One GP sample with a random composite kernel (KernelSynth)."""
    x = torch.linspace(0, 1, length, dtype=torch.float64)
    k = _random_kernel(x, generator)
    for _ in range(int(torch.randint(max_kernels, (1,), generator=generator))):
        other = _random_kernel(x, generator)
        k = k + other if float(torch.rand((), generator=generator)) < 0.5 else k * other
    eye = torch.eye(length, dtype=torch.float64)
    jitter = 1e-6 * float(k.diagonal().abs().mean().clamp_min(1.0))
    for _ in range(6):
        chol, info = torch.linalg.cholesky_ex(k + jitter * eye)
        if int(info) == 0:
            break
        jitter *= 10
    z = torch.randn(length, 1, dtype=torch.float64, generator=generator)
    return (chol @ z).squeeze(-1).float()


def structural_series(length: int, generator: torch.Generator) -> torch.Tensor:
    """Trend + seasonality + AR(1) noise, sometimes with level shifts and spikes."""
    g = generator
    t = torch.arange(length, dtype=torch.float32)
    y = torch.zeros(length)
    trend = _choice(("none", "linear", "exp", "piecewise"), g)
    if trend == "linear":
        y += _uniform(-3, 3, g) * t / length
    elif trend == "exp":
        y += torch.exp(_uniform(-2, 2, g) * t / length) - 1
    elif trend == "piecewise":
        knot = int(_uniform(0.2, 0.8, g) * length)
        y += _uniform(-2, 2, g) * t / length
        y[knot:] += _uniform(-3, 3, g) * (t[knot:] - knot) / length
    for _ in range(int(torch.randint(0, 4, (1,), generator=g))):
        periods = [p for p in _PERIODS if p <= length // 2] or [max(2, length // 2)]
        p = _choice(periods, g)
        phase = _uniform(0, 2 * math.pi, g)
        for h in range(1, int(torch.randint(1, 4, (1,), generator=g)) + 1):
            amp = _uniform(0.2, 1.0, g) / h
            y += amp * torch.sin(2 * math.pi * h * t / p + h * phase)
    phi, sigma = _uniform(0.0, 0.98, g), _log_uniform(0.01, 0.5, g)
    eps = sigma * torch.randn(length, generator=g)
    y += linear_scan(torch.full_like(eps, phi), eps)  # AR(1) noise
    if float(torch.rand((), generator=g)) < 0.2:
        y[int(_uniform(0.1, 0.9, g) * length) :] += _uniform(-2, 2, g)
    if float(torch.rand((), generator=g)) < 0.2:
        idx = torch.randint(length, (max(1, length // 100),), generator=g)
        y[idx] += _uniform(-5, 5, g)
    return y


def oscillatory_series(length: int, generator: torch.Generator) -> torch.Tensor:
    """Signal-like mixtures: chirps, AM/FM tones, damped bursts, square/saw waves."""
    g = generator
    t = torch.arange(length, dtype=torch.float32)
    y = torch.zeros(length)
    for _ in range(int(torch.randint(1, 4, (1,), generator=g))):
        f = _log_uniform(2.0 / length, 0.2, g)  # cycles per sample
        phase = _uniform(0, 2 * math.pi, g)
        amp = _uniform(0.3, 1.0, g)
        kind = _choice(("tone", "chirp", "am", "fm", "burst", "square", "saw"), g)
        if kind == "tone":
            y += amp * torch.sin(2 * math.pi * f * t + phase)
        elif kind == "chirp":
            f1 = _log_uniform(2.0 / length, 0.2, g)
            inst = f + (f1 - f) * t / (2 * length)
            y += amp * torch.sin(2 * math.pi * inst * t + phase)
        elif kind == "am":
            fm = f * _uniform(0.02, 0.3, g)
            y += amp * (1 + 0.8 * torch.sin(2 * math.pi * fm * t)) * torch.sin(2 * math.pi * f * t)
        elif kind == "fm":
            fm, beta = f * _uniform(0.02, 0.2, g), _uniform(0.5, 5.0, g)
            y += amp * torch.sin(2 * math.pi * f * t + beta * torch.sin(2 * math.pi * fm * t))
        elif kind == "burst":
            period = max(8, int(_uniform(0.1, 0.5, g) * length))
            decay = _uniform(2.0, 10.0, g) / period
            local = t % period
            y += amp * torch.exp(-decay * local) * torch.sin(2 * math.pi * f * local + phase)
        elif kind == "square":
            y += amp * torch.sign(torch.sin(2 * math.pi * f * t + phase))
        else:
            y += amp * (2 * ((f * t + phase / (2 * math.pi)) % 1.0) - 1)
    return y + _log_uniform(0.005, 0.2, g) * torch.randn(length, generator=g)


GENERATORS: dict[str, Callable[[int, torch.Generator], torch.Tensor]] = {
    "kernel": kernel_synth,
    "structural": structural_series,
    "oscillatory": oscillatory_series,
}


def tsmixup(series: Sequence[torch.Tensor], generator: torch.Generator) -> torch.Tensor:
    """Convex combination of mean-abs-scaled series (TSMixup).

    Weights are uniform on the simplex (Dirichlet(1), via normalised
    exponentials so the draw follows ``generator``).
    """
    w = -torch.log(torch.rand(len(series), generator=generator).clamp_min(1e-12))
    w = w / w.sum()
    out = torch.zeros_like(series[0])
    for wi, s in zip(w, series):
        out += wi * s / s.abs().mean().clamp_min(1e-6)
    return out


class SyntheticForecastingDataset(Dataset):
    """Endless-style synthetic forecasting windows, reproducible per index.

    Each item is ``{"past": (1, context_length), "future": (1, prediction_length)}``.

    Args:
        num_samples: dataset length (items are generated on the fly).
        context_length: past window length.
        prediction_length: future window length.
        kinds: generator names from `GENERATORS`.
        weights: sampling weights for ``kinds`` (uniform by default).
        mixup_prob: probability of blending 2..``max_mixup`` series.
        max_mixup: maximum series in a mixup.
        missing_prob: probability that the past gets NaN gaps.
        short_context_prob: probability that the past is truncated (left NaN).
        scale_range: log-uniform range of a random output scale.
        seed: base seed; item ``i`` uses ``seed * 1_000_003 + i``.
    """

    def __init__(
        self,
        num_samples: int,
        context_length: int,
        prediction_length: int,
        kinds: Sequence[str] = ("kernel", "structural", "oscillatory"),
        weights: Optional[Sequence[float]] = None,
        mixup_prob: float = 0.3,
        max_mixup: int = 3,
        missing_prob: float = 0.1,
        short_context_prob: float = 0.15,
        scale_range: tuple[float, float] = (1e-2, 1e3),
        seed: int = 0,
    ):
        unknown = set(kinds) - set(GENERATORS)
        if unknown:
            raise ValueError(f"unknown generators {sorted(unknown)}; have {sorted(GENERATORS)}")
        self.num_samples = num_samples
        self.context_length, self.prediction_length = context_length, prediction_length
        self.kinds = list(kinds)
        w = torch.tensor(weights if weights is not None else [1.0] * len(kinds), dtype=torch.float)
        self.weights = w / w.sum()
        self.mixup_prob, self.max_mixup = mixup_prob, max_mixup
        self.missing_prob, self.short_context_prob = missing_prob, short_context_prob
        self.scale_range, self.seed = scale_range, seed

    def __len__(self) -> int:
        return self.num_samples

    def _one(self, length: int, g: torch.Generator) -> torch.Tensor:
        kind = self.kinds[int(torch.multinomial(self.weights, 1, generator=g))]
        return GENERATORS[kind](length, g)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if not 0 <= idx < self.num_samples:
            raise IndexError(idx)
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + idx)
        length = self.context_length + self.prediction_length
        if float(torch.rand((), generator=g)) < self.mixup_prob and self.max_mixup > 1:
            k = int(torch.randint(2, self.max_mixup + 1, (1,), generator=g))
            y = tsmixup([self._one(length, g) for _ in range(k)], g)
        else:
            y = self._one(length, g)
        y = (y - y.mean()) / y.std().clamp_min(1e-6)
        y = y * _log_uniform(*self.scale_range, g) + _uniform(-1, 1, g) * _log_uniform(
            *self.scale_range, g
        )
        past, future = y[: self.context_length].clone(), y[self.context_length :].clone()
        if float(torch.rand((), generator=g)) < self.short_context_prob:
            keep = int(
                torch.randint(
                    max(1, self.context_length // 16), self.context_length, (1,), generator=g
                )
            )
            past[: self.context_length - keep] = float("nan")
        if float(torch.rand((), generator=g)) < self.missing_prob:
            for _ in range(int(torch.randint(1, 4, (1,), generator=g))):
                width = int(torch.randint(1, max(2, self.context_length // 10), (1,), generator=g))
                start = int(torch.randint(0, self.context_length - width + 1, (1,), generator=g))
                past[start : start + width] = float("nan")
        return {"past": past.unsqueeze(0), "future": future.unsqueeze(0)}
