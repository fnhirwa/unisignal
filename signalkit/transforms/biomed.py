"""Biomedical (ECG / EEG) transforms: filtering, baseline removal, re-referencing."""

from __future__ import annotations

from functools import lru_cache
from typing import Optional, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F

from signalkit.core.registry import register_transform
from signalkit.transforms.base import Transform, resolve_sample_rate

FILTER_BACKENDS = ("auto", "scipy", "fft")


@lru_cache(maxsize=128)
def _design_sos(kind: str, order: int, cutoff: tuple, fs: float, q: float = 30.0) -> np.ndarray:
    from scipy import signal as ss

    nyq = fs / 2.0
    if any(c <= 0 or c >= nyq for c in cutoff):
        raise ValueError(f"Cutoff(s) {cutoff} must lie in (0, {nyq}) for fs={fs}")
    if kind == "notch":
        b, a = ss.iirnotch(cutoff[0], q, fs=fs)
        return ss.tf2sos(b, a)
    wn = cutoff if len(cutoff) > 1 else cutoff[0]
    return ss.butter(order, wn, btype=kind, output="sos", fs=fs)


@lru_cache(maxsize=128)
def _freq_response(sos_key: tuple, n_fft: int, zero_phase: bool) -> np.ndarray:
    from scipy import signal as ss

    sos = _design_sos(*sos_key)
    # Evaluate on the exact rfft grid (0..pi inclusive).
    w = np.linspace(0, np.pi, n_fft // 2 + 1)
    _, h = ss.sosfreqz(sos, worN=w)
    return (np.abs(h) ** 2).astype(np.complex64) if zero_phase else h.astype(np.complex64)


def _edge_pad_length(sos_key: tuple, length: int) -> int:
    """Edge-extension length: ~3 periods of the lowest cutoff, capped by the signal.

    The default filtfilt pad (3 * filter order) is far shorter than the impulse
    response of sub-Hz high-pass filters used for ECG/EEG and leaves visible
    edge transients.
    """
    kind, order, cutoff, fs = sos_key[:4]
    default = 3 * (2 * (order if kind != "notch" else 1) + 1)
    periods = int(round(3 * fs / min(cutoff)))
    return max(0, min(length - 1, max(default, periods)))


def _even_extend(x: torch.Tensor, pad: int) -> torch.Tensor:
    """Mirror (scipy padtype='even') extension along the last axis.

    With the long pads used here, odd extension (scipy's default) mirrors
    around the end value and injects a large step that leaks through the
    long tail of sub-Hz high-pass sections; even extension avoids it.
    """
    if pad == 0:
        return x
    left = x[..., 1 : pad + 1].flip(-1)
    right = x[..., -pad - 1 : -1].flip(-1)
    return torch.cat([left, x, right], dim=-1)


def _fft_filter(x: torch.Tensor, sos_key: tuple, zero_phase: bool) -> torch.Tensor:
    t = x.shape[-1]
    pad = _edge_pad_length(sos_key, t)
    flat = _even_extend(x.reshape(-1, t).float(), pad)
    n = flat.shape[-1]
    n_fft = 1 << (n - 1).bit_length()
    h = torch.from_numpy(_freq_response(sos_key, n_fft, zero_phase)).to(x.device)
    spec = torch.fft.rfft(flat, n=n_fft)
    out = torch.fft.irfft(spec * h, n=n_fft)[..., pad : pad + t]
    return out.reshape(x.shape).to(x.dtype)


def _scipy_filter(x: torch.Tensor, sos_key: tuple, zero_phase: bool) -> torch.Tensor:
    from scipy import signal as ss

    sos = _design_sos(*sos_key)
    arr = x.detach().cpu().numpy()
    if zero_phase:
        padlen = _edge_pad_length(sos_key, arr.shape[-1])
        out = ss.sosfiltfilt(sos, arr, axis=-1, padtype="even", padlen=padlen)
    else:
        out = ss.sosfilt(sos, arr, axis=-1)
    return torch.from_numpy(np.ascontiguousarray(out, dtype=arr.dtype)).to(x.device)


class _IIRFilter(Transform):
    """Shared machinery for Butterworth / notch IIR filters."""

    kind: str = ""

    def __init__(
        self,
        sample_rate: Optional[float],
        order: int,
        zero_phase: bool,
        backend: str,
    ):
        if backend not in FILTER_BACKENDS:
            raise ValueError(f"backend must be one of {FILTER_BACKENDS}")
        self.sample_rate = sample_rate
        self.order = order
        self.zero_phase = zero_phase
        self.backend = backend

    def _cutoff(self) -> tuple:
        raise NotImplementedError

    def _sos_key(self, fs: float) -> tuple:
        return (self.kind, self.order, self._cutoff(), fs)

    def apply(self, x, metadata=None):
        fs = resolve_sample_rate(self.sample_rate, metadata, type(self).__name__)
        key = self._sos_key(fs)
        _design_sos(*key)  # validate early with a clear error
        backend = self.backend
        if backend == "auto":
            backend = "fft" if x.device.type != "cpu" else "scipy"
        if backend == "fft":
            return _fft_filter(x, key, self.zero_phase)
        return _scipy_filter(x, key, self.zero_phase)


@register_transform("bandpass_filter", domains=["biomedical", "audio"])
class BandpassFilter(_IIRFilter):
    """Butterworth band-pass (zero-phase by default)."""

    kind = "bandpass"

    def __init__(
        self,
        low: float,
        high: float,
        order: int = 4,
        sample_rate: Optional[float] = None,
        zero_phase: bool = True,
        backend: str = "auto",
    ):
        if not low < high:
            raise ValueError("low must be < high")
        super().__init__(sample_rate, order, zero_phase, backend)
        self.low = low
        self.high = high

    def _cutoff(self):
        return (float(self.low), float(self.high))


@register_transform("highpass_filter", domains=["biomedical", "audio"])
class HighpassFilter(_IIRFilter):
    kind = "highpass"

    def __init__(
        self,
        cutoff: float,
        order: int = 4,
        sample_rate: Optional[float] = None,
        zero_phase: bool = True,
        backend: str = "auto",
    ):
        super().__init__(sample_rate, order, zero_phase, backend)
        self.cutoff = cutoff

    def _cutoff(self):
        return (float(self.cutoff),)


@register_transform("lowpass_filter", domains=["biomedical", "audio"])
class LowpassFilter(HighpassFilter):
    kind = "lowpass"


@register_transform("notch_filter", domains=["biomedical"])
class NotchFilter(_IIRFilter):
    """IIR notch for powerline interference (50/60 Hz)."""

    kind = "notch"

    def __init__(
        self,
        freq: float = 50.0,
        q: float = 30.0,
        sample_rate: Optional[float] = None,
        zero_phase: bool = True,
        backend: str = "auto",
    ):
        super().__init__(sample_rate, 2, zero_phase, backend)
        self.freq = freq
        self.q = q

    def _cutoff(self):
        return (float(self.freq),)

    def _sos_key(self, fs):
        return (self.kind, self.order, self._cutoff(), fs, float(self.q))


def _median_filter_torch(x: torch.Tensor, width: int) -> torch.Tensor:
    half = width // 2
    shape = x.shape
    flat = F.pad(x.reshape(-1, 1, shape[-1]), (half, half), mode="replicate").squeeze(1)
    return flat.unfold(-1, width, 1).median(dim=-1).values.reshape(shape)


def _median_filter(x: torch.Tensor, width: int) -> torch.Tensor:
    width = max(1, width | 1)  # odd
    if x.device.type == "cpu":
        from scipy.ndimage import median_filter

        arr = x.detach().numpy()
        size = [1] * (arr.ndim - 1) + [width]
        return torch.from_numpy(median_filter(arr, size=size, mode="nearest"))
    return _median_filter_torch(x, width)


@register_transform("baseline_wander_removal", domains=["biomedical"])
class BaselineWanderRemoval(Transform):
    """Remove ECG baseline drift.

    Methods:
        "median":   subtract a two-stage median-filter baseline (200 ms then
                    600 ms windows), the classic morphology-preserving approach.
        "highpass": zero-phase Butterworth high-pass at ``cutoff`` Hz.
    """

    def __init__(
        self,
        method: str = "median",
        sample_rate: Optional[float] = None,
        windows_ms: Sequence[float] = (200.0, 600.0),
        cutoff: float = 0.5,
    ):
        if method not in ("median", "highpass"):
            raise ValueError("method must be 'median' or 'highpass'")
        self.method = method
        self.sample_rate = sample_rate
        self.windows_ms = tuple(float(w) for w in windows_ms)
        self.cutoff = cutoff

    def apply(self, x, metadata=None):
        fs = resolve_sample_rate(self.sample_rate, metadata, "BaselineWanderRemoval")
        if self.method == "highpass":
            return HighpassFilter(self.cutoff, order=2, sample_rate=fs).apply(x)
        baseline = x
        for ms in self.windows_ms:
            baseline = _median_filter(baseline, int(round(ms * fs / 1000.0)))
        return x - baseline


@register_transform("reference_electrode", domains=["biomedical"])
class ReferenceElectrode(Transform):
    """Re-reference multichannel EEG along the channel axis (``-2``).

    Methods:
        "average":  common average reference (subtract channel mean).
        "channel":  subtract a single reference channel (index or name).
        "bipolar":  derive channels ``a - b`` for each pair in ``pairs``.
    """

    def __init__(
        self,
        method: str = "average",
        ref_channel: Optional[Union[int, str]] = None,
        pairs: Optional[Sequence[tuple[Union[int, str], Union[int, str]]]] = None,
        drop_ref: bool = False,
    ):
        if method not in ("average", "channel", "bipolar"):
            raise ValueError("method must be 'average', 'channel' or 'bipolar'")
        if method == "channel" and ref_channel is None:
            raise ValueError("method='channel' requires ref_channel")
        if method == "bipolar" and not pairs:
            raise ValueError("method='bipolar' requires pairs")
        self.method = method
        self.ref_channel = ref_channel
        self.pairs = [tuple(p) for p in pairs] if pairs else None
        self.drop_ref = drop_ref

    @staticmethod
    def _index(ch: Union[int, str], metadata) -> int:
        if isinstance(ch, int):
            return ch
        names = metadata.channel_names if metadata is not None else None
        if not names or ch not in names:
            raise ValueError(f"Channel '{ch}' not found; channel_names={names}")
        return names.index(ch)

    def apply(self, x, metadata=None):
        if self.method == "average":
            return x - x.mean(dim=-2, keepdim=True)
        if self.method == "channel":
            idx = self._index(self.ref_channel, metadata)
            out = x - x[..., idx : idx + 1, :]
            if self.drop_ref:
                keep = [i for i in range(x.shape[-2]) if i != idx]
                out = out[..., keep, :]
            return out
        a = torch.tensor([self._index(p[0], metadata) for p in self.pairs], device=x.device)
        b = torch.tensor([self._index(p[1], metadata) for p in self.pairs], device=x.device)
        return x.index_select(-2, a) - x.index_select(-2, b)

    def update_metadata(self, metadata, out):
        names = metadata.channel_names
        if self.method == "bipolar":
            metadata.channel_names = [
                f"{p[0] if isinstance(p[0], str) else (names[p[0]] if names else p[0])}-"
                f"{p[1] if isinstance(p[1], str) else (names[p[1]] if names else p[1])}"
                for p in self.pairs
            ]
        elif self.method == "channel" and self.drop_ref and names:
            idx = self._index(self.ref_channel, metadata)
            metadata.channel_names = [n for i, n in enumerate(names) if i != idx]
        metadata.num_channels = out.shape[-2]
        return metadata
