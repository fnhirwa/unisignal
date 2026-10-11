"""RF modulation recognition datasets.

* `RadioML2016Dataset` -- DeepSig RML2016.10a/b (pickle; 11 or 10
  modulations, SNR -20..18 dB, 128 complex samples).
* `RadioML2018Dataset` -- DeepSig RadioML 2018.01A (HDF5; 24 modulations,
  1024 samples). Needs ``h5py``.
* `SyntheticModulationDataset` -- on-the-fly digital modulations with pulse
  shaping, carrier offsets and AWGN; no download required.

All return interleaved IQ tensors of shape ``(1, T, 2)``.
"""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

import numpy as np
import torch

from signalkit.core.imports import is_module_available
from signalkit.core.registry import register_dataset
from signalkit.data.signal_dataset import BaseSignalDataset

SPLITS = ("train", "val", "test")


class _NumpyOnlyUnpickler(pickle.Unpickler):
    """Unpickler restricted to numpy arrays/dtypes and builtin containers.

    The RadioML 2016 files are pickles; refusing every other global makes
    loading a tampered file unable to execute code.
    """

    ALLOWED = {
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
    }

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Refusing to unpickle global {module}.{name}")


def _split_indices(n: int, split: str, fractions: Sequence[float], seed: int) -> np.ndarray:
    perm = np.random.default_rng(seed).permutation(n)
    bounds = np.round(np.cumsum(fractions) * n).astype(int)
    start = 0 if split == "train" else bounds[SPLITS.index(split) - 1]
    end = bounds[SPLITS.index(split)]
    return np.sort(perm[start:end])


@register_dataset("radioml2016", domains=["rf"], tasks=["classification"])
class RadioML2016Dataset(BaseSignalDataset):
    """DeepSig RML2016.10a / 10b.

    Each (modulation, SNR) group is split independently and deterministically
    so every split covers all SNRs. ``min_snr`` filters low-SNR examples.
    The SNR of every sample is returned under ``"snr"`` for per-SNR metrics.
    """

    _tags = {
        "domain": "rf",
        "task": "classification",
        "input_type": "complex",
        "signal_length": 128,
    }

    def __init__(
        self,
        root: Union[str, Path],
        split: str = "train",
        transform: Optional[Callable] = None,
        filename: str = "RML2016.10a_dict.pkl",
        fractions: Sequence[float] = (0.7, 0.1, 0.2),
        min_snr: Optional[int] = None,
        seed: int = 2016,
        return_signal_data: bool = False,
    ):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        self.filename = filename
        self.fractions = tuple(fractions)
        self.min_snr = min_snr
        self.seed = seed
        super().__init__(root, split, transform, None, False, return_signal_data)

    def _load_metadata(self):
        path = self.root / self.filename
        if not path.exists():
            raise FileNotFoundError(f"{path} not found (download it from deepsig.ai)")
        with open(path, "rb") as f:
            data = _NumpyOnlyUnpickler(f, encoding="latin1").load()
        mods = sorted({k[0] for k in data})
        self.classes = [m.decode() if isinstance(m, bytes) else str(m) for m in mods]
        xs, ys, snrs = [], [], []
        for (mod, snr), arr in sorted(data.items()):
            if self.min_snr is not None and snr < self.min_snr:
                continue
            group_seed = self.seed + 1000 * mods.index(mod) + int(snr) + 100
            idx = _split_indices(len(arr), self.split, self.fractions, group_seed)
            xs.append(np.asarray(arr)[idx])
            ys += [mods.index(mod)] * len(idx)
            snrs += [int(snr)] * len(idx)
        x = np.concatenate(xs).astype(np.float32)  # (N, 2, T)
        self._x = torch.from_numpy(x).transpose(1, 2).unsqueeze(1).contiguous()  # (N,1,T,2)
        self._y = ys
        self._snr = snrs
        self.samples = list(range(len(ys)))
        self.set_tags(num_classes=len(self.classes), signal_length=int(x.shape[-1]))

    def _load_sample(self, idx):
        return self._x[idx], self._y[idx]

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        item["snr"] = self._snr[idx]
        return item

    def get_labels(self):
        return list(self._y)


@register_dataset("radioml2018", domains=["rf"], tasks=["classification"])
class RadioML2018Dataset(BaseSignalDataset):
    """DeepSig RadioML 2018.01A (``GOLD_XYZ_OSC.0001_1024.hdf5``), read lazily.

    The HDF5 file is opened per worker process on first access, so it is
    safe with multi-worker DataLoaders.
    """

    _tags = {
        "domain": "rf",
        "task": "classification",
        "input_type": "complex",
        "num_classes": 24,
        "signal_length": 1024,
    }

    CLASSES = [
        "OOK", "4ASK", "8ASK", "BPSK", "QPSK", "8PSK", "16PSK", "32PSK", "16APSK", "32APSK",
        "64APSK", "128APSK", "16QAM", "32QAM", "64QAM", "128QAM", "256QAM", "AM-SSB-WC",
        "AM-SSB-SC", "AM-DSB-WC", "AM-DSB-SC", "FM", "GMSK", "OQPSK",
    ]  # fmt: skip

    def __init__(
        self,
        root: Union[str, Path],
        split: str = "train",
        transform: Optional[Callable] = None,
        filename: str = "GOLD_XYZ_OSC.0001_1024.hdf5",
        fractions: Sequence[float] = (0.7, 0.1, 0.2),
        min_snr: Optional[int] = None,
        seed: int = 2018,
        return_signal_data: bool = False,
    ):
        if not is_module_available("h5py"):
            raise ImportError("RadioML2018Dataset requires h5py (pip install h5py)")
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        self.filename = filename
        self.fractions = tuple(fractions)
        self.min_snr = min_snr
        self.seed = seed
        self._h5 = None
        super().__init__(root, split, transform, None, False, return_signal_data)

    def _open(self):
        if self._h5 is None:
            import h5py

            self._h5 = h5py.File(self.root / self.filename, "r")
        return self._h5

    def _load_metadata(self):
        import h5py

        path = self.root / self.filename
        if not path.exists():
            raise FileNotFoundError(f"{path} not found (download it from deepsig.ai)")
        with h5py.File(path, "r") as f:
            y = np.asarray(f["Y"]).argmax(-1)
            z = np.asarray(f["Z"]).reshape(-1).astype(int)
        keep = np.arange(len(y)) if self.min_snr is None else np.flatnonzero(z >= self.min_snr)
        idx = keep[_split_indices(len(keep), self.split, self.fractions, self.seed)]
        self.classes = list(self.CLASSES)
        self.samples = idx.tolist()
        self._y = y[idx].tolist()
        self._snr = z[idx].tolist()

    def _load_sample(self, i):
        x = torch.from_numpy(np.asarray(self._open()["X"][self.samples[i]], np.float32))
        return x.unsqueeze(0), self._y[i]  # (1, 1024, 2)

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        item["snr"] = self._snr[idx]
        return item

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5"] = None  # h5py handles cannot cross process boundaries
        return state

    def get_labels(self):
        return list(self._y)


# ------------------------------------------------------------- synthetic


def _constellation(name: str) -> torch.Tensor:
    if name == "BPSK":
        pts = torch.tensor([1.0, -1.0], dtype=torch.cfloat)
    elif name == "OOK":
        pts = torch.tensor([0.0, math.sqrt(2)], dtype=torch.cfloat)
    elif name.endswith("PSK"):
        m = {"QPSK": 4, "8PSK": 8, "16PSK": 16}[name]
        pts = torch.exp(1j * (2 * math.pi * torch.arange(m) / m + math.pi / m))
    elif name.endswith("PAM"):
        m = int(name[:-3])
        pts = torch.arange(-(m - 1), m, 2, dtype=torch.float32).to(torch.cfloat)
    elif name.endswith("QAM"):
        m = int(name[:-3])
        side = int(math.isqrt(m))
        lv = torch.arange(-(side - 1), side, 2, dtype=torch.float32)
        pts = (lv[:, None] + 1j * lv[None, :]).reshape(-1)
    else:
        raise ValueError(f"Unknown modulation {name}")
    pts = pts.to(torch.cfloat)
    return pts / pts.abs().pow(2).mean().sqrt()


def rrc_taps(beta: float, sps: int, span: int) -> torch.Tensor:
    """Root-raised-cosine filter taps (unit energy)."""
    t = torch.arange(-span * sps // 2, span * sps // 2 + 1, dtype=torch.float64) / sps
    taps = torch.empty_like(t)
    for i, ti in enumerate(t.tolist()):
        if abs(ti) < 1e-12:
            taps[i] = 1 - beta + 4 * beta / math.pi
        elif beta > 0 and abs(abs(ti) - 1 / (4 * beta)) < 1e-9:
            taps[i] = (beta / math.sqrt(2)) * (
                (1 + 2 / math.pi) * math.sin(math.pi / (4 * beta))
                + (1 - 2 / math.pi) * math.cos(math.pi / (4 * beta))
            )
        else:
            num = math.sin(math.pi * ti * (1 - beta)) + 4 * beta * ti * math.cos(
                math.pi * ti * (1 + beta)
            )
            taps[i] = num / (math.pi * ti * (1 - (4 * beta * ti) ** 2))
    return (taps / taps.norm()).float()


@register_dataset("synthetic_modulation", domains=["rf"], tasks=["classification"])
class SyntheticModulationDataset(BaseSignalDataset):
    """Deterministic synthetic digital-modulation dataset.

    Each sample: random symbols -> RRC pulse shaping -> random phase and
    carrier frequency offset -> AWGN at an SNR drawn from ``snr_range``.
    Sample ``i`` is reproducible from ``(seed, i)``.
    """

    _tags = {"domain": "rf", "task": "classification", "input_type": "complex"}

    DEFAULT_MODS = ("BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "4PAM", "OOK")

    def __init__(
        self,
        num_samples: int = 1024,
        length: int = 1024,
        modulations: Sequence[str] = DEFAULT_MODS,
        samples_per_symbol: int = 8,
        rolloff: float = 0.35,
        snr_range: tuple[float, float] = (0.0, 20.0),
        max_freq_offset: float = 0.005,
        seed: int = 0,
        transform: Optional[Callable] = None,
        return_signal_data: bool = False,
    ):
        self.num_samples = num_samples
        self.length = length
        self.modulations = list(modulations)
        self.samples_per_symbol = samples_per_symbol
        self.rolloff = rolloff
        self.snr_range = snr_range
        self.max_freq_offset = max_freq_offset
        self.seed = seed
        self.classes = list(self.modulations)
        self._constellations = [_constellation(m) for m in self.modulations]
        self._taps = rrc_taps(rolloff, samples_per_symbol, span=8)
        self.set_tags(num_classes=len(self.classes), signal_length=length)
        super().__init__(root=".", transform=transform, return_signal_data=return_signal_data)

    def _load_metadata(self):
        self.samples = list(range(self.num_samples))

    def _load_sample(self, idx):
        g = torch.Generator().manual_seed(self.seed * 7_919 + idx)
        label = idx % len(self.modulations)
        const = self._constellations[label]
        sps = self.samples_per_symbol
        n_sym = self.length // sps + len(self._taps) // sps + 2
        sym = const[torch.randint(len(const), (n_sym,), generator=g)]
        up = torch.zeros(n_sym * sps, dtype=torch.cfloat)
        up[::sps] = sym
        k = self._taps.flip(0).view(1, 1, -1)
        re = torch.nn.functional.conv1d(up.real.view(1, 1, -1), k, padding="same")
        im = torch.nn.functional.conv1d(up.imag.view(1, 1, -1), k, padding="same")
        z = torch.complex(re, im).view(-1)
        start = int(torch.randint(0, len(z) - self.length + 1, (), generator=g))
        z = z[start : start + self.length]
        z = z / z.abs().pow(2).mean().sqrt().clamp_min(1e-8)
        n = torch.arange(self.length, dtype=torch.float32)
        fo = (torch.rand((), generator=g) * 2 - 1) * self.max_freq_offset
        ph = torch.rand((), generator=g) * 2 * math.pi
        z = z * torch.polar(torch.ones(self.length), 2 * math.pi * fo * n + ph)
        lo, hi = self.snr_range
        snr = lo + (hi - lo) * torch.rand((), generator=g)
        sigma = (10 ** (-snr / 10) / 2).sqrt()
        noise = torch.complex(
            torch.randn(self.length, generator=g), torch.randn(self.length, generator=g)
        )
        z = z + sigma * noise
        return torch.view_as_real(z).unsqueeze(0).contiguous(), label

    def get_labels(self):
        return [i % len(self.modulations) for i in range(self.num_samples)]
