"""Base dataset classes for signal data.

All dataset loaders subclass `BaseSignalDataset`. Collation lives in
`signalkit.data.collators` (re-exported here for backwards compatibility).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, ClassVar, Optional, Sequence, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from signalkit.core.signal import SignalData, SignalMetadata
from signalkit.core.tags import TagMixin
from signalkit.data.collators import SignalCollator  # noqa: F401  (re-export)


class BaseSignalDataset(Dataset, TagMixin):
    """Base class for all SignalKit datasets.

    Subclasses must implement:
        _load_metadata()  -- populate ``self.samples``
        _load_sample(idx) -- return ``(signal_tensor, label)``

    Optionally override:
        _download()       -- fetch the dataset into ``self.root``
        get_labels()      -- labels for every sample without loading signals
                             (used for class weights / balanced sampling)

    If ``return_signal_data=True``, ``signal`` is wrapped in `SignalData`
    built from `signal_metadata()` before transforms run, so transforms can
    read the sample rate etc.; the collator unwraps it.
    """

    _tags: ClassVar[dict[str, Any]] = {
        "domain": "general",
        "task": "classification",
        "num_classes": None,
        "sample_rate": None,
        "signal_length": None,
    }

    classes: Optional[list[str]] = None

    def __init__(
        self,
        root: Union[str, Path],
        split: str = "train",
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        download: bool = False,
        return_signal_data: bool = False,
    ):
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        self.return_signal_data = return_signal_data

        if download:
            self._download()

        self.samples: list[Any] = []
        self._load_metadata()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        signal, label = self._load_sample(idx)
        if self.return_signal_data and not isinstance(signal, SignalData):
            signal = SignalData(signal, self.signal_metadata(signal))
        if self.transform is not None:
            signal = self.transform(signal)
        if self.target_transform is not None:
            label = self.target_transform(label)
        return {"signal": signal, "labels": label}

    # ----------------------------------------------------------- hooks
    def _load_metadata(self):
        raise NotImplementedError

    def _load_sample(self, idx: int) -> tuple:
        raise NotImplementedError

    def _download(self):
        raise NotImplementedError(f"{type(self).__name__} does not support download=True")

    # ----------------------------------------------------------- helpers
    @property
    def num_classes(self) -> Optional[int]:
        if self.classes is not None:
            return len(self.classes)
        return self.get_tag("num_classes")

    def signal_metadata(self, signal: Optional[torch.Tensor] = None) -> SignalMetadata:
        tags = self.get_tags()
        sr = tags.get("sample_rate")
        is_complex = tags.get("input_type") == "complex"
        meta = SignalMetadata(sample_rate=sr, domain=tags.get("domain"), is_complex=is_complex)
        if signal is not None:
            meta.num_channels = signal.shape[0]
            n = signal.shape[-2] if is_complex else signal.shape[-1]
            meta.duration_seconds = n / sr if sr else None
        return meta

    def get_labels(self) -> list[Any]:
        """Labels for all samples. Default loads every sample; override when cheap."""
        return [self._load_sample(i)[1] for i in range(len(self))]

    def class_weights(self, smoothing: float = 0.0) -> torch.Tensor:
        """Inverse-frequency class weights (single-label) normalised to mean 1."""
        labels = np.asarray(self.get_labels())
        k = self.num_classes or int(labels.max()) + 1
        counts = np.bincount(labels, minlength=k).astype(np.float64) + smoothing
        w = np.where(counts > 0, counts.sum() / (k * np.maximum(counts, 1e-12)), 0.0)
        return torch.tensor(w / w[counts > 0].mean(), dtype=torch.float32)

    def sample_weights(self) -> torch.Tensor:
        """Per-sample weights for ``WeightedRandomSampler`` (class-balanced)."""
        cw = self.class_weights()
        return cw[torch.as_tensor(self.get_labels(), dtype=torch.long)]


class TensorSignalDataset(BaseSignalDataset):
    """In-memory dataset from arrays/tensors (or lists of ragged tensors).

    >>> ds = TensorSignalDataset(x, y, sample_rate=500, domain="biomedical")
    """

    def __init__(
        self,
        signals: Union[torch.Tensor, np.ndarray, Sequence[torch.Tensor]],
        labels: Optional[Union[torch.Tensor, np.ndarray, Sequence[Any]]] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        sample_rate: Optional[float] = None,
        domain: str = "general",
        classes: Optional[list[str]] = None,
        return_signal_data: bool = False,
        is_complex: bool = False,
    ):
        if isinstance(signals, np.ndarray):
            signals = torch.from_numpy(signals)
        if labels is not None and isinstance(labels, np.ndarray):
            labels = torch.from_numpy(labels)
        if labels is not None and len(labels) != len(signals):
            raise ValueError(f"{len(signals)} signals but {len(labels)} labels")
        self._signals = signals
        self._labels = labels
        self.classes = classes
        self.set_tags(sample_rate=sample_rate, domain=domain)
        if is_complex:
            self.set_tags(input_type="complex")
        if isinstance(signals, torch.Tensor):
            self.set_tags(signal_length=int(signals.shape[-2 if is_complex else -1]))
        super().__init__(
            root=".",
            transform=transform,
            target_transform=target_transform,
            return_signal_data=return_signal_data,
        )

    def _load_metadata(self):
        self.samples = list(range(len(self._signals)))

    def _label(self, idx):
        if self._labels is None:
            return None
        y = self._labels[idx]
        if isinstance(y, torch.Tensor) and y.ndim == 0:
            y = y.item()
        return y

    def _load_sample(self, idx):
        x = self._signals[idx]
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x)
        return x.float() if not x.is_floating_point() else x, self._label(idx)

    def get_labels(self):
        return [self._label(i) for i in range(len(self))]


class SyntheticSignalDataset(BaseSignalDataset):
    """Deterministic synthetic classification data (sum of class-specific tones + noise).

    Class ``k`` has a dominant frequency ``base_freq * (k + 1)``. Useful for
    smoke tests, benchmarking and examples without any download.
    """

    _tags = {"domain": "general", "task": "classification"}

    def __init__(
        self,
        num_samples: int = 256,
        num_classes: int = 4,
        num_channels: int = 1,
        length: int = 512,
        sample_rate: float = 100.0,
        base_freq: float = 2.0,
        noise_std: float = 0.3,
        seed: int = 0,
        transform: Optional[Callable] = None,
        return_signal_data: bool = False,
    ):
        self.num_samples = num_samples
        self._num_classes = num_classes
        self.num_channels = num_channels
        self.length = length
        self.sample_rate = sample_rate
        self.base_freq = base_freq
        self.noise_std = noise_std
        self.seed = seed
        self.classes = [f"class_{k}" for k in range(num_classes)]
        self.set_tags(num_classes=num_classes, sample_rate=sample_rate, signal_length=length)
        super().__init__(root=".", transform=transform, return_signal_data=return_signal_data)

    def _load_metadata(self):
        self.samples = list(range(self.num_samples))

    def _load_sample(self, idx):
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + idx)
        label = idx % self._num_classes
        t = torch.arange(self.length) / self.sample_rate
        freq = self.base_freq * (label + 1)
        phase = torch.rand(self.num_channels, 1, generator=g) * 2 * math.pi
        x = torch.sin(2 * math.pi * freq * t + phase)
        x = x + self.noise_std * torch.randn(self.num_channels, self.length, generator=g)
        return x, label

    def get_labels(self):
        return [i % self._num_classes for i in range(self.num_samples)]


class WindowedForecastingDataset(Dataset, TagMixin):
    """Sliding (past, future) windows over long multivariate series.

    Args:
        series: ``(channels, time)`` tensor, or a list of them.
        context_length: length of the ``past`` window.
        prediction_length: length of the ``future`` window.
        stride: step between consecutive windows.
    """

    _tags = {"task": "forecasting", "domain": "general"}

    def __init__(
        self,
        series: Union[torch.Tensor, Sequence[torch.Tensor]],
        context_length: int,
        prediction_length: int,
        stride: int = 1,
        transform: Optional[Callable] = None,
    ):
        if isinstance(series, (torch.Tensor, np.ndarray)):
            series = [series]
        self.series = [torch.as_tensor(s, dtype=torch.float32) for s in series]
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.stride = stride
        self.transform = transform
        window = context_length + prediction_length
        self._index: list[tuple[int, int]] = []
        for si, s in enumerate(self.series):
            if s.dim() != 2:
                raise ValueError("Each series must be (channels, time)")
            for start in range(0, s.shape[-1] - window + 1, stride):
                self._index.append((si, start))
        if not self._index:
            raise ValueError("No windows: series shorter than context + prediction length")

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        si, start = self._index[idx]
        s = self.series[si]
        mid = start + self.context_length
        past = s[:, start:mid]
        future = s[:, mid : mid + self.prediction_length]
        if self.transform is not None:
            past = self.transform(past)
        return {"past": past, "future": future}
