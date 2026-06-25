"""Base dataset and collation for signal data.

All dataset loaders subclass BaseSignalDataset. The collator handles
variable-length signals via padding.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional, Union

import torch
from torch.utils.data import Dataset


class BaseSignalDataset(Dataset):
    """Base class for all SignalKit datasets.

    Subclasses must implement:
        _load_metadata()  -- populate self.samples list
        _load_sample(idx) -- return (signal_tensor, label)

    Optionally override:
        _download()       -- download dataset to self.root

    Tags (override in subclass):
        _tags = {
            "domain": "general",
            "task": "classification",
            "num_classes": None,
            "sample_rate": None,
            "signal_length": None,  # None = variable length
        }
    """

    _tags: dict[str, Any] = {
        "domain": "general",
        "task": "classification",
        "num_classes": None,
        "sample_rate": None,
        "signal_length": None,
    }

    def __init__(
        self,
        root: Union[str, Path],
        split: str = "train",
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        download: bool = False,
    ):
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.target_transform = target_transform

        if download:
            self._download()

        self.samples: list[Any] = []
        self._load_metadata()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        signal, label = self._load_sample(idx)

        if self.transform is not None:
            signal = self.transform(signal)
        if self.target_transform is not None:
            label = self.target_transform(label)

        return {"signal": signal, "labels": label}

    def _load_metadata(self):
        """Populate self.samples with (path, label) tuples or similar."""
        raise NotImplementedError

    def _load_sample(self, idx: int) -> tuple:
        """Load and return (signal_tensor, label) for the given index."""
        raise NotImplementedError

    def _download(self):
        """Download dataset to self.root. No-op if already downloaded."""
        raise NotImplementedError


class SignalCollator:
    """Collate variable-length signals into padded batches.

    Parameters
    ----------
    pad_value: Value used for padding.
    max_length: If set, truncate/pad to this length.
    padding: "longest" pads to max length in batch,
                "max_length" pads to self.max_length,
                "none" assumes all signals are same length (stacks directly).
    """

    def __init__(
        self,
        pad_value: float = 0.0,
        max_length: Optional[int] = None,
        padding: str = "longest",
    ):
        self.pad_value = pad_value
        self.max_length = max_length
        self.padding = padding

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        signals = [item["signal"] for item in batch]
        labels = [item["labels"] for item in batch]

        # Handle labels
        if isinstance(labels[0], (int, float)):
            labels = torch.tensor(labels, dtype=torch.long)
        else:
            labels = torch.stack(labels)

        if self.padding == "none":
            signals = torch.stack(signals)
            return {"signal": signals, "labels": labels}

        # Determine target length
        lengths = [s.shape[-1] for s in signals]
        if self.padding == "max_length":
            target_len = self.max_length
        else:  # "longest"
            target_len = max(lengths)
            if self.max_length is not None:
                target_len = min(target_len, self.max_length)

        # Pad signals
        num_channels = signals[0].shape[0] if signals[0].dim() > 1 else 1
        if signals[0].dim() == 1:
            padded = torch.full((len(signals), target_len), self.pad_value)
        else:
            padded = torch.full((len(signals), num_channels, target_len), self.pad_value)

        attention_mask = torch.zeros(len(signals), target_len, dtype=torch.bool)

        for i, s in enumerate(signals):
            length = min(s.shape[-1], target_len)
            if s.dim() == 1:
                padded[i, :length] = s[:length]
            else:
                padded[i, :, :length] = s[:, :length]
            attention_mask[i, :length] = True

        return {
            "signal": padded,
            "labels": labels,
            "attention_mask": attention_mask,
            "lengths": torch.tensor(lengths, dtype=torch.long),
        }
