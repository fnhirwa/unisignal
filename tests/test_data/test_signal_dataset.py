"""Tests for signalkit.data."""

import torch
from torch.utils.data import DataLoader

from signalkit.data.signal_dataset import BaseSignalDataset, SignalCollator


class DummyDataset(BaseSignalDataset):
    """Concrete dataset for testing. Generates random signals."""

    _tags = {"domain": "general", "task": "classification", "num_classes": 5}

    def __init__(
        self, num_samples=20, num_channels=1, signal_length=256, variable_length=False, **kwargs
    ):
        self._num_samples = num_samples
        self._num_channels = num_channels
        self._signal_length = signal_length
        self._variable_length = variable_length
        super().__init__(root="/tmp/dummy", **kwargs)

    def _load_metadata(self):
        self.samples = list(range(self._num_samples))

    def _load_sample(self, idx):
        if self._variable_length:
            length = 128 + (idx * 37) % 384  # Varying lengths
        else:
            length = self._signal_length
        signal = torch.randn(self._num_channels, length)
        label = idx % 5
        return signal, label

    def _download(self):
        pass


# --- BaseSignalDataset Tests ---
def test_len():
    ds = DummyDataset(num_samples=50)
    assert len(ds) == 50


def test_getitem_returns_dict():
    ds = DummyDataset()
    item = ds[0]
    assert "signal" in item
    assert "labels" in item


def test_signal_shape():
    ds = DummyDataset(num_channels=3, signal_length=1000)
    item = ds[0]
    assert item["signal"].shape == (3, 1000)


def test_labels_range():
    ds = DummyDataset(num_samples=100)
    for i in range(100):
        assert 0 <= ds[i]["labels"] < 5


def test_transform_applied():
    def double(x):
        return x * 2

    ds = DummyDataset(transform=double)
    item = ds[0]
    # Can't verify exact values, but shape should be preserved
    assert item["signal"].shape[0] == 1


def test_target_transform():
    ds = DummyDataset(target_transform=lambda y: y + 100)
    assert ds[0]["labels"] >= 100


def test_splits():
    ds_train = DummyDataset(split="train")
    ds_val = DummyDataset(split="val")
    assert ds_train.split == "train"
    assert ds_val.split == "val"


# --- SignalCollator Tests ---
def test_fixed_length_stacking():
    """All same length: should stack without padding."""
    collator = SignalCollator(padding="none")
    batch = [
        {"signal": torch.randn(1, 256), "labels": 0},
        {"signal": torch.randn(1, 256), "labels": 1},
    ]
    out = collator(batch)
    assert out["signal"].shape == (2, 1, 256)
    assert out["labels"].shape == (2,)


def test_variable_length_padding():
    """Different lengths: should pad to longest."""
    collator = SignalCollator(padding="longest")
    batch = [
        {"signal": torch.randn(1, 100), "labels": 0},
        {"signal": torch.randn(1, 200), "labels": 1},
        {"signal": torch.randn(1, 150), "labels": 2},
    ]
    out = collator(batch)
    assert out["signal"].shape == (3, 1, 200)
    assert out["attention_mask"].shape == (3, 200)


def test_attention_mask_correctness():
    collator = SignalCollator(padding="longest")
    batch = [
        {"signal": torch.randn(1, 100), "labels": 0},
        {"signal": torch.randn(1, 200), "labels": 1},
    ]
    out = collator(batch)
    # First signal: 100 True, 100 False
    assert out["attention_mask"][0, :100].all()
    assert not out["attention_mask"][0, 100:].any()
    # Second signal: all True
    assert out["attention_mask"][1, :200].all()


def test_max_length_truncation():
    collator = SignalCollator(padding="max_length", max_length=64)
    batch = [
        {"signal": torch.randn(1, 1000), "labels": 0},
        {"signal": torch.randn(1, 500), "labels": 1},
    ]
    out = collator(batch)
    assert out["signal"].shape == (2, 1, 64)


def test_longest_with_max_length_cap():
    collator = SignalCollator(padding="longest", max_length=150)
    batch = [
        {"signal": torch.randn(1, 100), "labels": 0},
        {"signal": torch.randn(1, 200), "labels": 1},
    ]
    out = collator(batch)
    assert out["signal"].shape == (2, 1, 150)


def test_pad_value():
    collator = SignalCollator(padding="longest", pad_value=-1.0)
    batch = [
        {"signal": torch.zeros(1, 50), "labels": 0},
        {"signal": torch.zeros(1, 100), "labels": 1},
    ]
    out = collator(batch)
    # Padded region should be -1
    assert (out["signal"][0, :, 50:] == -1.0).all()


def test_lengths_returned():
    collator = SignalCollator(padding="longest")
    batch = [
        {"signal": torch.randn(1, 80), "labels": 0},
        {"signal": torch.randn(1, 120), "labels": 1},
    ]
    out = collator(batch)
    assert "lengths" in out
    assert out["lengths"][0] == 80
    assert out["lengths"][1] == 120


def test_multichannel_padding():
    collator = SignalCollator(padding="longest")
    batch = [
        {"signal": torch.randn(3, 100), "labels": 0},
        {"signal": torch.randn(3, 200), "labels": 1},
    ]
    out = collator(batch)
    assert out["signal"].shape == (2, 3, 200)


# --- DataLoader Integration Tests ---


def test_basic_dataloader():
    ds = DummyDataset(num_samples=16, signal_length=128)
    collator = SignalCollator(padding="none")
    loader = DataLoader(ds, batch_size=4, collate_fn=collator)

    batch = next(iter(loader))
    assert batch["signal"].shape == (4, 1, 128)
    assert batch["labels"].shape == (4,)


def test_variable_length_dataloader():
    ds = DummyDataset(num_samples=16, variable_length=True)
    collator = SignalCollator(padding="longest")
    loader = DataLoader(ds, batch_size=4, collate_fn=collator)

    batch = next(iter(loader))
    assert batch["signal"].ndim == 3  # (batch, channels, padded_time)
    assert batch["attention_mask"].ndim == 2


def test_full_epoch_iteration():
    ds = DummyDataset(num_samples=20, signal_length=64)
    collator = SignalCollator(padding="none")
    loader = DataLoader(ds, batch_size=8, collate_fn=collator, drop_last=False)

    total_samples = 0
    for batch in loader:
        total_samples += batch["signal"].shape[0]
    assert total_samples == 20
