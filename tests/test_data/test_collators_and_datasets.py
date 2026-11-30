"""Tests for the vectorized collator and built-in datasets."""

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from unisignal.core.signal import SignalData, SignalMetadata
from unisignal.data import (
    SignalCollator,
    SyntheticSignalDataset,
    TensorSignalDataset,
    WindowedForecastingDataset,
    collate_values,
    default_collator,
)
from unisignal.transforms import Resample


def test_collator_complex_layout_pads_time_axis():
    batch = [
        {"signal": torch.randn(2, 10, 2), "labels": 0},
        {"signal": torch.randn(2, 6, 2), "labels": 1},
    ]
    out = SignalCollator(complex_input=True)(batch)
    assert out["signal"].shape == (2, 2, 10, 2)
    assert out["attention_mask"].tolist()[1] == [True] * 6 + [False] * 4
    assert (out["signal"][1, :, 6:] == 0).all()


def test_collator_spectrogram_pads_frames():
    batch = [{"signal": torch.randn(1, 64, 30)}, {"signal": torch.randn(1, 64, 20)}]
    out = SignalCollator()(batch)
    assert out["signal"].shape == (2, 1, 64, 30)


def test_collator_pad_to_multiple_and_max_length_pad():
    batch = [{"signal": torch.randn(1, 13)}, {"signal": torch.randn(1, 7)}]
    assert SignalCollator(pad_to_multiple_of=8)(batch)["signal"].shape[-1] == 16
    out = SignalCollator(padding="max_length", max_length=20)(batch)
    assert out["signal"].shape[-1] == 20
    assert out["attention_mask"].sum(-1).tolist() == [13, 7]


def test_collator_validation():
    with pytest.raises(ValueError):
        SignalCollator(padding="bucket")
    with pytest.raises(ValueError):
        SignalCollator(padding="max_length")
    with pytest.raises(ValueError):
        SignalCollator()([])


def test_collator_multilabel_extra_keys_and_signaldata():
    batch = [
        {
            "signal": SignalData(torch.randn(1, 5), SignalMetadata()),
            "labels": torch.tensor([1.0, 0.0, 1.0]),
            "record_id": "a",
            "weight": 0.5,
            "targets": {"boxes": torch.zeros(2, 2), "labels": torch.zeros(2)},
        },
        {
            "signal": SignalData(torch.randn(1, 5), SignalMetadata()),
            "labels": torch.tensor([0.0, 1.0, 0.0]),
            "record_id": "b",
            "weight": 1.5,
            "targets": {"boxes": torch.zeros(1, 2), "labels": torch.zeros(1)},
        },
    ]
    out = SignalCollator(padding="none")(batch)
    assert out["signal"].shape == (2, 1, 5)
    assert out["labels"].shape == (2, 3)
    assert out["record_id"] == ["a", "b"]
    assert out["weight"].dtype == torch.float32
    assert isinstance(out["targets"], list) and len(out["targets"]) == 2


def test_collate_values_variants():
    assert collate_values([None, None]) is None
    assert collate_values([True, False]).dtype == torch.bool
    ragged = collate_values([torch.zeros(2), torch.zeros(3)])
    assert isinstance(ragged, list)
    nested = collate_values([{"a": 1}, {"a": 2}])
    assert nested["a"].tolist() == [1, 2]


def test_default_collator_keys():
    assert default_collator("forecasting").signal_key == "past"
    assert default_collator("separation").signal_key == "mixture"
    assert default_collator("denoising").signal_key == "noisy"
    assert default_collator().padding == "longest"


def test_tensor_dataset_numpy_and_metadata():
    x = np.random.randn(10, 2, 50).astype(np.float32)
    y = np.arange(10) % 3
    ds = TensorSignalDataset(x, y, sample_rate=100, classes=["a", "b", "c"])
    item = ds[4]
    assert item["signal"].shape == (2, 50)
    assert item["labels"] == 1
    assert ds.num_classes == 3
    assert ds.get_tag("signal_length") == 50
    with pytest.raises(ValueError):
        TensorSignalDataset(x, y[:5])


def test_tensor_dataset_signal_data_and_transform():
    ds = TensorSignalDataset(
        torch.randn(4, 1, 1000),
        torch.zeros(4),
        sample_rate=1000,
        return_signal_data=True,
        transform=Resample(500),
    )
    item = ds[0]
    assert isinstance(item["signal"], SignalData)
    assert item["signal"].tensor.shape[-1] == 500
    batch = SignalCollator()([ds[0], ds[1]])
    assert batch["signal"].shape == (2, 1, 500)


def test_tensor_dataset_ragged_list():
    ds = TensorSignalDataset([torch.randn(1, 5), torch.randn(1, 9)], [0, 1])
    loader = DataLoader(ds, batch_size=2, collate_fn=SignalCollator())
    assert next(iter(loader))["signal"].shape == (2, 1, 9)


def test_tensor_dataset_complex_tag():
    ds = TensorSignalDataset(torch.randn(3, 2, 64, 2), [0, 1, 2], is_complex=True)
    assert ds.get_tag("input_type") == "complex"
    assert ds.get_tag("signal_length") == 64
    assert ds.signal_metadata(ds[0]["signal"]).is_complex


def test_class_and_sample_weights():
    ds = TensorSignalDataset(torch.randn(6, 1, 4), [0, 0, 0, 0, 1, 1])
    cw = ds.class_weights()
    assert cw[1] > cw[0]
    assert torch.isclose(cw.mean(), torch.tensor(1.0))
    sw = ds.sample_weights()
    assert torch.isclose(sw[:4].sum(), sw[4:].sum())


def test_synthetic_dataset_deterministic_and_learnable():
    ds = SyntheticSignalDataset(num_samples=8, num_classes=4, length=200, sample_rate=100)
    a, b = ds[3], ds[3]
    assert torch.equal(a["signal"], b["signal"])
    assert ds.get_labels() == [i % 4 for i in range(8)]
    spec = torch.fft.rfft(ds[2]["signal"][0]).abs()
    assert abs(spec.argmax().item() * 100 / 200 - 6.0) <= 0.5  # class 2 -> 6 Hz


def test_windowed_forecasting_dataset():
    series = torch.arange(20.0).repeat(2, 1)
    ds = WindowedForecastingDataset(series, context_length=8, prediction_length=4, stride=2)
    assert len(ds) == (20 - 12) // 2 + 1
    item = ds[1]
    assert item["past"][0].tolist() == list(range(2, 10))
    assert item["future"][0].tolist() == list(range(10, 14))
    batch = default_collator("forecasting")([ds[0], ds[1]])
    assert batch["past"].shape == (2, 2, 8) and batch["future"].shape == (2, 2, 4)
    with pytest.raises(ValueError):
        WindowedForecastingDataset(torch.zeros(1, 5), 8, 4)
    with pytest.raises(ValueError):
        WindowedForecastingDataset(torch.zeros(5), 2, 1)
