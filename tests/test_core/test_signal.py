"""Tests for unisignal.core.signal."""

import pytest
import torch

from unisignal.core.signal import SignalData, SignalMetadata


# --- SignalMetadata Tests ---
def test_defaults():
    meta = SignalMetadata()
    assert meta.sample_rate is None
    assert meta.num_channels == 1
    assert meta.is_complex is False
    assert meta.domain is None
    assert meta.extra == {}


def test_num_samples_computed():
    meta = SignalMetadata(sample_rate=16000, duration_seconds=2.0)
    assert meta.num_samples == 32000


def test_num_samples_none_when_incomplete():
    meta = SignalMetadata(sample_rate=16000)
    assert meta.num_samples is None


def test_rf_fields():
    meta = SignalMetadata(center_frequency=2.4e9, bandwidth=20e6, snr_db=15.0, domain="rf")
    assert meta.center_frequency == 2.4e9
    assert meta.bandwidth == 20e6
    assert meta.snr_db == 15.0


def test_extra_dict():
    meta = SignalMetadata(extra={"source": "microphone_1", "gain": 0.5})
    assert meta.extra["source"] == "microphone_1"


# --- SignalData Tests ---
def test_real_signal_creation():
    tensor = torch.randn(3, 1000)
    sd = SignalData(tensor=tensor)
    assert sd.num_channels == 3
    assert sd.num_samples == 1000


def test_complex_signal_creation():
    tensor = torch.randn(2, 512, 2)
    meta = SignalMetadata(is_complex=True)
    sd = SignalData(tensor=tensor, metadata=meta)
    assert sd.num_channels == 2
    assert sd.num_samples == 512


def test_complex_signal_wrong_shape_raises():
    tensor = torch.randn(2, 512)  # Missing last dim=2
    meta = SignalMetadata(is_complex=True)
    with pytest.raises(ValueError, match="last dim=2"):
        SignalData(tensor=tensor, metadata=meta)


def test_to_device():
    sd = SignalData(tensor=torch.randn(1, 100))
    sd_cpu = sd.to(torch.device("cpu"))
    assert sd_cpu.device == torch.device("cpu")


def test_to_complex_conversion():
    tensor = torch.randn(2, 100, 2)
    meta = SignalMetadata(is_complex=True)
    sd = SignalData(tensor=tensor, metadata=meta)
    c = sd.to_complex()
    assert c.dtype == torch.complex64
    assert c.shape == (2, 100)


def test_to_complex_raises_for_real():
    sd = SignalData(tensor=torch.randn(1, 100))
    with pytest.raises(ValueError, match="not complex"):
        sd.to_complex()


def test_from_complex_factory():
    c = torch.randn(2, 100, dtype=torch.complex64)
    sd = SignalData.from_complex(c)
    assert sd.metadata.is_complex is True
    assert sd.tensor.shape == (2, 100, 2)
    # Verify round-trip
    c_back = sd.to_complex()
    assert torch.allclose(c, c_back)


def test_label_storage():
    sd = SignalData(tensor=torch.randn(1, 100), label=3)
    assert sd.label == 3


def test_1d_tensor_shape():
    """Single channel can be represented as (1, time)."""
    tensor = torch.randn(1, 500)
    sd = SignalData(tensor=tensor, metadata=SignalMetadata(sample_rate=8000))
    assert sd.num_channels == 1
    assert sd.num_samples == 500
