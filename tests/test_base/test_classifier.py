"""Tests for the BaseSignalClassifier contract."""

import pytest
import torch

from signalkit.base import BaseSignalClassifier
from signalkit.core.config import BaseConfig

from .mocks import _TinyClassifier


def test_classifier_forward_with_labels():
    model = _TinyClassifier(in_ch=2, num_classes=4)
    x = torch.randn(3, 2, 128)
    labels = torch.randint(0, 4, (3,))
    out = model(x, labels=labels)
    assert out["loss"] is not None
    assert out["logits"].shape == (3, 4)


def test_classifier_forward_without_labels():
    model = _TinyClassifier()
    out = model(torch.randn(2, 1, 64))
    assert out["loss"] is None
    assert out["logits"].shape == (2, 3)


def test_classifier_predict():
    model = _TinyClassifier()
    preds = model.predict(torch.randn(5, 1, 64))
    assert preds.shape == (5,)
    assert preds.dtype == torch.int64


def test_classifier_predict_proba():
    model = _TinyClassifier(num_classes=5)
    probs = model.predict_proba(torch.randn(3, 1, 64))
    assert probs.shape == (3, 5)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-5)


def test_classifier_capabilities_present():
    model = _TinyClassifier()
    # Verify the new contract name is present
    assert hasattr(model, "_capabilities")

    # Verify operational flags are present, not discovery metadata
    assert "input_type" in model._capabilities
    assert "multichannel" in model._capabilities


def test_classifier_abstract_raises():
    """Cannot use BaseSignalClassifier directly without _forward_features."""

    class Incomplete(BaseSignalClassifier):
        pass

    model = Incomplete(BaseConfig(num_classes=2))
    with pytest.raises(NotImplementedError):
        model(torch.randn(1, 1, 64))
