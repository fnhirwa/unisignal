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


def test_classifier_tags_present():
    model = _TinyClassifier()
    tags = model.get_tags()
    assert tags["task"] == "classification"
    assert "input_type" in tags
    assert "multichannel" in tags


def test_predict_restores_training_mode():
    model = _TinyClassifier()
    model.train()
    model.predict(torch.randn(2, 1, 16))
    assert model.training
    model.eval()
    model.predict_proba(torch.randn(2, 1, 16))
    assert not model.training


def test_multi_label_loss_and_predict():
    from signalkit.core.config import ClassificationConfig

    class ML(BaseSignalClassifier):
        def __init__(self):
            super().__init__(ClassificationConfig(num_classes=4, problem_type="multi_label"))
            self.lin = torch.nn.Linear(1, 4)

        def _forward_features(self, signal):
            return self.lin(signal.mean(-1))

    m = ML()
    x = torch.randn(3, 1, 32)
    y = torch.randint(0, 2, (3, 4)).float()
    out = m(x, labels=y)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(out["logits"], y)
    assert torch.allclose(out["loss"], expected)
    preds = m.predict(x)
    assert preds.shape == (3, 4)
    assert set(preds.unique().tolist()) <= {0, 1}
    probs = m.predict_proba(x)
    assert ((probs >= 0) & (probs <= 1)).all()


def test_label_smoothing_changes_loss():
    from signalkit.core.config import ClassificationConfig

    class LS(BaseSignalClassifier):
        def __init__(self, ls):
            super().__init__(ClassificationConfig(num_classes=3, label_smoothing=ls))

        def _forward_features(self, signal):
            return torch.tensor([[10.0, 0.0, 0.0]]).expand(signal.shape[0], -1)

    x, y = torch.randn(2, 1, 8), torch.zeros(2, dtype=torch.long)
    assert LS(0.2)(x, labels=y)["loss"] > LS(0.0)(x, labels=y)["loss"]


def test_attention_mask_forwarded_when_supported():
    seen = {}

    class Masked(BaseSignalClassifier):
        def __init__(self):
            super().__init__(BaseConfig(num_classes=2))

        def _forward_features(self, signal, attention_mask=None):
            seen["mask"] = attention_mask
            return torch.zeros(signal.shape[0], 2)

    mask = torch.ones(2, 8, dtype=torch.bool)
    Masked()(torch.randn(2, 1, 8), attention_mask=mask)
    assert seen["mask"] is mask
    assert Masked._accepts_mask
    assert not _TinyClassifier._accepts_mask
    # Models without mask support silently ignore it
    _TinyClassifier()(torch.randn(2, 1, 8), attention_mask=mask)


def test_classifier_abstract_raises():
    """Cannot use BaseSignalClassifier directly without _forward_features."""

    class Incomplete(BaseSignalClassifier):
        pass

    model = Incomplete(BaseConfig(num_classes=2))
    with pytest.raises(NotImplementedError):
        model(torch.randn(1, 1, 64))
