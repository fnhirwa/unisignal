"""Tests for the BaseSignalDetector contract."""

import torch

from .mocks import _TinyDetector


def test_detector_forward_with_targets():
    model = _TinyDetector()
    x = torch.randn(2, 1, 1000)
    targets = [{"boxes": torch.tensor([[0, 100]]), "labels": torch.tensor([0])}] * 2
    out = model(x, targets=targets)
    assert out["loss"] is not None
    assert len(out["detections"]) == 2


def test_detector_forward_without_targets():
    model = _TinyDetector()
    out = model(torch.randn(3, 1, 500))
    assert out["loss"] is None
    assert len(out["detections"]) == 3


def test_detector_detection_structure():
    model = _TinyDetector()
    out = model(torch.randn(1, 1, 500))
    det = out["detections"][0]
    assert "boxes" in det
    assert "scores" in det
    assert "labels" in det
    assert det["boxes"].ndim == 2
    assert det["scores"].ndim == 1
