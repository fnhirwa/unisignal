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


def test_box_iou_1d():
    from unisignal.base import box_iou_1d

    a = torch.tensor([[0, 10], [5, 15]])
    b = torch.tensor([[0, 10], [10, 20], [20, 30]])
    iou = box_iou_1d(a, b)
    assert iou.shape == (2, 3)
    assert iou[0, 0] == 1.0
    assert iou[0, 2] == 0.0
    assert torch.isclose(iou[1, 0], torch.tensor(5 / 15))


def test_nms_1d_suppresses_overlaps():
    from unisignal.base import nms_1d

    boxes = torch.tensor([[0, 100], [5, 105], [200, 300], [210, 290]])
    scores = torch.tensor([0.9, 0.8, 0.7, 0.95])
    keep = nms_1d(boxes, scores, iou_threshold=0.5)
    assert keep.tolist() == [3, 0]


def test_nms_1d_empty():
    from unisignal.base import nms_1d

    assert nms_1d(torch.empty(0, 2), torch.empty(0)).numel() == 0


def test_detector_tags():
    assert _TinyDetector().get_tag("task") == "detection"
