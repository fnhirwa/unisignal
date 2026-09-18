"""Base class for signal detection models, plus 1D box utilities."""

from __future__ import annotations

from typing import Any, ClassVar, Optional

import torch

from signalkit.base.model import BaseSignalModel


def box_iou_1d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU of 1D intervals.

    Args:
        a: (N, 2) [start, end]; b: (M, 2)

    Returns:
        (N, M) IoU matrix.
    """
    a = a.float()
    b = b.float()
    start = torch.maximum(a[:, None, 0], b[None, :, 0])
    end = torch.minimum(a[:, None, 1], b[None, :, 1])
    inter = (end - start).clamp_min(0)
    len_a = (a[:, 1] - a[:, 0]).clamp_min(0)
    len_b = (b[:, 1] - b[:, 0]).clamp_min(0)
    union = len_a[:, None] + len_b[None, :] - inter
    return inter / union.clamp_min(1e-9)


def nms_1d(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float = 0.5) -> torch.Tensor:
    """Greedy non-maximum suppression for 1D intervals.

    Computes the full IoU matrix once, then suppresses on a boolean mask;
    O(N^2) memory, fine for the few-hundred proposals typical per signal.

    Returns:
        int64 indices of kept boxes, sorted by decreasing score.
    """
    if boxes.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    iou = box_iou_1d(boxes[order], boxes[order])
    n = order.numel()
    suppressed = torch.zeros(n, dtype=torch.bool, device=boxes.device)
    # Move to CPU once for the sequential sweep to avoid per-step syncs.
    over = (iou > iou_threshold).cpu()
    sup = suppressed.cpu()
    keep = []
    for i in range(n):
        if sup[i]:
            continue
        keep.append(i)
        sup |= over[i]
    return order[torch.tensor(keep, dtype=torch.long, device=boxes.device)]


class BaseSignalDetector(BaseSignalModel):
    """Base class for signal detection (localization in time/frequency).

    Use cases: wideband RF signal detection, voice activity detection,
    QRS complex detection in ECG, event detection in audio.

    Contract:
        forward(signal, targets=None) -> {"loss": ..., "detections": ...}

        targets: list (per batch item) of dicts with
            "boxes": (N, 2) start/end sample indices or (N, 4) time-freq boxes
            "labels": (N,) class labels
        detections: list of dicts with "boxes", "scores", "labels".
    """

    _tags: ClassVar[dict[str, Any]] = {"task": "detection"}

    def forward(
        self,
        signal: torch.Tensor,
        targets: Optional[list[dict[str, torch.Tensor]]] = None,
        **kwargs,
    ) -> dict[str, Any]:
        raise NotImplementedError
