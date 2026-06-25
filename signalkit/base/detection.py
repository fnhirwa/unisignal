"""Base class for signal detection models."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from signalkit.core.config import BaseConfig


class BaseSignalDetector(nn.Module):
    """Base class for signal detection (localization in time/frequency).

    Use cases: wideband RF signal detection, voice activity detection,
    QRS complex detection in ECG, event detection in audio.

    Model contract:
        forward(signal, targets=None) -> {"loss": ..., "detections": ...}
    """

    _tags: Dict[str, Any] = {
        "input_type": "real",
    }

    def __init__(self, config: BaseConfig):
        super().__init__()
        self.config = config

    def forward(
        self,
        signal: torch.Tensor,
        targets: Optional[List[Dict[str, torch.Tensor]]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Args:
            signal: (batch, channels, time)
            targets: list of dicts per batch item, each containing:
                "boxes": (N, 2) start/end sample indices
                "labels": (N,) class labels

        Returns:
            dict with:
                "loss": scalar if targets provided
                "detections": list of dicts per batch item with
                    "boxes", "scores", "labels"
        """
        raise NotImplementedError
