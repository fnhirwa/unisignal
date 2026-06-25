"""Base class for signal classification models."""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from signalkit.core.config import BaseConfig


class BaseSignalClassifier(nn.Module):
    """Base class for all signal classification models.

    Subclasses must implement `_forward_features` to produce logits.
    The base class handles loss computation and prediction convenience.

    Model contract:
        forward(signal, labels=None) -> {"loss": Tensor|None, "logits": Tensor}

    Capability declarations (override in subclass):
        _capabilities = {
            "input_type": "real",       # "real", "complex", "spectrogram"
            "multichannel": True,
            "variable_length": False,
        }
    """

    _capabilities: dict[str, Any] = {
        "input_type": "real",
        "multichannel": True,
        "variable_length": False,
    }

    def __init__(self, config: BaseConfig):
        super().__init__()
        self.config = config
        self.num_classes = config.num_classes

    def _forward_features(self, signal: torch.Tensor) -> torch.Tensor:
        """Extract features and produce logits.

        Args:
            signal: (batch, channels, time) for real signals
                    (batch, channels, time, 2) for complex signals

        Returns:
            logits: (batch, num_classes)
        """
        raise NotImplementedError

    def forward(
        self,
        signal: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> dict[str, Any]:
        logits = self._forward_features(signal)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)

        return {"loss": loss, "logits": logits}

    @torch.no_grad()
    def predict(self, signal: torch.Tensor) -> torch.Tensor:
        """Return predicted class indices."""
        self.eval()
        logits = self._forward_features(signal)
        return logits.argmax(dim=-1)

    @torch.no_grad()
    def predict_proba(self, signal: torch.Tensor) -> torch.Tensor:
        """Return class probabilities."""
        self.eval()
        logits = self._forward_features(signal)
        return F.softmax(logits, dim=-1)
