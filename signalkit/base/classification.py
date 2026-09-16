"""Base class for signal classification models."""

from __future__ import annotations

import inspect
from contextlib import contextmanager
from typing import Any, ClassVar, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from signalkit.base.model import BaseSignalModel
from signalkit.core.config import BaseConfig, ClassificationConfig


@contextmanager
def eval_mode(module: nn.Module):
    """Temporarily switch to eval mode, restoring the previous mode after."""
    was_training = module.training
    module.eval()
    try:
        yield module
    finally:
        module.train(was_training)


class BaseSignalClassifier(BaseSignalModel):
    """Base class for all signal classification models.

    Subclasses implement ``_forward_features(signal)`` returning logits.
    If it also accepts an ``attention_mask`` argument, the mask produced by
    `SignalCollator` for padded batches is forwarded to it.

    Model contract:
        forward(signal, labels=None, attention_mask=None)
            -> {"loss": Tensor | None, "logits": Tensor}

    Single-label: ``labels`` are (batch,) int64 class indices.
    Multi-label (``config.problem_type == "multi_label"``): ``labels`` are
    (batch, num_classes) multi-hot floats.
    """

    config_class: ClassVar[type[BaseConfig]] = ClassificationConfig
    _tags: ClassVar[dict[str, Any]] = {"task": "classification"}
    _accepts_mask: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        params = inspect.signature(cls._forward_features).parameters
        cls._accepts_mask = "attention_mask" in params

    def __init__(self, config: BaseConfig):
        super().__init__(config)
        self.num_classes = config.num_classes

    @property
    def is_multi_label(self) -> bool:
        return getattr(self.config, "problem_type", "single_label") == "multi_label"

    def _forward_features(self, signal: torch.Tensor) -> torch.Tensor:
        """Produce logits.

        Args:
            signal: (batch, channels, time) for real signals,
                    (batch, channels, time, 2) for interleaved complex signals.

        Returns:
            logits: (batch, num_classes)
        """
        raise NotImplementedError

    def compute_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if self.is_multi_label:
            return F.binary_cross_entropy_with_logits(logits, labels.to(logits.dtype))
        return F.cross_entropy(
            logits,
            labels,
            label_smoothing=getattr(self.config, "label_smoothing", 0.0),
        )

    def _logits(self, signal: torch.Tensor, attention_mask: Optional[torch.Tensor]):
        if self._accepts_mask and attention_mask is not None:
            return self._forward_features(signal, attention_mask=attention_mask)
        return self._forward_features(signal)

    def forward(
        self,
        signal: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> dict[str, Any]:
        logits = self._logits(signal, attention_mask)
        loss = self.compute_loss(logits, labels) if labels is not None else None
        return {"loss": loss, "logits": logits}

    @torch.no_grad()
    def predict_proba(
        self, signal: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Class probabilities (softmax, or per-class sigmoid if multi-label)."""
        with eval_mode(self):
            logits = self._logits(signal, attention_mask)
        return torch.sigmoid(logits) if self.is_multi_label else F.softmax(logits, dim=-1)

    @torch.no_grad()
    def predict(
        self,
        signal: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        threshold: float = 0.5,
    ) -> torch.Tensor:
        """Class indices (batch,), or multi-hot int64 (batch, C) if multi-label."""
        with eval_mode(self):
            logits = self._logits(signal, attention_mask)
        if self.is_multi_label:
            return (torch.sigmoid(logits) > threshold).long()
        return logits.argmax(dim=-1)
