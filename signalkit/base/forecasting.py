"""Base class for signal forecasting models."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from signalkit.core.config import BaseConfig


class BaseSignalForecaster(nn.Module):
    """Base class for signal forecasting models."""

    _tags: Dict[str, Any] = {
        "input_type": "real",
    }

    def __init__(self, config: BaseConfig):
        super().__init__()
        self.config = config
        self.prediction_length = getattr(config, "prediction_length", 1)

    def _forecast(self, past: torch.Tensor) -> torch.Tensor:
        """Generate forecast from past context.

        Args:
            past: (batch, channels, context_length)

        Returns:
            predictions: (batch, channels, prediction_length)
        """
        raise NotImplementedError

    def forward(
        self,
        past: torch.Tensor,
        future: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        predictions = self._forecast(past)

        loss = None
        if future is not None:
            loss = F.mse_loss(predictions, future)

        return {"loss": loss, "predictions": predictions}
