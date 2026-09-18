"""Base class for signal forecasting models."""

from __future__ import annotations

from typing import Any, ClassVar, Optional

import torch
import torch.nn.functional as F

from signalkit.base.model import BaseSignalModel
from signalkit.core.config import BaseConfig, ForecastingConfig

FORECASTING_LOSSES = ("mse", "mae", "huber")


class BaseSignalForecaster(BaseSignalModel):
    """Base class for signal forecasting models.

    Contract:
        forward(past, future=None) -> {"loss": ..., "predictions": ...}
        past:   (batch, channels, context_length)
        future: (batch, channels, prediction_length)

    The loss is chosen by ``config.loss`` (``"mse"`` default).
    """

    config_class: ClassVar[type[BaseConfig]] = ForecastingConfig
    _tags: ClassVar[dict[str, Any]] = {"task": "forecasting"}

    def __init__(self, config: BaseConfig):
        super().__init__(config)
        self.prediction_length = getattr(config, "prediction_length", 1)

    def _forecast(self, past: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_loss(self, predictions: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        kind = getattr(self.config, "loss", "mse")
        if kind == "mse":
            return F.mse_loss(predictions, future)
        if kind == "mae":
            return F.l1_loss(predictions, future)
        if kind == "huber":
            return F.huber_loss(predictions, future)
        raise ValueError(f"Unknown forecasting loss '{kind}'; choose from {FORECASTING_LOSSES}")

    def forward(
        self,
        past: torch.Tensor,
        future: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> dict[str, Any]:
        predictions = self._forecast(past)
        loss = self.compute_loss(predictions, future) if future is not None else None
        return {"loss": loss, "predictions": predictions}

    @torch.no_grad()
    def predict(self, past: torch.Tensor) -> torch.Tensor:
        from signalkit.base.classification import eval_mode

        with eval_mode(self):
            return self._forecast(past)
