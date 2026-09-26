"""Temporal Convolutional Network (TCN).

Reference: Bai et al. (2018), An Empirical Evaluation of Generic
           Convolutional and Recurrent Networks for Sequence Modeling.
Paper: https://arxiv.org/abs/1803.01271

TCN uses dilated causal convolutions to achieve large receptive fields
while maintaining temporal causality. Suitable for both classification
(with pooling) and forecasting (from the last causal state).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from signalkit.base.classification import BaseSignalClassifier
from signalkit.base.forecasting import BaseSignalForecaster
from signalkit.core.config import ClassificationConfig, ForecastingConfig
from signalkit.core.registry import register_model
from signalkit.nn.layers import CausalConv1d, masked_mean, resize_mask


def _validate_tcn(cfg) -> None:
    if not cfg.hidden_channels:
        raise ValueError("hidden_channels must be non-empty")
    if cfg.kernel_size < 2:
        raise ValueError("kernel_size must be >= 2 for a growing receptive field")


@dataclass
class TCNConfig(ClassificationConfig):
    model_type = "tcn"

    in_channels: int = 1
    num_classes: int = 10
    hidden_channels: list[int] = field(default_factory=lambda: [64, 64, 64, 64])
    kernel_size: int = 7
    dropout: float = 0.1
    pooling: str = "mean"  # "mean" or "last" (causal: uses only the final step)

    def validate(self) -> None:
        super().validate()
        _validate_tcn(self)
        if self.pooling not in ("mean", "last"):
            raise ValueError("pooling must be 'mean' or 'last'")


@dataclass
class TCNForecasterConfig(ForecastingConfig):
    model_type = "tcn_forecaster"

    hidden_channels: list[int] = field(default_factory=lambda: [64, 64, 64, 64])
    kernel_size: int = 7
    dropout: float = 0.1

    def validate(self) -> None:
        super().validate()
        _validate_tcn(self)


class TemporalBlock(nn.Module):
    """Two dilated causal convolutions with a residual connection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.shortcut = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.dropout(F.relu(self.bn1(self.conv1(x))))
        out = self.dropout(F.relu(self.bn2(self.conv2(out))))
        return F.relu(out + residual)


def build_tcn(in_channels: int, hidden: list[int], kernel_size: int, dropout: float):
    blocks = []
    in_ch = in_channels
    for i, out_ch in enumerate(hidden):
        blocks.append(TemporalBlock(in_ch, out_ch, kernel_size, 2**i, dropout))
        in_ch = out_ch
    return nn.Sequential(*blocks)


def receptive_field(kernel_size: int, num_levels: int) -> int:
    """Receptive field of a TCN with dilation 2^i and 2 convs per level."""
    return 1 + 2 * (kernel_size - 1) * (2**num_levels - 1)


def _last_valid(x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """x: (B, C, T) -> (B, C) at each item's last valid step."""
    if mask is None:
        return x[..., -1]
    mask = resize_mask(mask, x.shape[-1])
    last = (mask.long().sum(-1) - 1).clamp_min(0)
    return x.gather(-1, last.view(-1, 1, 1).expand(-1, x.shape[1], 1)).squeeze(-1)


@register_model(
    name="tcn",
    domains=["audio", "rf", "biomedical", "general"],
    tasks=["classification"],
    paper="https://arxiv.org/abs/1803.01271",
)
class TCN(BaseSignalClassifier):
    """Temporal Convolutional Network for signal classification.

    Dilation doubles per block: dilation = 2^i for the i-th block.
    """

    config_class = TCNConfig
    _tags = {"variable_length": True, "causal": True}

    def __init__(self, config: TCNConfig):
        super().__init__(config)
        self.backbone = build_tcn(
            config.in_channels, config.hidden_channels, config.kernel_size, config.dropout
        )
        self.classifier = nn.Linear(config.hidden_channels[-1], config.num_classes)

    @property
    def receptive_field(self) -> int:
        return receptive_field(self.config.kernel_size, len(self.config.hidden_channels))

    def _forward_features(
        self, signal: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = self.backbone(signal)
        if self.config.pooling == "last":
            pooled = _last_valid(x, attention_mask)
        else:
            pooled = masked_mean(x, attention_mask)
        return self.classifier(pooled)


@register_model(
    name="tcn_forecaster",
    domains=["audio", "rf", "biomedical", "general"],
    tasks=["forecasting"],
    paper="https://arxiv.org/abs/1803.01271",
)
class TCNForecaster(BaseSignalForecaster):
    """Direct multi-step forecaster from the last causal TCN state."""

    config_class = TCNForecasterConfig
    _tags = {"variable_length": True, "causal": True}

    def __init__(self, config: TCNForecasterConfig):
        super().__init__(config)
        self.backbone = build_tcn(
            config.in_channels, config.hidden_channels, config.kernel_size, config.dropout
        )
        self.head = nn.Linear(
            config.hidden_channels[-1], config.in_channels * config.prediction_length
        )

    def _forecast(self, past: torch.Tensor) -> torch.Tensor:
        # Remove per-series level so the network models dynamics, not offsets.
        last = past[..., -1:]
        h = self.backbone(past - last)[..., -1]
        out = self.head(h).view(past.shape[0], past.shape[1], self.prediction_length)
        return out + last
