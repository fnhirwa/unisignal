"""Temporal Convolutional Network (TCN).

Reference: Bai et al. (2018), An Empirical Evaluation of Generic
           Convolutional and Recurrent Networks for Sequence Modeling.
Paper: https://arxiv.org/abs/1803.01271

TCN uses dilated causal convolutions to achieve large receptive fields
while maintaining temporal causality. Suitable for both classification
(with GAP) and forecasting (with causal output).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from signalkit.base.classification import BaseSignalClassifier
from signalkit.core.config import BaseConfig
from signalkit.core.registry import register_model


@dataclass
class TCNConfig(BaseConfig):
    in_channels: int = 1
    num_classes: int = 10
    hidden_channels: List[int] = field(default_factory=lambda: [64, 64, 64, 64])
    kernel_size: int = 7
    dropout: float = 0.1


class CausalConv1d(nn.Module):
    """Causal convolution: output at time t only depends on inputs at time <= t."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int = 1):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=self.padding,
            dilation=dilation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        # Remove future padding to enforce causality
        if self.padding > 0:
            out = out[:, :, : -self.padding]
        return out


class TemporalBlock(nn.Module):
    """A single temporal block: two causal convolutions with residual."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation)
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


@register_model(
    name="tcn",
    domains=["audio", "rf", "biomedical", "general"],
    tasks=["classification", "forecasting"],
    paper="https://arxiv.org/abs/1803.01271",
)
class TCN(BaseSignalClassifier):
    """Temporal Convolutional Network for signal classification.

    Uses exponentially increasing dilation rates to build a large
    receptive field: dilation = 2^i for the i-th block.
    """

    _tags = {
        "input_type": "real",
        "multichannel": True,
        "variable_length": True,
        "causal": True,
    }

    def __init__(self, config: TCNConfig):
        super().__init__(config)

        blocks = []
        in_ch = config.in_channels
        for i, out_ch in enumerate(config.hidden_channels):
            dilation = 2**i
            blocks.append(
                TemporalBlock(in_ch, out_ch, config.kernel_size, dilation, config.dropout)
            )
            in_ch = out_ch

        self.backbone = nn.Sequential(*blocks)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(config.hidden_channels[-1], config.num_classes)

    def _forward_features(self, signal: torch.Tensor) -> torch.Tensor:
        x = self.backbone(signal)
        x = self.gap(x).squeeze(-1)
        return self.classifier(x)
