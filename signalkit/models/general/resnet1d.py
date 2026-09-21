"""1D ResNet for Signal Classification.

Reference: Wang et al. (2017), Time Series Classification from Scratch
           with Deep Neural Networks: A Strong Baseline.
Paper: https://arxiv.org/abs/1611.06455

Adapted from the 2D ResNet to operate on 1D signals. Three residual
blocks with increasing filter counts, followed by global average pooling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from signalkit.base.classification import BaseSignalClassifier
from signalkit.core.config import ClassificationConfig
from signalkit.core.registry import register_model
from signalkit.nn.layers import masked_mean


@dataclass
class ResNet1DConfig(ClassificationConfig):
    model_type = "resnet1d"

    in_channels: int = 1
    num_classes: int = 10
    base_filters: int = 64
    kernel_size: int = 7
    num_blocks: int = 3
    dropout: float = 0.0

    def validate(self) -> None:
        super().validate()
        if self.num_blocks < 1 or self.base_filters < 1 or self.kernel_size < 1:
            raise ValueError("num_blocks, base_filters and kernel_size must be >= 1")


class ResidualBlock1D(nn.Module):
    """3 conv layers with batch norm + skip connection."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 7):
        super().__init__()
        conv = lambda i, o: nn.Conv1d(i, o, kernel_size, padding="same", bias=False)  # noqa: E731
        self.conv1 = conv(in_channels, out_channels)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = conv(out_channels, out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.conv3 = conv(out_channels, out_channels)
        self.bn3 = nn.BatchNorm1d(out_channels)

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return F.relu(out + residual)


@register_model(
    name="resnet1d",
    domains=["audio", "rf", "biomedical", "general"],
    tasks=["classification"],
    paper="https://arxiv.org/abs/1611.06455",
)
class ResNet1D(BaseSignalClassifier):
    """1D ResNet classifier."""

    config_class = ResNet1DConfig
    _tags = {"variable_length": True}

    def __init__(self, config: ResNet1DConfig):
        super().__init__(config)
        filter_sizes = [config.base_filters * (2**i) for i in range(config.num_blocks)]
        blocks = []
        in_ch = config.in_channels
        for out_ch in filter_sizes:
            blocks.append(ResidualBlock1D(in_ch, out_ch, config.kernel_size))
            in_ch = out_ch
        self.backbone = nn.Sequential(*blocks)
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(filter_sizes[-1], config.num_classes)

    def _forward_features(
        self, signal: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = self.backbone(signal)
        return self.classifier(self.dropout(masked_mean(x, attention_mask)))
