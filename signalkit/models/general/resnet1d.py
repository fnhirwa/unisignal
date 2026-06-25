"""1D ResNet for Signal Classification.

Reference: Wang et al. (2017), Time Series Classification from Scratch
           with Deep Neural Networks: A Strong Baseline.
Paper: https://arxiv.org/abs/1611.06455

Adapted from the 2D ResNet to operate on 1D signals. Three residual
blocks with increasing filter counts, followed by global average pooling.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from signalkit.base.classification import BaseSignalClassifier
from signalkit.core.config import BaseConfig
from signalkit.core.registry import register_model


@dataclass
class ResNet1DConfig(BaseConfig):
    in_channels: int = 1
    num_classes: int = 10
    base_filters: int = 64
    kernel_size: int = 7
    num_blocks: int = 3


class ResidualBlock1D(nn.Module):
    """A single residual block: 3 conv layers with batch norm + skip connection."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.conv3 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, bias=False)
        self.bn3 = nn.BatchNorm1d(out_channels)

        # Skip connection with 1x1 conv if channels change
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_channels),
            )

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

    _tags = {
        "input_type": "real",
        "multichannel": True,
        "variable_length": True,
    }

    def __init__(self, config: ResNet1DConfig):
        super().__init__(config)

        filter_sizes = [config.base_filters * (2**i) for i in range(config.num_blocks)]

        blocks = []
        in_ch = config.in_channels
        for out_ch in filter_sizes:
            blocks.append(ResidualBlock1D(in_ch, out_ch, config.kernel_size))
            in_ch = out_ch

        self.backbone = nn.Sequential(*blocks)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(filter_sizes[-1], config.num_classes)

    def _forward_features(self, signal: torch.Tensor) -> torch.Tensor:
        x = self.backbone(signal)
        x = self.gap(x).squeeze(-1)
        return self.classifier(x)
