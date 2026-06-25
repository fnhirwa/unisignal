"""InceptionTime: Finding AlexNet for Time Series Classification.

Reference: Fawaz et al. (2020), Data Mining and Knowledge Discovery.
Paper: https://arxiv.org/abs/1909.04939

InceptionTime is an ensemble of Inception Networks with residual connections.
Each Inception module applies multiple filters of different kernel sizes in
parallel, enabling multi-scale feature extraction. This is the strongest
CNN baseline for 1D signal classification across domains.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from signalkit.base.classification import BaseSignalClassifier
from signalkit.core.config import BaseConfig
from signalkit.core.registry import register_model


@dataclass
class InceptionTimeConfig(BaseConfig):
    in_channels: int = 1
    num_classes: int = 10
    depth: int = 6  # Number of Inception modules
    num_filters: int = 32  # Filters per branch in each module
    kernel_sizes: list[int] = field(default_factory=lambda: [39, 19, 9])
    use_bottleneck: bool = True
    bottleneck_channels: int = 32
    use_residual: bool = True
    ensemble_size: int = 5  # Number of models in ensemble (for full InceptionTime)


class InceptionModule(nn.Module):
    """Single Inception module with multi-scale convolutions."""

    def __init__(
        self,
        in_channels: int,
        num_filters: int,
        kernel_sizes: list[int],
        use_bottleneck: bool = True,
        bottleneck_channels: int = 32,
    ):
        super().__init__()
        self.use_bottleneck = use_bottleneck

        if use_bottleneck:
            self.bottleneck = nn.Conv1d(in_channels, bottleneck_channels, kernel_size=1, bias=False)
            conv_in_channels = bottleneck_channels
        else:
            conv_in_channels = in_channels

        # Parallel convolutions at different scales
        self.convolutions = nn.ModuleList()
        for ks in kernel_sizes:
            self.convolutions.append(
                nn.Conv1d(
                    conv_in_channels,
                    num_filters,
                    kernel_size=ks,
                    padding=ks // 2,
                    bias=False,
                )
            )

        # Max-pool branch
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.maxpool_conv = nn.Conv1d(in_channels, num_filters, kernel_size=1, bias=False)

        # Output channels: num_filters * len(kernel_sizes) + num_filters (from maxpool)
        total_filters = num_filters * (len(kernel_sizes) + 1)
        self.bn = nn.BatchNorm1d(total_filters)

    @property
    def out_channels(self) -> int:
        return self.bn.num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Bottleneck
        if self.use_bottleneck:
            x_bottleneck = self.bottleneck(x)
        else:
            x_bottleneck = x

        # Multi-scale convolutions
        conv_outputs = [conv(x_bottleneck) for conv in self.convolutions]

        # Max-pool branch (operates on original input, not bottleneck)
        mp_output = self.maxpool_conv(self.maxpool(x))

        # Concatenate all branches
        out = torch.cat(conv_outputs + [mp_output], dim=1)
        out = self.bn(out)
        out = F.relu(out)
        return out


class InceptionBlock(nn.Module):
    """A block of Inception modules with an optional residual connection.

    A residual connection is added every 3 modules (matching the paper).
    """

    def __init__(
        self,
        in_channels: int,
        num_filters: int,
        kernel_sizes: list[int],
        depth: int = 6,
        use_bottleneck: bool = True,
        bottleneck_channels: int = 32,
        use_residual: bool = True,
    ):
        super().__init__()
        self.use_residual = use_residual
        self.depth = depth

        self.modules_list = nn.ModuleList()
        current_channels = in_channels

        for i in range(depth):
            module = InceptionModule(
                in_channels=current_channels,
                num_filters=num_filters,
                kernel_sizes=kernel_sizes,
                use_bottleneck=use_bottleneck,
                bottleneck_channels=bottleneck_channels,
            )
            self.modules_list.append(module)
            current_channels = module.out_channels

        # Residual shortcuts (one per 3 modules)
        if use_residual:
            self.residual_convs = nn.ModuleDict()
            self.residual_bns = nn.ModuleDict()
            res_in = in_channels
            for i in range(depth):
                if (i + 1) % 3 == 0:
                    res_out = self.modules_list[i].out_channels
                    self.residual_convs[str(i)] = nn.Conv1d(
                        res_in, res_out, kernel_size=1, bias=False
                    )
                    self.residual_bns[str(i)] = nn.BatchNorm1d(res_out)
                    res_in = res_out

        self.out_channels = current_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        for i, module in enumerate(self.modules_list):
            x = module(x)

            if self.use_residual and (i + 1) % 3 == 0:
                res = self.residual_convs[str(i)](residual)
                res = self.residual_bns[str(i)](res)
                x = F.relu(x + res)
                residual = x

        return x


@register_model(
    name="inception_time",
    domains=["audio", "rf", "biomedical", "general"],
    tasks=["classification"],
    paper="https://arxiv.org/abs/1909.04939",
)
class InceptionTime(BaseSignalClassifier):
    """InceptionTime classifier (single network, not the full ensemble).

    For the full ensemble, instantiate `ensemble_size` models with different
    seeds and average predictions. The trainer supports this via
    `EnsembleWrapper`.
    """

    # Retain only operational capabilities required by the pipeline.
    _capabilities = {
        "input_type": "real",
        "multichannel": True,
        "variable_length": True,
    }

    def __init__(self, config: InceptionTimeConfig):
        super().__init__(config)

        self.backbone = InceptionBlock(
            in_channels=config.in_channels,
            num_filters=config.num_filters,
            kernel_sizes=config.kernel_sizes,
            depth=config.depth,
            use_bottleneck=config.use_bottleneck,
            bottleneck_channels=config.bottleneck_channels,
            use_residual=config.use_residual,
        )

        self.gap = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(self.backbone.out_channels, config.num_classes)

    def _forward_features(self, signal: torch.Tensor) -> torch.Tensor:
        """
        Args:
            signal: (batch, channels, time)

        Returns:
            logits: (batch, num_classes)
        """
        x = self.backbone(signal)
        x = self.gap(x).squeeze(-1)
        return self.classifier(x)
