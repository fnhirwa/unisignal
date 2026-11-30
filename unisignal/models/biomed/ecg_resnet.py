"""ECG-ResNet: residual network for 12-lead ECG diagnosis.

Reference: Ribeiro et al. (2020), Automatic diagnosis of the 12-lead ECG
           using a deep neural network. Nature Communications 11, 1760.
Paper: https://www.nature.com/articles/s41467-020-15432-4

Architecture (paper defaults): a 16-tap conv stem with 64 filters, then four
residual blocks with 128/196/256/320 filters that each downsample time by 4.
Blocks use the paper's two-stream form: the skip stream ``y`` carries the
un-normalised sum, and BN/ReLU/dropout are applied after the addition. The
original model reads 4096 samples at 400 Hz and flattens the final feature
map; ``pooling="mean"`` swaps that for masked average pooling so the model
accepts any length. Output is multi-label (independent sigmoids) by default,
matching the six abnormalities of the paper.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from unisignal.base.classification import BaseSignalClassifier
from unisignal.core.config import ClassificationConfig
from unisignal.core.registry import register_model
from unisignal.nn.layers import masked_mean


def _strided_padding(downsample: int, kernel_size: int) -> int:
    """Padding that makes a strided conv output exactly ``L / downsample``."""
    return max(0, (kernel_size - downsample + 1) // 2)


@dataclass
class ECGResNetConfig(ClassificationConfig):
    model_type = "ecg_resnet"

    in_channels: int = 12
    num_classes: int = 6
    problem_type: str = "multi_label"
    stem_filters: int = 64
    filters: list[int] = field(default_factory=lambda: [128, 196, 256, 320])
    downsample: list[int] = field(default_factory=lambda: [4, 4, 4, 4])
    kernel_size: int = 17
    dropout: float = 0.2
    pooling: str = "mean"  # "mean" (any length) | "flatten" (paper; needs seq_length)
    seq_length: Optional[int] = None

    def validate(self) -> None:
        super().validate()
        if len(self.filters) != len(self.downsample) or not self.filters:
            raise ValueError("filters and downsample must be non-empty and the same length")
        if any(d < 1 for d in self.downsample):
            raise ValueError("downsample factors must be >= 1")
        if self.pooling not in ("mean", "flatten"):
            raise ValueError("pooling must be 'mean' or 'flatten'")
        if self.pooling == "flatten":
            total = 1
            for d in self.downsample:
                total *= d
            if self.seq_length is None or self.seq_length % total:
                raise ValueError(
                    f"pooling='flatten' needs seq_length divisible by {total} "
                    f"(product of downsample)"
                )


class ECGResidualBlock(nn.Module):
    """Two-stream residual unit from Ribeiro et al."""

    def __init__(self, cin: int, cout: int, downsample: int, kernel_size: int, dropout: float):
        super().__init__()
        same = (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(cin, cout, kernel_size, padding=same, bias=False)
        self.bn1 = nn.BatchNorm1d(cout)
        self.conv2 = nn.Conv1d(
            cout,
            cout,
            kernel_size,
            stride=downsample,
            padding=_strided_padding(downsample, kernel_size),
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(cout)
        self.dropout = nn.Dropout(dropout)
        skip = []
        if downsample > 1:
            skip.append(nn.MaxPool1d(downsample, stride=downsample, ceil_mode=True))
        if cin != cout:
            skip.append(nn.Conv1d(cin, cout, 1, bias=False))
        self.skip = nn.Sequential(*skip)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y = self.skip(y)
        x = self.dropout(F.relu(self.bn1(self.conv1(x))))
        x = self.conv2(x)
        if x.shape[-1] != y.shape[-1]:  # lengths not divisible by the stride
            n = min(x.shape[-1], y.shape[-1])
            x, y = x[..., :n], y[..., :n]
        x = x + y
        y = x
        x = self.dropout(F.relu(self.bn2(x)))
        return x, y


@register_model(
    name="ecg_resnet",
    domains=["biomedical"],
    tasks=["classification"],
    paper="https://www.nature.com/articles/s41467-020-15432-4",
)
class ECGResNet(BaseSignalClassifier):
    """Ribeiro et al. 12-lead ECG ResNet."""

    config_class = ECGResNetConfig
    _tags = {"variable_length": True, "multichannel": True, "sample_rate": 400}

    def __init__(self, config: ECGResNetConfig):
        super().__init__(config)
        k = config.kernel_size
        self.stem = nn.Sequential(
            nn.Conv1d(config.in_channels, config.stem_filters, k, padding=(k - 1) // 2, bias=False),
            nn.BatchNorm1d(config.stem_filters),
            nn.ReLU(),
        )
        blocks, cin = [], config.stem_filters
        for cout, ds in zip(config.filters, config.downsample):
            blocks.append(ECGResidualBlock(cin, cout, ds, k, config.dropout))
            cin = cout
        self.blocks = nn.ModuleList(blocks)
        if config.pooling == "flatten":
            self.set_tags(variable_length=False, signal_length=config.seq_length)
            total = 1
            for d in config.downsample:
                total *= d
            head_in = cin * (config.seq_length // total)
        else:
            head_in = cin
        self.classifier = nn.Linear(head_in, config.num_classes)

    def _forward_features(
        self, signal: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = self.stem(signal)
        y = x
        for block in self.blocks:
            x, y = block(x, y)
        if self.config.pooling == "flatten":
            return self.classifier(x.flatten(1))
        return self.classifier(masked_mean(x, attention_mask))
