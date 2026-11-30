"""Complex-valued CNN for IQ signal classification.

Reference: Trabelsi et al. (2018), Deep Complex Networks (complex conv / BN);
           Boegner et al. (2022), TorchSig / Sig53 baselines.

The network operates natively on complex baseband samples. A complex
convolution ``W * z`` with ``W = A + iB`` and ``z = x + iy`` is

    (A*x - B*y) + i (B*x + A*y)

which is computed as *one* real convolution over the stacked ``[x; y]``
channels with the block weight ``[[A, -B], [B, A]]`` - a single cuDNN call
instead of four. With ``magnitude_head`` the classifier reads ``|mean z|``
of the pooled complex features rather than their real/imag parts.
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


def to_complex_channels(signal: torch.Tensor) -> torch.Tensor:
    """Normalise IQ input to stacked real layout ``(B, 2C, T)`` = ``[re; im]``.

    Accepts complex ``(B, C, T)``, interleaved ``(B, C, T, 2)``, or real
    ``(B, 2C, T)`` already in ``[I channels; Q channels]`` order.
    """
    if torch.is_complex(signal):
        return torch.cat([signal.real, signal.imag], dim=1)
    if signal.dim() == 4 and signal.shape[-1] == 2:
        return torch.cat([signal[..., 0], signal[..., 1]], dim=1)
    if signal.dim() == 3 and signal.shape[1] % 2 == 0:
        return signal
    raise ValueError(
        "ComplexCNN expects complex (B, C, T), interleaved (B, C, T, 2) or stacked "
        f"(B, 2C, T) input; got shape {tuple(signal.shape)}"
    )


class ComplexConv1d(nn.Module):
    """Complex 1D convolution on stacked ``(B, 2*in, T)`` tensors."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.dilation = dilation
        self.padding = dilation * (kernel_size - 1) // 2 if stride == 1 else 0
        self.kernel_size = kernel_size
        scale = (2.0 / (in_channels * kernel_size)) ** 0.5 / 2  # complex He init
        self.weight_re = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size) * scale)
        self.weight_im = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size) * scale)
        self.bias = nn.Parameter(torch.zeros(2 * out_channels)) if bias else None

    def block_weight(self) -> torch.Tensor:
        a, b = self.weight_re, self.weight_im
        return torch.cat([torch.cat([a, -b], dim=1), torch.cat([b, a], dim=1)], dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride == 1 and self.kernel_size % 2 == 0:
            total = self.dilation * (self.kernel_size - 1)
            x = F.pad(x, (total // 2, total - total // 2))
            padding = 0
        else:
            padding = self.padding
        return F.conv1d(x, self.block_weight(), self.bias, self.stride, padding, self.dilation)


class ComplexBatchNorm1d(nn.Module):
    """Batch norm applied to real and imaginary parts independently.

    The full 2x2 whitening of Trabelsi et al. is rarely worth its cost; the
    "naive" variant trains as well in practice and maps to fused BN kernels.
    """

    def __init__(self, num_features: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(2 * num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(x)


class ModReLU(nn.Module):
    """modReLU(z) = ReLU(|z| + b) * z / |z| with a learned per-channel bias."""

    def __init__(self, num_features: int, eps: float = 1e-6):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(num_features, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        re, im = x.chunk(2, dim=1)
        mag = torch.sqrt(re * re + im * im + self.eps)
        scale = F.relu(mag + self.bias) / mag
        return torch.cat([re * scale, im * scale], dim=1)


@dataclass
class ComplexCNNConfig(ClassificationConfig):
    model_type = "complex_cnn"

    in_channels: int = 1  # complex channels (antennas)
    num_classes: int = 53
    channels: list[int] = field(default_factory=lambda: [32, 64, 128, 128])
    kernel_size: int = 7
    pool_size: int = 2
    activation: str = "crelu"  # "crelu" | "modrelu"
    dropout: float = 0.1
    magnitude_head: bool = True

    def validate(self) -> None:
        super().validate()
        if not self.channels or any(c < 1 for c in self.channels):
            raise ValueError("channels must be a non-empty list of positive ints")
        if self.activation not in ("crelu", "modrelu"):
            raise ValueError("activation must be 'crelu' or 'modrelu'")
        if self.pool_size < 1 or self.kernel_size < 1:
            raise ValueError("pool_size and kernel_size must be >= 1")


class ComplexConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int, kernel_size: int, pool: int, activation: str):
        super().__init__()
        self.conv = ComplexConv1d(cin, cout, kernel_size, bias=False)
        self.bn = ComplexBatchNorm1d(cout)
        self.act = ModReLU(cout) if activation == "modrelu" else nn.ReLU()
        self.pool = nn.AvgPool1d(pool, ceil_mode=True) if pool > 1 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # average pooling is linear, so it is a valid complex operation
        return self.pool(self.act(self.bn(self.conv(x))))


@register_model(
    name="complex_cnn",
    domains=["rf"],
    tasks=["classification"],
    paper="https://arxiv.org/abs/1705.09792",
)
class ComplexCNN(BaseSignalClassifier):
    """Complex-valued CNN classifier for IQ data (modulation recognition)."""

    config_class = ComplexCNNConfig
    _tags = {"input_type": "complex", "variable_length": True, "multichannel": True}

    def __init__(self, config: ComplexCNNConfig):
        super().__init__(config)
        blocks, cin = [], config.in_channels
        for cout in config.channels:
            blocks.append(
                ComplexConvBlock(cin, cout, config.kernel_size, config.pool_size, config.activation)
            )
            cin = cout
        self.blocks = nn.Sequential(*blocks)
        head_in = cin if config.magnitude_head else 2 * cin
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(head_in, config.num_classes)

    def _forward_features(
        self, signal: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = to_complex_channels(signal)
        if x.shape[1] != 2 * self.config.in_channels:
            raise ValueError(
                f"expected {self.config.in_channels} complex channels, got {x.shape[1] // 2}"
            )
        x = self.blocks(x)
        if self.config.magnitude_head:
            re, im = masked_mean(x, attention_mask).chunk(2, dim=1)
            feats = torch.sqrt(re * re + im * im + 1e-6)
        else:
            feats = masked_mean(x, attention_mask)
        return self.classifier(self.dropout(feats))
