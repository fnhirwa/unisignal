"""ModernTCN: a modern pure-convolution structure for time series.

Reference: Luo & Wang (2024), ModernTCN: A Modern Pure Convolution Structure
           for General Time Series Analysis. ICLR 2024.
           https://openreview.net/forum?id=vpJMJerXHU

Each variable is patch-embedded independently, then every block applies

* a large-kernel depthwise conv over time (per variable, per feature),
* ConvFFN1: a grouped pointwise MLP mixing features *within* each variable,
* ConvFFN2: a grouped pointwise MLP mixing variables *within* each feature,

with a residual connection. All three are grouped convolutions on a single
``(B, M*D, N)`` tensor, so no reshapes sit on the hot path.

Like RepLKNet, the large kernel is trained with a parallel small-kernel
branch; `reparameterize()` folds both branches and their batch norms into a
single conv for inference (identical outputs, one kernel launch).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from signalkit.base.classification import BaseSignalClassifier
from signalkit.base.forecasting import BaseSignalForecaster
from signalkit.core.config import ClassificationConfig, ForecastingConfig
from signalkit.core.registry import register_model
from signalkit.nn.layers import RevIN, masked_mean


def _fuse_conv_bn(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> tuple[torch.Tensor, torch.Tensor]:
    std = (bn.running_var + bn.eps).sqrt()
    scale = bn.weight / std
    weight = conv.weight * scale.view(-1, 1, 1)
    bias = bn.bias - bn.running_mean * scale
    if conv.bias is not None:
        bias = bias + conv.bias * scale
    return weight, bias


class ReparamLargeKernelConv(nn.Module):
    """Depthwise large-kernel conv + BN with a parallel small-kernel branch."""

    def __init__(self, channels: int, kernel_size: int, small_kernel: Optional[int]):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.large = nn.Conv1d(
            channels, channels, kernel_size, padding=kernel_size // 2, groups=channels, bias=False
        )
        self.large_bn = nn.BatchNorm1d(channels)
        self.small = self.small_bn = None
        if small_kernel:
            self.small = nn.Conv1d(
                channels,
                channels,
                small_kernel,
                padding=small_kernel // 2,
                groups=channels,
                bias=False,
            )
            self.small_bn = nn.BatchNorm1d(channels)
        self.fused: Optional[nn.Conv1d] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused is not None:
            return self.fused(x)
        out = self.large_bn(self.large(x))
        if self.small is not None:
            out = out + self.small_bn(self.small(x))
        return out

    @torch.no_grad()
    def reparameterize(self) -> None:
        """Fold branches and BNs into one conv (uses BN running statistics)."""
        if self.fused is not None:
            return
        w, b = _fuse_conv_bn(self.large, self.large_bn)
        if self.small is not None:
            ws, bs = _fuse_conv_bn(self.small, self.small_bn)
            pad = (self.kernel_size - ws.shape[-1]) // 2
            w = w + F.pad(ws, (pad, pad))
            b = b + bs
        fused = nn.Conv1d(
            self.channels,
            self.channels,
            self.kernel_size,
            padding=self.kernel_size // 2,
            groups=self.channels,
        ).to(w.device, w.dtype)
        fused.weight.copy_(w)
        fused.bias.copy_(b)
        self.fused = fused
        del self.large, self.large_bn, self.small, self.small_bn
        self.large = self.large_bn = self.small = self.small_bn = None


class ModernTCNBlock(nn.Module):
    def __init__(
        self,
        num_vars: int,
        d_model: int,
        kernel_size: int,
        small_kernel: Optional[int],
        ffn_ratio: int,
        dropout: float,
    ):
        super().__init__()
        m, d, r = num_vars, d_model, ffn_ratio
        self.m, self.d = m, d
        self.dw = ReparamLargeKernelConv(m * d, kernel_size, small_kernel)
        # ConvFFN1: features within each variable (groups = M)
        self.ffn1 = nn.Sequential(
            nn.Conv1d(m * d, m * d * r, 1, groups=m),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(m * d * r, m * d, 1, groups=m),
            nn.Dropout(dropout),
        )
        # ConvFFN2: variables within each feature (groups = D)
        self.ffn2 = nn.Sequential(
            nn.Conv1d(d * m, d * m * r, 1, groups=d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d * m * r, d * m, 1, groups=d),
            nn.Dropout(dropout),
        )

    def _swap(self, x: torch.Tensor, a: int, b: int) -> torch.Tensor:
        """(B, a*b, N) -> (B, b*a, N): reorder the grouped channel layout."""
        bsz, _, n = x.shape
        return x.view(bsz, a, b, n).transpose(1, 2).reshape(bsz, a * b, n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, M*D, N), variable-major
        y = self.ffn1(self.dw(x))
        y = self._swap(self.ffn2(self._swap(y, self.m, self.d)), self.d, self.m)
        return x + y


class ModernTCNBackbone(nn.Module):
    def __init__(self, cfg, num_vars: int):
        super().__init__()
        self.m, self.d = num_vars, cfg.d_model
        self.patch_size, self.patch_stride = cfg.patch_size, cfg.patch_stride
        self.stem = nn.Conv1d(1, cfg.d_model, cfg.patch_size, stride=cfg.patch_stride)
        self.stem_norm = nn.BatchNorm1d(cfg.d_model)
        self.blocks = nn.Sequential(
            *[
                ModernTCNBlock(
                    num_vars,
                    cfg.d_model,
                    cfg.kernel_size,
                    cfg.small_kernel,
                    cfg.ffn_ratio,
                    cfg.dropout,
                )
                for _ in range(cfg.num_blocks)
            ]
        )

    def num_patches(self, length: int) -> int:
        padded = max(length, self.patch_size) + (self.patch_size - self.patch_stride)
        return (padded - self.patch_size) // self.patch_stride + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, M, L)`` -> ``(B, M, D, N)``."""
        b, m, length = x.shape
        if m != self.m:
            raise ValueError(f"expected {self.m} variables, got {m}")
        tail = self.patch_size - self.patch_stride + max(0, self.patch_size - length)
        x = F.pad(x, (0, tail), mode="replicate") if tail > 0 else x
        z = self.stem_norm(self.stem(x.reshape(b * m, 1, -1)))  # (B*M, D, N)
        n = z.shape[-1]
        z = self.blocks(z.view(b, m * self.d, n))
        return z.view(b, m, self.d, n)


def _validate(cfg) -> None:
    if cfg.patch_stride < 1 or cfg.patch_size < cfg.patch_stride:
        raise ValueError("need 1 <= patch_stride <= patch_size")
    if cfg.kernel_size % 2 == 0 or (cfg.small_kernel and cfg.small_kernel % 2 == 0):
        raise ValueError("kernel sizes must be odd")
    if cfg.small_kernel and cfg.small_kernel > cfg.kernel_size:
        raise ValueError("small_kernel must not exceed kernel_size")
    if min(cfg.d_model, cfg.ffn_ratio, cfg.num_blocks) < 1:
        raise ValueError("d_model, ffn_ratio and num_blocks must be >= 1")


@dataclass
class ModernTCNConfig(ClassificationConfig):
    model_type = "modern_tcn"

    in_channels: int = 1
    num_classes: int = 2
    patch_size: int = 8
    patch_stride: int = 4
    d_model: int = 64
    kernel_size: int = 51
    small_kernel: Optional[int] = 5
    ffn_ratio: int = 2
    num_blocks: int = 2
    dropout: float = 0.1
    head_dropout: float = 0.0

    def validate(self) -> None:
        super().validate()
        _validate(self)


class _ReparamMixin:
    def reparameterize(self):
        """Fold every large/small kernel branch for fast inference (in place)."""
        for m in self.modules():
            if isinstance(m, ReparamLargeKernelConv):
                m.reparameterize()
        return self


@register_model(
    name="modern_tcn",
    domains=["audio", "rf", "biomedical", "general"],
    tasks=["classification"],
    paper="https://openreview.net/forum?id=vpJMJerXHU",
)
class ModernTCN(_ReparamMixin, BaseSignalClassifier):
    """ModernTCN classifier (mean-pooled over patches, any length)."""

    config_class = ModernTCNConfig
    _tags = {"variable_length": True, "multichannel": True}

    def __init__(self, config: ModernTCNConfig):
        super().__init__(config)
        self.backbone = ModernTCNBackbone(config, config.in_channels)
        self.dropout = nn.Dropout(config.head_dropout)
        self.classifier = nn.Linear(config.in_channels * config.d_model, config.num_classes)

    def _forward_features(
        self, signal: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        z = self.backbone(signal)  # (B, M, D, N)
        b, m, d, n = z.shape
        pooled = masked_mean(z.view(b, m * d, n), attention_mask)
        return self.classifier(self.dropout(pooled))


@dataclass
class ModernTCNForecasterConfig(ForecastingConfig):
    model_type = "modern_tcn_forecaster"

    in_channels: int = 1
    context_length: int = 336
    prediction_length: int = 96
    patch_size: int = 8
    patch_stride: int = 4
    d_model: int = 64
    kernel_size: int = 51
    small_kernel: Optional[int] = 5
    ffn_ratio: int = 2
    num_blocks: int = 2
    dropout: float = 0.1
    head_dropout: float = 0.0
    revin: bool = True

    def validate(self) -> None:
        super().validate()
        _validate(self)


@register_model(
    name="modern_tcn_forecaster",
    domains=["general", "biomedical"],
    tasks=["forecasting"],
    paper="https://openreview.net/forum?id=vpJMJerXHU",
)
class ModernTCNForecaster(_ReparamMixin, BaseSignalForecaster):
    """ModernTCN forecaster with a per-variable flatten head and RevIN."""

    config_class = ModernTCNForecasterConfig

    def __init__(self, config: ModernTCNForecasterConfig):
        super().__init__(config)
        self.backbone = ModernTCNBackbone(config, config.in_channels)
        self.revin = RevIN(config.in_channels) if config.revin else None
        n = self.backbone.num_patches(config.context_length)
        self.head = nn.Sequential(
            nn.Dropout(config.head_dropout),
            nn.Linear(config.d_model * n, config.prediction_length),
        )

    def _forecast(self, past: torch.Tensor) -> torch.Tensor:
        if past.shape[-1] != self.config.context_length:
            raise ValueError(
                f"expected context of length {self.config.context_length}, got {past.shape[-1]}"
            )
        x = self.revin.normalize(past) if self.revin is not None else past
        z = self.backbone(x)  # (B, M, D, N)
        y = self.head(z.flatten(2))  # (B, M, H)
        return self.revin.denormalize(y) if self.revin is not None else y
