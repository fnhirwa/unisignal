"""Reusable 1D layers shared across model families."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def resize_mask(mask: torch.Tensor, length: int) -> torch.Tensor:
    """Resize a (batch, T) bool mask to (batch, length) by nearest sampling."""
    if mask.shape[-1] == length:
        return mask
    idx = torch.div(
        torch.arange(length, device=mask.device) * mask.shape[-1], length, rounding_mode="floor"
    )
    return mask.index_select(-1, idx)


def masked_mean(x: torch.Tensor, mask: Optional[torch.Tensor], dim: int = -1) -> torch.Tensor:
    """Mean of ``x`` over ``dim`` counting only positions where ``mask`` is True.

    Args:
        x: (batch, channels, time) when dim=-1.
        mask: (batch, time) bool or None (plain mean).
    """
    if mask is None:
        return x.mean(dim=dim)
    mask = resize_mask(mask, x.shape[dim]).to(x.dtype).unsqueeze(1)
    return (x * mask).sum(dim=dim) / mask.sum(dim=dim).clamp_min(1.0)


class MaskedGlobalAvgPool1d(nn.Module):
    """Global average pooling over time that ignores padded positions."""

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return masked_mean(x, mask)


class CausalConv1d(nn.Conv1d):
    """Causal convolution via left padding only.

    Pads ``(k-1)*d`` zeros on the left and runs an unpadded conv, avoiding
    the 2x wasted compute of symmetric-pad-then-slice implementations.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        bias: bool = True,
        groups: int = 1,
    ):
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            dilation=dilation,
            padding=0,
            bias=bias,
            groups=groups,
        )
        self.left_pad = (kernel_size - 1) * dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.left_pad:
            x = F.pad(x, (self.left_pad, 0))
        return super().forward(x)


class ConvNormAct1d(nn.Sequential):
    """Conv1d ('same' padding) -> BatchNorm1d -> activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        activation: Optional[type[nn.Module]] = nn.ReLU,
    ):
        padding = "same" if stride == 1 else (kernel_size - 1) // 2 * dilation
        layers: list[nn.Module] = [
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm1d(out_channels),
        ]
        if activation is not None:
            layers.append(activation())
        super().__init__(*layers)


class SqueezeExcitation1d(nn.Module):
    """Channel attention (Hu et al. 2018) for (batch, channels, time)."""

    def __init__(self, channels: int, bottleneck: int = 128):
        super().__init__()
        self.fc1 = nn.Conv1d(channels, bottleneck, 1)
        self.fc2 = nn.Conv1d(bottleneck, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=-1, keepdim=True)
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return x * s


class RevIN(nn.Module):
    """Reversible instance normalization (Kim et al., ICLR 2022).

    Normalizes each (sample, channel) series by its own statistics before the
    model and restores them on the output, which mitigates distribution shift
    in forecasting.
    """

    def __init__(self, num_channels: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(1, num_channels, 1))
            self.bias = nn.Parameter(torch.zeros(1, num_channels, 1))
        self._mean: Optional[torch.Tensor] = None
        self._std: Optional[torch.Tensor] = None

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, channels, time)."""
        self._mean = x.mean(dim=-1, keepdim=True).detach()
        self._std = torch.sqrt(x.var(dim=-1, keepdim=True, unbiased=False) + self.eps).detach()
        x = (x - self._mean) / self._std
        if self.affine:
            x = x * self.weight + self.bias
        return x

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        if self._mean is None:
            raise RuntimeError("RevIN.denormalize called before normalize")
        if self.affine:
            x = (x - self.bias) / (self.weight + self.eps * self.eps)
        return x * self._std + self._mean


def sinusoidal_positions(length: int, dim: int) -> torch.Tensor:
    """(length, dim) fixed sinusoidal position encodings."""
    pos = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: dim // 2])
    return pe
