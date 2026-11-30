"""Conv-TasNet: fully-convolutional time-domain audio separation.

Reference: Luo & Mesgarani (2019), Conv-TasNet: Surpassing Ideal
           Time-Frequency Magnitude Masking for Speech Separation.
           IEEE/ACM TASLP 27(8). https://arxiv.org/abs/1809.07454

Encoder (learned filterbank, N filters of length L, hop L/2) -> temporal
convolutional network separator (R repeats of X dilated depthwise-separable
blocks) estimating one mask per source -> transposed-conv decoder.

Defaults are the paper's best non-causal configuration
(N=512, L=16, B=128, H=512, Sc=128, P=3, X=8, R=3, gLN). ``causal=True``
switches to cumulative layer norm and left-only padding for streaming.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from unisignal.base.separation import BaseSignalSeparator
from unisignal.core.config import SeparationConfig
from unisignal.core.registry import register_model


@dataclass
class ConvTasNetConfig(SeparationConfig):
    model_type = "conv_tasnet"

    num_sources: int = 2
    in_channels: int = 1
    num_filters: int = 512  # N
    filter_length: int = 16  # L (samples)
    bottleneck: int = 128  # B
    hidden: int = 512  # H
    skip: int = 128  # Sc (0 disables skip connections)
    kernel_size: int = 3  # P
    num_blocks: int = 8  # X
    num_repeats: int = 3  # R
    norm: str = "gLN"  # "gLN" | "cLN" | "BN"
    causal: bool = False
    mask_activation: str = "relu"  # "relu" | "sigmoid" | "softmax"
    permutation_invariant: bool = True
    sample_rate: Optional[int] = 8000

    def validate(self) -> None:
        super().validate()
        if self.filter_length < 2 or self.filter_length % 2:
            raise ValueError("filter_length must be an even integer >= 2")
        if self.norm not in ("gLN", "cLN", "BN"):
            raise ValueError("norm must be one of gLN, cLN, BN")
        if self.causal and self.norm == "gLN":
            raise ValueError("gLN looks at the whole utterance; use norm='cLN' when causal")
        if self.mask_activation not in ("relu", "sigmoid", "softmax"):
            raise ValueError("mask_activation must be relu, sigmoid or softmax")
        if min(self.num_filters, self.bottleneck, self.hidden, self.kernel_size) < 1:
            raise ValueError("layer sizes must be >= 1")
        if self.num_blocks < 1 or self.num_repeats < 1 or self.skip < 0:
            raise ValueError("num_blocks/num_repeats must be >= 1 and skip >= 0")


class GlobalLayerNorm(nn.Module):
    """gLN: normalise over channels *and* time (per utterance)."""

    def __init__(self, channels: int, eps: float = 1e-8):
        super().__init__()
        self.norm = nn.GroupNorm(1, channels, eps=eps)  # fused kernel, same maths

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


class CumulativeLayerNorm(nn.Module):
    """cLN: statistics over channels and all *past* frames (causal)."""

    def __init__(self, channels: int, eps: float = 1e-8):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(1, channels, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        count = c * torch.arange(1, x.shape[-1] + 1, device=x.device, dtype=x.dtype)
        cum_sum = x.sum(1).cumsum(-1)
        cum_pow = x.pow(2).sum(1).cumsum(-1)
        mean = cum_sum / count
        var = (cum_pow / count - mean.pow(2)).clamp_min(0.0)
        x = (x - mean.unsqueeze(1)) / (var.unsqueeze(1) + self.eps).sqrt()
        return x * self.gamma + self.beta


def make_tasnet_norm(kind: str, channels: int) -> nn.Module:
    if kind == "gLN":
        return GlobalLayerNorm(channels)
    if kind == "cLN":
        return CumulativeLayerNorm(channels)
    return nn.BatchNorm1d(channels)


class TemporalBlock(nn.Module):
    """1x1 conv -> PReLU -> norm -> dilated depthwise conv -> PReLU -> norm."""

    def __init__(self, cfg: ConvTasNetConfig, dilation: int, last: bool = False):
        super().__init__()
        b, h, k = cfg.bottleneck, cfg.hidden, cfg.kernel_size
        self.causal = cfg.causal
        self.pad = dilation * (k - 1)
        self.in_conv = nn.Conv1d(b, h, 1)
        self.act1 = nn.PReLU()
        self.norm1 = make_tasnet_norm(cfg.norm, h)
        self.dconv = nn.Conv1d(h, h, k, dilation=dilation, groups=h)
        self.act2 = nn.PReLU()
        self.norm2 = make_tasnet_norm(cfg.norm, h)
        # with skip connections the last block's residual output is never read;
        # dropping it avoids dead parameters (which DDP rejects)
        self.res_conv = None if (last and cfg.skip > 0) else nn.Conv1d(h, b, 1)
        self.skip_conv = nn.Conv1d(h, cfg.skip, 1) if cfg.skip > 0 else None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        y = self.norm1(self.act1(self.in_conv(x)))
        pad = (self.pad, 0) if self.causal else (self.pad // 2, self.pad - self.pad // 2)
        y = self.norm2(self.act2(self.dconv(F.pad(y, pad))))
        skip = self.skip_conv(y) if self.skip_conv is not None else None
        out = x + self.res_conv(y) if self.res_conv is not None else x
        return out, skip


class TCNSeparator(nn.Module):
    def __init__(self, cfg: ConvTasNetConfig):
        super().__init__()
        n, b = cfg.num_filters, cfg.bottleneck
        self.num_sources = cfg.num_sources
        self.mask_activation = cfg.mask_activation
        self.in_norm = make_tasnet_norm(cfg.norm, n)
        self.in_conv = nn.Conv1d(n, b, 1)
        n_blocks = cfg.num_repeats * cfg.num_blocks
        self.blocks = nn.ModuleList(
            TemporalBlock(cfg, 2 ** (i % cfg.num_blocks), last=i == n_blocks - 1)
            for i in range(n_blocks)
        )
        out_in = cfg.skip if cfg.skip > 0 else b
        self.out = nn.Sequential(nn.PReLU(), nn.Conv1d(out_in, cfg.num_sources * n, 1))

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        x = self.in_conv(self.in_norm(w))
        skip_sum = None
        for block in self.blocks:
            x, skip = block(x)
            if skip is not None:
                skip_sum = skip if skip_sum is None else skip_sum + skip
        feats = skip_sum if skip_sum is not None else x
        logits = self.out(feats).view(w.shape[0], self.num_sources, w.shape[1], w.shape[2])
        if self.mask_activation == "sigmoid":
            return torch.sigmoid(logits)
        if self.mask_activation == "softmax":
            return torch.softmax(logits, dim=1)
        return F.relu(logits)


@register_model(
    name="conv_tasnet",
    domains=["audio", "rf", "biomedical"],
    tasks=["separation"],
    paper="https://arxiv.org/abs/1809.07454",
)
class ConvTasNet(BaseSignalSeparator):
    """Conv-TasNet source separator.

    ``forward(mixture)`` takes ``(B, T)`` or ``(B, C, T)`` and returns
    estimates of shape ``(B, num_sources, T)``.
    """

    config_class = ConvTasNetConfig
    _tags = {"variable_length": True}

    def __init__(self, config: ConvTasNetConfig):
        super().__init__(config)
        self.set_tags(causal=config.causal, multichannel=config.in_channels > 1)
        n, L = config.num_filters, config.filter_length
        self.stride = L // 2
        self.encoder = nn.Conv1d(config.in_channels, n, L, stride=self.stride, bias=False)
        self.separator = TCNSeparator(config)
        self.decoder = nn.ConvTranspose1d(n, 1, L, stride=self.stride, bias=False)

    @property
    def receptive_field(self) -> int:
        """Receptive field of the separator in samples."""
        cfg = self.config
        frames = 1 + cfg.num_repeats * (cfg.kernel_size - 1) * (2**cfg.num_blocks - 1)
        return (frames - 1) * self.stride + cfg.filter_length

    def _separate(self, mixture: torch.Tensor) -> torch.Tensor:
        if mixture.dim() == 2:
            mixture = mixture.unsqueeze(1)
        if mixture.shape[1] != self.config.in_channels:
            raise ValueError(
                f"expected {self.config.in_channels} input channels, got {mixture.shape[1]}"
            )
        length = mixture.shape[-1]
        L, s = self.config.filter_length, self.stride
        # pad so that every sample is covered by two full encoder windows
        rest = (s - (length - L) % s) % s if length > L else L - length
        x = F.pad(mixture, (s, s + rest))
        w = F.relu(self.encoder(x))  # (B, N, frames)
        masks = self.separator(w)  # (B, S, N, frames)
        b, S, n, frames = masks.shape
        masked = (masks * w.unsqueeze(1)).view(b * S, n, frames)
        out = self.decoder(masked).view(b, S, -1)
        return out[..., s : s + length]
