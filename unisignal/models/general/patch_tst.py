"""PatchTST: A Time Series is Worth 64 Words.

Reference: Nie et al. (2023), ICLR 2023.
Paper: https://arxiv.org/abs/2211.14730

PatchTST segments a series into patches, embeds each patch, and processes
the patch sequence with a Transformer encoder. Channel independence: all
channels share one backbone. Here the channel dimension is folded into the
batch (B*C sequences) so every channel is encoded in a single fused pass,
and attention uses SDPA kernels.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from unisignal.base.classification import BaseSignalClassifier
from unisignal.base.forecasting import BaseSignalForecaster
from unisignal.core.config import ClassificationConfig
from unisignal.core.registry import register_model
from unisignal.nn.attention import TransformerEncoder
from unisignal.nn.layers import RevIN, resize_mask


@dataclass
class PatchTSTConfig(ClassificationConfig):
    model_type = "patch_tst"

    in_channels: int = 1
    num_classes: int = 10
    seq_length: int = 1024  # Expected input length (context length for forecasting)
    patch_length: int = 16
    stride: int = 8
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3
    d_ff: int = 256
    dropout: float = 0.1
    attn_dropout: float = 0.0
    head_dropout: float = 0.0
    norm: str = "layer"  # "layer" or "batch" (the paper uses batch norm)
    padding_patch: bool = False  # Replicate-pad `stride` steps at the end (extra patch)
    revin: bool = True  # Reversible instance norm (forecasting)
    # Forecasting
    prediction_length: int = 0  # 0 = classification mode

    def validate(self) -> None:
        super().validate()
        if self.patch_length < 1 or self.stride < 1:
            raise ValueError("patch_length and stride must be >= 1")
        if self.seq_length < self.patch_length:
            raise ValueError("seq_length must be >= patch_length")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

    @property
    def num_patches(self) -> int:
        n = (self.seq_length - self.patch_length) // self.stride + 1
        return n + 1 if self.padding_patch else n


_DEFAULT_CONTEXT = 512
_SEQ_LENGTH_DEPRECATION = (
    "`seq_length` is deprecated for PatchTSTForecasterConfig; use `context_length` "
    "(the name every UniSignal forecaster uses)"
)


@dataclass
class PatchTSTForecasterConfig(PatchTSTConfig):
    """PatchTST forecaster config.

    ``context_length`` is the input window, as for every other forecaster.
    ``seq_length`` is a deprecated alias kept for backward compatibility; it
    always mirrors ``context_length`` (the shared backbone reads it), and
    configs saved by older versions with only ``seq_length`` load silently.
    """

    model_type = "patch_tst_forecaster"

    num_classes: Optional[int] = None
    seq_length: Optional[int] = None  # deprecated alias of context_length
    prediction_length: int = 96
    context_length: Optional[int] = None  # defaults to 512

    def __post_init__(self):
        ctx, seq = self.context_length, self.seq_length
        if ctx is None:
            if seq is not None:
                warnings.warn(_SEQ_LENGTH_DEPRECATION, DeprecationWarning, stacklevel=3)
            ctx = seq if seq is not None else _DEFAULT_CONTEXT
        elif seq is not None and seq != ctx:
            raise ValueError(
                f"context_length={ctx} and its deprecated alias seq_length={seq} disagree"
            )
        self.context_length = ctx
        super().__post_init__()

    def validate(self) -> None:
        self.seq_length = self.context_length  # keep the alias in sync (also after update())
        super().validate()
        if self.prediction_length < 1:
            raise ValueError("prediction_length must be >= 1 for forecasting")

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any]) -> PatchTSTForecasterConfig:
        d = dict(config_dict)
        if d.get("context_length") is None and d.get("seq_length") is not None:
            d["context_length"] = d.pop("seq_length")  # config saved by an older version
        return super().from_dict(d)

    def update(self, **kwargs: Any) -> PatchTSTForecasterConfig:
        if "seq_length" in kwargs:
            seq = kwargs.pop("seq_length")
            warnings.warn(_SEQ_LENGTH_DEPRECATION, DeprecationWarning, stacklevel=2)
            if kwargs.setdefault("context_length", seq) != seq:
                raise ValueError("context_length and its deprecated alias seq_length disagree")
        return super().update(**kwargs)


class PatchEmbedding(nn.Module):
    """Convert (batch, time) series into (batch, num_patches, d_model)."""

    def __init__(
        self,
        patch_length: int,
        stride: int,
        d_model: int,
        dropout: float = 0.1,
        padding_patch: bool = False,
    ):
        super().__init__()
        self.patch_length = patch_length
        self.stride = stride
        self.padding_patch = padding_patch
        self.projection = nn.Linear(patch_length, d_model)
        self.dropout = nn.Dropout(dropout)

    def unfold(self, x: torch.Tensor) -> torch.Tensor:
        if self.padding_patch:
            x = F.pad(x.unsqueeze(1), (0, self.stride), mode="replicate").squeeze(1)
        return x.unfold(dimension=-1, size=self.patch_length, step=self.stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.projection(self.unfold(x)))


class _PatchTSTBackbone(nn.Module):
    """Shared patch embedding + positional encoding + encoder."""

    def __init__(self, config: PatchTSTConfig):
        super().__init__()
        self.num_patches = config.num_patches
        self.patch_embed = PatchEmbedding(
            config.patch_length, config.stride, config.d_model, config.dropout, config.padding_patch
        )
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, config.d_model) * 0.02)
        self.encoder = TransformerEncoder(
            n_layers=config.n_layers,
            final_norm=config.norm,
            d_model=config.d_model,
            n_heads=config.n_heads,
            d_ff=config.d_ff,
            dropout=config.dropout,
            attn_dropout=config.attn_dropout,
            norm=config.norm,
        )

    def positions(self, n: int) -> torch.Tensor:
        if n <= self.num_patches:
            return self.pos_embed[:, :n]
        # Longer than trained length: linearly interpolate the learned table.
        return F.interpolate(
            self.pos_embed.transpose(1, 2), size=n, mode="linear", align_corners=True
        ).transpose(1, 2)

    def forward(self, x: torch.Tensor, patch_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: (N, time) -> (N, num_patches, d_model)."""
        patches = self.patch_embed(x)
        patches = patches + self.positions(patches.shape[1])
        return self.encoder(patches, key_padding_mask=patch_mask)


def _patch_mask(
    mask: torch.Tensor, num_patches: int, stride: int, patch_length: int, channels: int
) -> torch.Tensor:
    """(B, T) sample mask -> (B*C, num_patches) mask; a patch is valid if it starts
    on a valid sample."""
    starts = torch.arange(num_patches, device=mask.device) * stride
    starts = starts.clamp_max(mask.shape[-1] - 1)
    pm = mask[:, starts]
    pm[:, 0] = True  # never mask out every token
    return pm.repeat_interleave(channels, dim=0)


@register_model(
    name="patch_tst",
    domains=["audio", "rf", "biomedical", "general"],
    tasks=["classification"],
    paper="https://arxiv.org/abs/2211.14730",
)
class PatchTST(BaseSignalClassifier):
    """PatchTST for signal classification (channel-independent backbone)."""

    config_class = PatchTSTConfig
    _tags = {"variable_length": False}

    def __init__(self, config: PatchTSTConfig):
        super().__init__(config)
        self.backbone = _PatchTSTBackbone(config)
        self.num_patches = self.backbone.num_patches
        self.head_dropout = nn.Dropout(config.head_dropout)
        self.classifier = nn.Linear(config.d_model, config.num_classes)

    def encode(
        self, signal: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """(B, C, T) -> ((B, C, num_patches, d_model), patch mask or None)."""
        b, c, t = signal.shape
        patch_mask = None
        if attention_mask is not None:
            n = self.backbone.patch_embed.unfold(signal[:1, 0]).shape[1]
            patch_mask = _patch_mask(
                resize_mask(attention_mask, t), n, self.config.stride, self.config.patch_length, c
            )
        z = self.backbone(signal.reshape(b * c, t), patch_mask)
        return z.view(b, c, z.shape[1], z.shape[2]), patch_mask

    def _forward_features(
        self, signal: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        z, patch_mask = self.encode(signal, attention_mask)
        if patch_mask is None:
            pooled = z.mean(dim=(1, 2))
        else:
            m = patch_mask.view(z.shape[0], z.shape[1], z.shape[2], 1).to(z.dtype)
            pooled = (z * m).sum(dim=(1, 2)) / m.sum(dim=(1, 2)).clamp_min(1.0)
        return self.classifier(self.head_dropout(pooled))


@register_model(
    name="patch_tst_forecaster",
    domains=["audio", "rf", "biomedical", "general"],
    tasks=["forecasting"],
    paper="https://arxiv.org/abs/2211.14730",
)
class PatchTSTForecaster(BaseSignalForecaster):
    """PatchTST forecaster with RevIN and a flatten-linear head (as in the paper)."""

    config_class = PatchTSTForecasterConfig
    _tags = {"variable_length": False}

    def __init__(self, config: PatchTSTForecasterConfig):
        super().__init__(config)
        self.backbone = _PatchTSTBackbone(config)
        self.revin = RevIN(config.in_channels) if config.revin else None
        self.head = nn.Sequential(
            nn.Flatten(start_dim=-2),
            nn.Dropout(config.head_dropout),
            nn.Linear(self.backbone.num_patches * config.d_model, config.prediction_length),
        )

    def _forecast(self, past: torch.Tensor) -> torch.Tensor:
        b, c, t = past.shape
        if t != self.config.context_length:
            raise ValueError(f"Expected context length {self.config.context_length}, got {t}")
        x = self.revin.normalize(past) if self.revin is not None else past
        z = self.backbone(x.reshape(b * c, t))  # (B*C, N, D)
        y = self.head(z).view(b, c, self.prediction_length)
        return self.revin.denormalize(y) if self.revin is not None else y
