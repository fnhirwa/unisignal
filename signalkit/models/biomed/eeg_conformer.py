"""EEG-Conformer: convolutional transformer for EEG decoding.

Reference: Song, Zheng, Liu & Gao (2022), EEG Conformer: Convolutional
           Transformer for EEG Decoding and Visualization. IEEE TNSRE 31.
           https://ieeexplore.ieee.org/document/9991178

Temporal conv (1 x 25) -> spatial conv across all electrodes (C x 1) -> BN ->
ELU -> average pooling (1 x 75, stride 15) -> 1x1 projection to tokens ->
transformer encoder -> MLP classifier.

The paper flattens all tokens into the classifier, which fixes the input
length (``pooling="flatten"`` with ``seq_length``). ``pooling="mean"``
(default) averages tokens instead so any trial length works.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from signalkit.base.classification import BaseSignalClassifier
from signalkit.core.config import ClassificationConfig
from signalkit.core.registry import register_model
from signalkit.nn.attention import TransformerEncoder
from signalkit.nn.layers import resize_mask


@dataclass
class EEGConformerConfig(ClassificationConfig):
    model_type = "eeg_conformer"

    in_channels: int = 22  # electrodes (BCI IV-2a)
    num_classes: int = 4
    num_filters: int = 40
    temporal_kernel: int = 25
    pool_size: int = 75
    pool_stride: int = 15
    d_model: int = 40
    n_heads: int = 10
    n_layers: int = 6
    d_ff: int = 160
    dropout: float = 0.5
    attn_dropout: float = 0.5
    pooling: str = "mean"  # "mean" | "flatten" (paper; needs seq_length)
    seq_length: Optional[int] = None  # samples per trial (1000 @ 250 Hz in the paper)
    hidden_dims: tuple[int, ...] = (256, 32)

    def validate(self) -> None:
        super().validate()
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.pooling not in ("mean", "flatten"):
            raise ValueError("pooling must be 'mean' or 'flatten'")
        if self.pooling == "flatten" and self.seq_length is None:
            raise ValueError("pooling='flatten' needs seq_length")
        if self.seq_length is not None and self.num_tokens(self.seq_length) < 1:
            raise ValueError("seq_length too short for the conv/pool front end")

    def num_tokens(self, length: int) -> int:
        t = length - self.temporal_kernel + 1
        return (t - self.pool_size) // self.pool_stride + 1


class PatchEmbedding(nn.Module):
    """Shallow ConvNet-style front end producing (B, tokens, d_model)."""

    def __init__(self, cfg: EEGConformerConfig):
        super().__init__()
        f = cfg.num_filters
        self.net = nn.Sequential(
            nn.Conv2d(1, f, (1, cfg.temporal_kernel)),
            nn.Conv2d(f, f, (cfg.in_channels, 1)),
            nn.BatchNorm2d(f),
            nn.ELU(),
            nn.AvgPool2d((1, cfg.pool_size), (1, cfg.pool_stride)),
            nn.Dropout(cfg.dropout),
        )
        self.proj = nn.Conv2d(f, cfg.d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(self.net(x.unsqueeze(1)))  # (B, D, 1, tokens)
        return x.squeeze(2).transpose(1, 2)


@register_model(
    name="eeg_conformer",
    domains=["biomedical"],
    tasks=["classification"],
    paper="https://ieeexplore.ieee.org/document/9991178",
)
class EEGConformer(BaseSignalClassifier):
    """EEG-Conformer classifier for motor imagery / ERP decoding."""

    config_class = EEGConformerConfig
    _tags = {"variable_length": True, "multichannel": True}

    def __init__(self, config: EEGConformerConfig):
        super().__init__(config)
        self.embed = PatchEmbedding(config)
        self.encoder = TransformerEncoder(
            config.n_layers,
            final_norm="layer",
            d_model=config.d_model,
            n_heads=config.n_heads,
            d_ff=config.d_ff,
            dropout=config.dropout,
            attn_dropout=config.attn_dropout,
        )
        if config.pooling == "flatten":
            self.set_tags(variable_length=False, signal_length=config.seq_length)
            head_in = config.d_model * config.num_tokens(config.seq_length)
        else:
            head_in = config.d_model
        layers, prev = [], head_in
        for h in config.hidden_dims:
            layers += [nn.Linear(prev, h), nn.ELU(), nn.Dropout(config.dropout)]
            prev = h
        layers.append(nn.Linear(prev, config.num_classes))
        self.head = nn.Sequential(*layers)

    def _forward_features(
        self, signal: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if signal.shape[-1] < self.config.temporal_kernel + self.config.pool_size - 1:
            raise ValueError(f"input of length {signal.shape[-1]} is too short for the front end")
        tokens = self.embed(signal)
        if self.config.pooling == "flatten":
            return self.head(self.encoder(tokens).flatten(1))
        mask = None
        if attention_mask is not None:
            mask = resize_mask(attention_mask, tokens.shape[1])
        x = self.encoder(tokens, key_padding_mask=mask)
        if mask is None:
            pooled = x.mean(1)
        else:
            m = mask.unsqueeze(-1).to(x.dtype)
            pooled = (x * m).sum(1) / m.sum(1).clamp_min(1.0)
        return self.head(pooled)
