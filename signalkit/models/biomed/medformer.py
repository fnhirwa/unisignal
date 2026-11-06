"""Medformer: multi-granularity patching transformer for medical time series.

Reference: Wang et al. (2024), Medformer: A Multi-Granularity Patching
           Transformer for Medical Time-Series Classification. NeurIPS 2024.
           https://arxiv.org/abs/2405.19363

Three ideas from the paper:

* **cross-channel patching** - a patch spans *all* channels, capturing
  inter-channel correlations (e.g. between ECG leads / EEG electrodes);
* **multi-granularity embedding** - the series is patched at several patch
  lengths, each granularity getting its own embedding and a learned
  *router* token;
* **two-stage attention** - intra-granularity self-attention over each
  granularity's (router + patches), then inter-granularity self-attention
  among the routers only, which exchanges information across scales at
  ``O(G^2)`` cost.

The classifier reads the final router tokens, so any input length works.
Granularities with the same number of patches are batched into a single
attention call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from signalkit.base.classification import BaseSignalClassifier
from signalkit.core.config import ClassificationConfig
from signalkit.core.registry import register_model
from signalkit.nn.attention import FeedForward, MultiHeadSelfAttention
from signalkit.nn.layers import sinusoidal_positions


@dataclass
class MedformerConfig(ClassificationConfig):
    model_type = "medformer"

    in_channels: int = 12
    num_classes: int = 2
    patch_lengths: list[int] = field(default_factory=lambda: [2, 4, 8, 16])
    d_model: int = 128
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int = 256
    dropout: float = 0.1
    attn_dropout: float = 0.0

    def validate(self) -> None:
        super().validate()
        if not self.patch_lengths or any(p < 1 for p in self.patch_lengths):
            raise ValueError("patch_lengths must be a non-empty list of positive ints")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")


class GranularityEmbedding(nn.Module):
    """Cross-channel patch embedding for one patch length."""

    def __init__(self, in_channels: int, patch_length: int, d_model: int, dropout: float):
        super().__init__()
        self.patch_length = patch_length
        # a conv with stride = kernel = patch length is a per-patch linear map
        self.proj = nn.Conv1d(in_channels, d_model, patch_length, stride=patch_length)
        self.router = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, C, L)`` -> ``(B, 1 + n_patches, D)`` with the router first."""
        rem = (-x.shape[-1]) % self.patch_length
        if rem:
            x = F.pad(x, (0, rem), mode="replicate")
        patches = self.proj(x).transpose(1, 2)  # (B, N, D)
        n, d = patches.shape[1], patches.shape[2]
        patches = patches + sinusoidal_positions(n, d).to(patches.device, patches.dtype)
        router = self.router.expand(x.shape[0], -1, -1)
        return self.dropout(torch.cat([router, patches], dim=1))


class TwoStageAttentionLayer(nn.Module):
    """Intra-granularity attention, then inter-granularity router attention."""

    def __init__(self, cfg: MedformerConfig):
        super().__init__()
        d = cfg.d_model
        self.intra = MultiHeadSelfAttention(d, cfg.n_heads, dropout=cfg.attn_dropout)
        self.inter = MultiHeadSelfAttention(d, cfg.n_heads, dropout=cfg.attn_dropout)
        self.ff = FeedForward(d, cfg.d_ff, cfg.dropout)
        self.norm_intra = nn.LayerNorm(d)
        self.norm_inter = nn.LayerNorm(d)
        self.norm_ff = nn.LayerNorm(d)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, seqs: list[torch.Tensor]) -> list[torch.Tensor]:
        # 1) intra-granularity, batching granularities of equal length
        out: list[Optional[torch.Tensor]] = [None] * len(seqs)
        groups: dict[int, list[int]] = {}
        for i, s in enumerate(seqs):
            groups.setdefault(s.shape[1], []).append(i)
        for idx in groups.values():
            stacked = torch.cat([seqs[i] for i in idx], dim=0)
            stacked = stacked + self.dropout(self.intra(self.norm_intra(stacked)))
            for i, chunk in zip(idx, stacked.chunk(len(idx), dim=0)):
                out[i] = chunk
        # 2) inter-granularity among routers
        routers = torch.stack([s[:, 0] for s in out], dim=1)  # (B, G, D)
        routers = routers + self.dropout(self.inter(self.norm_inter(routers)))
        seqs = [torch.cat([routers[:, g : g + 1], s[:, 1:]], dim=1) for g, s in enumerate(out)]
        # 3) position-wise feed-forward on every token
        lengths = [s.shape[1] for s in seqs]
        flat = torch.cat(seqs, dim=1)
        flat = flat + self.dropout(self.ff(self.norm_ff(flat)))
        return list(flat.split(lengths, dim=1))


@register_model(
    name="medformer",
    domains=["biomedical"],
    tasks=["classification"],
    paper="https://arxiv.org/abs/2405.19363",
)
class Medformer(BaseSignalClassifier):
    """Medformer classifier for ECG / EEG time series."""

    config_class = MedformerConfig
    _tags = {"variable_length": True, "multichannel": True}

    def __init__(self, config: MedformerConfig):
        super().__init__(config)
        self.embeddings = nn.ModuleList(
            GranularityEmbedding(config.in_channels, p, config.d_model, config.dropout)
            for p in config.patch_lengths
        )
        self.layers = nn.ModuleList(TwoStageAttentionLayer(config) for _ in range(config.n_layers))
        self.norm = nn.LayerNorm(config.d_model)
        self.classifier = nn.Linear(config.d_model * len(config.patch_lengths), config.num_classes)

    def _forward_features(self, signal: torch.Tensor) -> torch.Tensor:
        seqs = [emb(signal) for emb in self.embeddings]
        for layer in self.layers:
            seqs = layer(seqs)
        routers = torch.cat([self.norm(s[:, 0]) for s in seqs], dim=-1)  # (B, G*D)
        return self.classifier(routers)
