"""PatchTST: A Time Series is Worth 64 Words.

Reference: Nie et al. (2023), ICLR 2023.
Paper: https://arxiv.org/abs/2211.14730

PatchTST segments a time series into patches (subseries), embeds each
patch, and processes the sequence of patch embeddings with a Transformer
encoder. Channel-independence: each channel is processed separately,
then outputs are aggregated.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from signalkit.base.classification import BaseSignalClassifier
from signalkit.core.config import BaseConfig
from signalkit.core.registry import register_model


@dataclass
class PatchTSTConfig(BaseConfig):
    in_channels: int = 1
    num_classes: int = 10
    seq_length: int = 1024  # Expected input length
    patch_length: int = 16  # Length of each patch
    stride: int = 8  # Stride between patches
    d_model: int = 128  # Transformer hidden dim
    n_heads: int = 4
    n_layers: int = 3
    d_ff: int = 256  # Feedforward dim
    dropout: float = 0.1
    head_dropout: float = 0.0
    # Forecasting
    prediction_length: int = 0  # 0 = classification mode


class PatchEmbedding(nn.Module):
    """Convert 1D signal into a sequence of patch embeddings."""

    def __init__(self, patch_length: int, stride: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.patch_length = patch_length
        self.stride = stride
        self.projection = nn.Linear(patch_length, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, time) -- single channel

        Returns:
            patches: (batch, num_patches, d_model)
        """
        # Unfold into patches: (batch, num_patches, patch_length)
        patches = x.unfold(dimension=-1, size=self.patch_length, step=self.stride)
        return self.dropout(self.projection(patches))


class TransformerEncoderBlock(nn.Module):
    """Standard Transformer encoder block with pre-norm."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm attention
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out

        # Pre-norm feedforward
        x = x + self.ff(self.norm2(x))
        return x


@register_model(
    name="patch_tst",
    domains=["audio", "rf", "biomedical", "general"],
    tasks=["classification", "forecasting"],
    paper="https://arxiv.org/abs/2211.14730",
)
class PatchTST(BaseSignalClassifier):
    """PatchTST for signal classification.

    Channel-independent: each channel is processed by the same Transformer
    backbone, then representations are aggregated across channels.
    """

    _tags = {
        "input_type": "real",
        "multichannel": True,
        "variable_length": False,  # Requires fixed length due to positional encoding
    }

    def __init__(self, config: PatchTSTConfig):
        super().__init__(config)

        # Patch embedding
        self.patch_embed = PatchEmbedding(
            config.patch_length, config.stride, config.d_model, config.dropout
        )

        # Compute number of patches
        num_patches = (config.seq_length - config.patch_length) // config.stride + 1
        self.num_patches = num_patches

        # Learnable positional encoding
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, config.d_model) * 0.02)

        # Transformer encoder
        self.encoder = nn.Sequential(
            *[
                TransformerEncoderBlock(config.d_model, config.n_heads, config.d_ff, config.dropout)
                for _ in range(config.n_layers)
            ]
        )
        self.norm = nn.LayerNorm(config.d_model)

        # Classification head
        self.head_dropout = nn.Dropout(config.head_dropout)
        # Pool across patches and channels -> classify
        self.classifier = nn.Linear(config.d_model, config.num_classes)

    def _encode_channel(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a single channel.

        Args:
            x: (batch, time)

        Returns:
            (batch, d_model) -- pooled representation
        """
        # Patch embed: (batch, num_patches, d_model)
        patches = self.patch_embed(x)
        patches = patches + self.pos_embed[:, : patches.shape[1], :]

        # Transformer
        encoded = self.encoder(patches)
        encoded = self.norm(encoded)

        # Average pool across patches
        return encoded.mean(dim=1)  # (batch, d_model)

    def _forward_features(self, signal: torch.Tensor) -> torch.Tensor:
        """
        Args:
            signal: (batch, channels, time)

        Returns:
            logits: (batch, num_classes)
        """
        batch_size, num_channels, seq_len = signal.shape

        # Process each channel independently, then average
        channel_reps = []
        for c in range(num_channels):
            rep = self._encode_channel(signal[:, c, :])
            channel_reps.append(rep)

        # Average across channels: (batch, d_model)
        x = torch.stack(channel_reps, dim=1).mean(dim=1)
        x = self.head_dropout(x)

        return self.classifier(x)
