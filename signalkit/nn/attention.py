"""Attention and Transformer blocks built on fused SDPA kernels.

`torch.nn.functional.scaled_dot_product_attention` dispatches to
FlashAttention / memory-efficient / cuDNN kernels when available, which is
substantially faster and lighter than `nn.MultiheadAttention` in training
mode (where the latter falls back to the unfused math path).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
    """Self-attention with a fused QKV projection and SDPA."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.proj = nn.Linear(d_model, d_model, bias=bias)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            x: (batch, seq, d_model)
            key_padding_mask: (batch, seq) bool, True = valid token.
            is_causal: apply a causal mask.
        """
        b, n, d = x.shape
        qkv = self.qkv(x).view(b, n, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each (b, h, n, hd)

        attn_mask = None
        if key_padding_mask is not None:
            attn_mask = key_padding_mask[:, None, None, :].to(torch.bool)
            if is_causal:
                causal = torch.ones(n, n, dtype=torch.bool, device=x.device).tril()
                attn_mask = attn_mask & causal
                is_causal = False

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )
        return self.proj(out.transpose(1, 2).reshape(b, n, d))


class _TransposedBatchNorm(nn.Module):
    """BatchNorm1d over the feature dim of (batch, seq, d) tensors."""

    def __init__(self, d_model: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(x.transpose(1, 2)).transpose(1, 2)


def make_norm(kind: str, d_model: int) -> nn.Module:
    if kind == "layer":
        return nn.LayerNorm(d_model)
    if kind == "batch":
        return _TransposedBatchNorm(d_model)
    raise ValueError(f"Unknown norm '{kind}' (expected 'layer' or 'batch')")


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0, activation: str = "gelu"):
        super().__init__()
        act = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU}[activation]
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            act(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerEncoderLayer(nn.Module):
    """Transformer encoder layer (pre-norm by default) using SDPA."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        attn_dropout: float = 0.0,
        activation: str = "gelu",
        norm: str = "layer",
        norm_first: bool = True,
    ):
        super().__init__()
        self.norm_first = norm_first
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout=attn_dropout)
        self.ff = FeedForward(d_model, d_ff, dropout, activation)
        self.norm1 = make_norm(norm, d_model)
        self.norm2 = make_norm(norm, d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        if self.norm_first:
            x = x + self.drop1(self.attn(self.norm1(x), key_padding_mask, is_causal))
            x = x + self.drop2(self.ff(self.norm2(x)))
        else:
            x = self.norm1(x + self.drop1(self.attn(x, key_padding_mask, is_causal)))
            x = self.norm2(x + self.drop2(self.ff(x)))
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, n_layers: int, final_norm: Optional[str] = "layer", **layer_kwargs):
        super().__init__()
        self.layers = nn.ModuleList(
            [TransformerEncoderLayer(**layer_kwargs) for _ in range(n_layers)]
        )
        d_model = layer_kwargs["d_model"]
        self.norm = make_norm(final_norm, d_model) if final_norm else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, key_padding_mask, is_causal)
        return self.norm(x)
