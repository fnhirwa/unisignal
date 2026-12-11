"""Streaming recurrent classifier for raw multichannel signals.

Frames the signal into non-overlapping windows of ``frame_size`` samples,
embeds each frame and runs a `RecurrentStack` (RG-LRU by default; sLSTM,
mLSTM, minGRU, Mamba-2 or hybrids are configurable). Because every mixer
carries an explicit state, `RecurrentClassifier.stream` consumes a live signal
in chunks of any size with constant memory and gives the same logits as a
single forward pass over the concatenated signal (for whole frames), for both
``"last"`` and ``"mean"`` pooling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from unisignal.base.classification import BaseSignalClassifier
from unisignal.core.config import ClassificationConfig
from unisignal.core.registry import register_model
from unisignal.nn.recurrent import MIXERS, RecurrentStack, RMSNorm

__all__ = ["RecurrentClassifier", "RecurrentClassifierConfig"]


@dataclass
class RecurrentClassifierConfig(ClassificationConfig):
    """Config for `RecurrentClassifier`.

    Attributes:
        frame_size: samples per frame (token); the recurrence runs per frame.
        d_model: hidden width.
        n_layers: recurrent blocks.
        mixer: mixer name or per-layer list (see `unisignal.nn.recurrent`).
        mixer_kwargs: forwarded to the mixers.
        ffn_mult: SwiGLU width multiple per block (0 disables).
        dropout: residual dropout.
        pooling: ``"last"`` (final state) or ``"mean"`` (running mean over frames).
    """

    model_type = "recurrent_classifier"

    in_channels: int = 1
    num_classes: int = 2
    frame_size: int = 16
    d_model: int = 64
    n_layers: int = 2
    mixer: Union[str, list[str]] = "rglru"
    mixer_kwargs: dict[str, Any] = field(default_factory=dict)
    ffn_mult: float = 2.0
    dropout: float = 0.1
    pooling: str = "mean"

    def validate(self) -> None:
        super().validate()
        if self.frame_size < 1 or self.d_model < 1 or self.n_layers < 1:
            raise ValueError("frame_size, d_model and n_layers must be >= 1")
        kinds = [self.mixer] if isinstance(self.mixer, str) else list(self.mixer)
        bad = [k for k in kinds if k not in MIXERS]
        if bad:
            raise ValueError(f"unknown mixer(s) {bad}; available: {sorted(MIXERS)}")
        if self.pooling not in ("last", "mean"):
            raise ValueError("pooling must be 'last' or 'mean'")


@register_model(
    name="recurrent_classifier",
    domains=["audio", "rf", "biomedical", "general"],
    tasks=["classification"],
    paper="https://arxiv.org/abs/2402.19427",
)
class RecurrentClassifier(BaseSignalClassifier):
    """Framed recurrent classifier with exact chunked streaming (`stream`)."""

    config_class = RecurrentClassifierConfig
    _tags = {"variable_length": True, "causal": True, "streaming": True}

    def __init__(self, config: RecurrentClassifierConfig):
        super().__init__(config)
        self.frame_embed = nn.Sequential(
            nn.Linear(config.in_channels * config.frame_size, config.d_model),
            RMSNorm(config.d_model),
        )
        self.backbone = RecurrentStack(
            config.d_model,
            config.n_layers,
            mixer=config.mixer,
            ffn_mult=config.ffn_mult,
            dropout=config.dropout,
            mixer_kwargs=config.mixer_kwargs,
        )
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(config.d_model, config.num_classes)

    def _frames(self, signal: torch.Tensor) -> torch.Tensor:
        """``(B, C, T) -> (B, T // F, C * F)`` (whole frames only)."""
        b, c, t = signal.shape
        fs = self.config.frame_size
        n = t // fs
        x = signal[..., : n * fs].reshape(b, c, n, fs).permute(0, 2, 1, 3)
        return x.reshape(b, n, c * fs)

    def _forward_features(
        self, signal: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        fs = self.config.frame_size
        pad = (-signal.shape[-1]) % fs
        if pad:  # the trailing partial frame is zero-padded
            signal = F.pad(signal, (0, pad))
            if attention_mask is not None:
                attention_mask = F.pad(attention_mask, (0, pad))
        h, _ = self.backbone(self.frame_embed(self._frames(signal)))  # (B, n, D)
        if attention_mask is None:
            pooled = h[:, -1] if self.config.pooling == "last" else h.mean(1)
        else:
            valid = attention_mask.reshape(h.shape[0], h.shape[1], fs).any(-1)
            if self.config.pooling == "last":
                last = (valid.long().sum(-1) - 1).clamp_min(0)
                pooled = h[torch.arange(h.shape[0], device=h.device), last]
            else:
                w = valid.to(h.dtype).unsqueeze(-1)
                pooled = (h * w).sum(1) / w.sum(1).clamp_min(1.0)
        return self.classifier(self.dropout(pooled))

    @torch.no_grad()
    def stream(
        self, chunk: torch.Tensor, state: Optional[dict[str, Any]] = None
    ) -> tuple[Optional[torch.Tensor], dict[str, Any]]:
        """Consume the next ``(B, C, t)`` samples of a live signal.

        Samples are buffered until a whole frame is available; the recurrent
        state and the running pool carry over between calls. Returns the
        logits given everything seen so far (None before the first frame)
        and the new state. Call in eval mode.
        """
        if state is None:
            b = chunk.shape[0]
            state = {
                "buffer": chunk.new_zeros(b, chunk.shape[1], 0),
                "backbone": None,
                "sum": None,
                "count": 0,
                "last": None,
            }
        buf = torch.cat([state["buffer"], chunk], dim=-1)
        fs = self.config.frame_size
        n = buf.shape[-1] // fs
        state = dict(state, buffer=buf[..., n * fs :])
        if n:
            h, state["backbone"] = self.backbone(
                self.frame_embed(self._frames(buf[..., : n * fs])), state["backbone"]
            )
            part = h.sum(1)
            state["sum"] = part if state["sum"] is None else state["sum"] + part
            state["count"] += n
            state["last"] = h[:, -1]
        if state["last"] is None:
            return None, state
        pooled = state["last"] if self.config.pooling == "last" else state["sum"] / state["count"]
        return self.classifier(pooled), state
