"""AST: Audio Spectrogram Transformer.

Reference: Gong, Chung & Glass (2021), AST: Audio Spectrogram Transformer.
           Interspeech 2021. https://arxiv.org/abs/2104.01778

A ViT over overlapping 16x16 patches of a log-mel spectrogram, with a CLS
and a distillation token whose outputs are averaged for classification.

Inputs:
    * ``input_type="waveform"`` (default): ``(B, T)`` or ``(B, 1, T)`` audio;
      a built-in log-mel frontend (cached filterbank, STFT via cuFFT) turns it
      into a spectrogram, normalised with the AudioSet statistics of the paper.
    * ``input_type="spectrogram"``: precomputed ``(B, n_mels, frames)`` or
      ``(B, 1, n_mels, frames)`` features, e.g. from `MelSpectrogram`.

Learned position embeddings are sized for ``max_frames`` and bilinearly
resized when a clip has a different number of time patches, so the model
accepts any clip length.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from signalkit.base.classification import BaseSignalClassifier
from signalkit.core.config import ClassificationConfig
from signalkit.core.registry import register_model
from signalkit.nn.attention import TransformerEncoder
from signalkit.transforms import functional as SF


@dataclass
class ASTConfig(ClassificationConfig):
    model_type = "ast"

    num_classes: int = 527
    in_channels: int = 1
    input_type: str = "waveform"  # "waveform" | "spectrogram"
    # frontend (paper: 16 kHz, 25 ms window, 10 ms hop, 128 mel bins)
    sample_rate: int = 16000
    n_fft: int = 400
    hop_length: int = 160
    n_mels: int = 128
    spec_mean: float = -4.27  # AudioSet log-mel stats used by the paper
    spec_std: float = 4.57
    # patching
    patch_size: int = 16
    freq_stride: int = 10
    time_stride: int = 10
    max_frames: int = 1024
    # encoder (ViT-Base by default)
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    d_ff: int = 3072
    dropout: float = 0.0
    attn_dropout: float = 0.0
    head_dropout: float = 0.0

    def validate(self) -> None:
        super().validate()
        if self.input_type not in ("waveform", "spectrogram"):
            raise ValueError("input_type must be 'waveform' or 'spectrogram'")
        if self.n_mels < self.patch_size:
            raise ValueError("n_mels must be >= patch_size")
        if not (
            0 < self.freq_stride <= self.patch_size and 0 < self.time_stride <= self.patch_size
        ):
            raise ValueError("strides must be in (0, patch_size]")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")


def _num_patches(size: int, patch: int, stride: int) -> int:
    return max(1, (size - patch) // stride + 1)


@register_model(
    name="ast",
    domains=["audio"],
    tasks=["classification"],
    paper="https://arxiv.org/abs/2104.01778",
)
class AST(BaseSignalClassifier):
    """Audio Spectrogram Transformer classifier."""

    config_class = ASTConfig
    _tags = {"variable_length": True, "multichannel": False, "sample_rate": 16000}

    def __init__(self, config: ASTConfig):
        super().__init__(config)
        if config.input_type == "spectrogram":
            self.set_tags(input_type="spectrogram")
        self.set_tags(sample_rate=config.sample_rate)
        p = config.patch_size
        self.patch_embed = nn.Conv2d(
            1, config.d_model, p, stride=(config.freq_stride, config.time_stride)
        )
        self.f_patches = _num_patches(config.n_mels, p, config.freq_stride)
        self.t_patches = _num_patches(config.max_frames, p, config.time_stride)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.d_model))
        self.dist_token = nn.Parameter(torch.zeros(1, 1, config.d_model))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, 2 + self.f_patches * self.t_patches, config.d_model)
        )
        self.pos_drop = nn.Dropout(config.dropout)
        self.encoder = TransformerEncoder(
            config.n_layers,
            final_norm="layer",
            d_model=config.d_model,
            n_heads=config.n_heads,
            d_ff=config.d_ff,
            dropout=config.dropout,
            attn_dropout=config.attn_dropout,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(config.d_model),
            nn.Dropout(config.head_dropout),
            nn.Linear(config.d_model, config.num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for t in (self.cls_token, self.dist_token, self.pos_embed):
            nn.init.trunc_normal_(t, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # -- frontend --------------------------------------------------------
    def log_mel(self, waveform: torch.Tensor) -> torch.Tensor:
        """``(B, T)`` audio -> normalised ``(B, n_mels, frames)`` log-mel."""
        cfg = self.config
        x = waveform.float()
        x = x - x.mean(dim=-1, keepdim=True)
        spec = SF.stft(x, cfg.n_fft, cfg.hop_length).abs().pow(2)  # (B, F, frames)
        fb = SF.mel_filterbank(
            spec.shape[-2], cfg.n_mels, cfg.sample_rate, device=x.device, dtype=spec.dtype
        )
        mel = torch.matmul(spec.transpose(-1, -2), fb).transpose(-1, -2)
        mel = torch.log(mel + 1e-6)
        return (mel - cfg.spec_mean) / (2 * cfg.spec_std)

    def _to_spectrogram(self, signal: torch.Tensor) -> torch.Tensor:
        if self.config.input_type == "waveform":
            if signal.dim() == 3:
                if signal.shape[1] != 1:
                    raise ValueError("AST expects mono audio (B, 1, T)")
                signal = signal[:, 0]
            return self.log_mel(signal)
        if signal.dim() == 4:
            signal = signal[:, 0]
        return signal

    # -- encoder ---------------------------------------------------------
    def _positions(self, t_patches: int) -> torch.Tensor:
        special, grid = self.pos_embed[:, :2], self.pos_embed[:, 2:]
        if t_patches == self.t_patches:
            return self.pos_embed
        d = grid.shape[-1]
        grid = grid.reshape(1, self.f_patches, self.t_patches, d).permute(0, 3, 1, 2)
        if t_patches < self.t_patches:
            grid = grid[..., :t_patches]  # crop: keeps trained embeddings exact
        else:
            grid = F.interpolate(
                grid, size=(self.f_patches, t_patches), mode="bilinear", align_corners=False
            )
        grid = grid.permute(0, 2, 3, 1).reshape(1, -1, d)
        return torch.cat([special, grid], dim=1)

    def _forward_features(self, signal: torch.Tensor) -> torch.Tensor:
        spec = self._to_spectrogram(signal)  # (B, n_mels, frames)
        if spec.shape[-2] != self.config.n_mels:
            raise ValueError(f"expected {self.config.n_mels} mel bins, got {spec.shape[-2]}")
        p = self.config.patch_size
        if spec.shape[-1] < p:  # too short for a single patch
            spec = F.pad(spec, (0, p - spec.shape[-1]))
        x = self.patch_embed(spec.unsqueeze(1))  # (B, D, f, t)
        t_patches = x.shape[-1]
        x = x.flatten(2).transpose(1, 2)  # (B, f*t, D)
        b = x.shape[0]
        tokens = torch.cat([self.cls_token.expand(b, -1, -1), self.dist_token.expand(b, -1, -1)], 1)
        x = torch.cat([tokens, x], dim=1) + self._positions(t_patches)
        x = self.encoder(self.pos_drop(x))
        return self.head((x[:, 0] + x[:, 1]) / 2)

    @staticmethod
    def frames_for(seconds: float, sample_rate: int = 16000, hop_length: int = 160) -> int:
        """Number of spectrogram frames for a clip of ``seconds``."""
        return int(math.floor(seconds * sample_rate / hop_length)) + 1
