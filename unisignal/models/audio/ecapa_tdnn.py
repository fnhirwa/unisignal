"""ECAPA-TDNN speaker embedding / classification model.

Reference: Desplanques, Thienpondt & Demuynck (2020), ECAPA-TDNN: Emphasized
           Channel Attention, Propagation and Aggregation in TDNN Based
           Speaker Verification. Interspeech 2020.
           https://arxiv.org/abs/2005.07143

Conv stem -> 3 SE-Res2Net blocks (dilations 2, 3, 4) -> multi-layer feature
aggregation -> channel- and context-dependent attentive statistics pooling
-> 192-d embedding -> classifier.

With ``loss="aam"`` (default) the classifier is cosine-based and training
uses additive angular margin softmax (ArcFace): logits are ``s * cos(theta)``
and the margin ``m`` is added to the target angle inside `compute_loss`, so
``predict`` / ``predict_proba`` work unchanged. Use `embed` to extract
speaker embeddings for verification (cosine scoring).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from unisignal.base.classification import BaseSignalClassifier
from unisignal.core.config import ClassificationConfig
from unisignal.core.registry import register_model
from unisignal.nn.layers import resize_mask
from unisignal.transforms import functional as SF


@dataclass
class ECAPATDNNConfig(ClassificationConfig):
    model_type = "ecapa_tdnn"

    num_classes: int = 1211  # VoxCeleb1 dev speakers
    input_type: str = "waveform"  # "waveform" | "spectrogram"
    sample_rate: int = 16000
    n_fft: int = 512
    win_length: int = 400
    hop_length: int = 160
    n_mels: int = 80
    channels: int = 1024  # C (512 for the small model)
    mfa_channels: int = 1536
    res2_scale: int = 8
    se_bottleneck: int = 128
    attention_channels: int = 128
    embedding_dim: int = 192
    loss: str = "aam"  # "aam" | "softmax"
    aam_margin: float = 0.2
    aam_scale: float = 30.0

    def validate(self) -> None:
        super().validate()
        if self.input_type not in ("waveform", "spectrogram"):
            raise ValueError("input_type must be 'waveform' or 'spectrogram'")
        if self.channels % self.res2_scale:
            raise ValueError("channels must be divisible by res2_scale")
        if self.loss not in ("aam", "softmax"):
            raise ValueError("loss must be 'aam' or 'softmax'")
        if self.loss == "aam" and self.problem_type != "single_label":
            raise ValueError("AAM-softmax supports single-label problems only")


class Conv1dReluBN(nn.Sequential):
    def __init__(self, cin: int, cout: int, kernel_size: int = 1, dilation: int = 1):
        pad = dilation * (kernel_size - 1) // 2
        super().__init__(
            nn.Conv1d(cin, cout, kernel_size, dilation=dilation, padding=pad),
            nn.ReLU(),
            nn.BatchNorm1d(cout),
        )


class Res2Conv1d(nn.Module):
    """Res2Net hierarchical residual conv: split channels into ``scale`` groups."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, scale: int):
        super().__init__()
        self.scale = scale
        width = channels // scale
        self.convs = nn.ModuleList(
            Conv1dReluBN(width, width, kernel_size, dilation) for _ in range(scale - 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        chunks = x.chunk(self.scale, dim=1)
        out, y = [chunks[0]], None
        for conv, chunk in zip(self.convs, chunks[1:]):
            y = conv(chunk if y is None else chunk + y)
            out.append(y)
        return torch.cat(out, dim=1)


class SEBlock(nn.Module):
    def __init__(self, channels: int, bottleneck: int):
        super().__init__()
        self.fc1 = nn.Conv1d(channels, bottleneck, 1)
        self.fc2 = nn.Conv1d(bottleneck, channels, 1)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        s = _masked_mean(x, mask)
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return x * s


def _masked_mean(x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return x.mean(-1, keepdim=True)
    m = mask.unsqueeze(1).to(x.dtype)
    return (x * m).sum(-1, keepdim=True) / m.sum(-1, keepdim=True).clamp_min(1.0)


class SERes2Block(nn.Module):
    def __init__(self, channels: int, dilation: int, scale: int, se_bottleneck: int):
        super().__init__()
        self.pre = Conv1dReluBN(channels, channels, 1)
        self.res2 = Res2Conv1d(channels, 3, dilation, scale)
        self.post = Conv1dReluBN(channels, channels, 1)
        self.se = SEBlock(channels, se_bottleneck)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        return x + self.se(self.post(self.res2(self.pre(x))), mask)


class AttentiveStatsPool(nn.Module):
    """Attentive statistics pooling with global context (ECAPA variant)."""

    def __init__(self, channels: int, attention_channels: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv1d(channels * 3, attention_channels, 1),
            nn.ReLU(),
            nn.BatchNorm1d(attention_channels),
            nn.Tanh(),
            nn.Conv1d(attention_channels, channels, 1),
        )

    @staticmethod
    def _stats(x: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = (x * w).sum(-1)
        var = ((x - mean.unsqueeze(-1)).pow(2) * w).sum(-1)
        return mean, var.clamp_min(1e-6).sqrt()

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        t = x.shape[-1]
        if mask is None:
            m = torch.ones(x.shape[0], 1, t, device=x.device, dtype=x.dtype)
        else:
            m = mask.unsqueeze(1).to(x.dtype)
        uniform = m / m.sum(-1, keepdim=True).clamp_min(1.0)
        mean, std = self._stats(x, uniform)
        context = torch.cat(
            [x, mean.unsqueeze(-1).expand(-1, -1, t), std.unsqueeze(-1).expand(-1, -1, t)], 1
        )
        scores = self.attention(context).masked_fill(m == 0, float("-inf"))
        mean, std = self._stats(x, scores.softmax(dim=-1))
        return torch.cat([mean, std], dim=1)


@register_model(
    name="ecapa_tdnn",
    domains=["audio"],
    tasks=["classification"],
    paper="https://arxiv.org/abs/2005.07143",
)
class ECAPATDNN(BaseSignalClassifier):
    """ECAPA-TDNN speaker classifier / embedding extractor."""

    config_class = ECAPATDNNConfig
    _tags = {"variable_length": True, "multichannel": False, "sample_rate": 16000}

    def __init__(self, config: ECAPATDNNConfig):
        super().__init__(config)
        if config.input_type == "spectrogram":
            self.set_tags(input_type="spectrogram")
        self.set_tags(sample_rate=config.sample_rate)
        c = config.channels
        self.stem = Conv1dReluBN(config.n_mels, c, kernel_size=5)
        self.blocks = nn.ModuleList(
            SERes2Block(c, d, config.res2_scale, config.se_bottleneck) for d in (2, 3, 4)
        )
        self.mfa = Conv1dReluBN(3 * c, config.mfa_channels, 1)
        self.pool = AttentiveStatsPool(config.mfa_channels, config.attention_channels)
        self.pool_bn = nn.BatchNorm1d(2 * config.mfa_channels)
        self.embedding = nn.Linear(2 * config.mfa_channels, config.embedding_dim)
        self.embedding_bn = nn.BatchNorm1d(config.embedding_dim)
        if config.loss == "aam":
            self.weight = nn.Parameter(torch.empty(config.num_classes, config.embedding_dim))
            nn.init.xavier_uniform_(self.weight)
            self.classifier = None
        else:
            self.classifier = nn.Linear(config.embedding_dim, config.num_classes)

    def fbank(self, waveform: torch.Tensor) -> torch.Tensor:
        """``(B, T)`` audio -> mean-normalised log-mel ``(B, n_mels, frames)``."""
        cfg = self.config
        x = waveform.float()
        spec = SF.stft(x, cfg.n_fft, cfg.hop_length, win_length=cfg.win_length).abs().pow(2)
        fb = SF.mel_filterbank(
            spec.shape[-2], cfg.n_mels, cfg.sample_rate, device=x.device, dtype=spec.dtype
        )
        mel = torch.log(torch.matmul(spec.transpose(-1, -2), fb) + 1e-6).transpose(-1, -2)
        return mel - mel.mean(dim=-1, keepdim=True)

    def _features(
        self, signal: torch.Tensor, attention_mask: Optional[torch.Tensor]
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.config.input_type == "waveform":
            if signal.dim() == 3:
                if signal.shape[1] != 1:
                    raise ValueError("ECAPA-TDNN expects mono audio (B, 1, T)")
                signal = signal[:, 0]
            feats = self.fbank(signal)
        else:
            feats = signal[:, 0] if signal.dim() == 4 else signal
        mask = resize_mask(attention_mask, feats.shape[-1]) if attention_mask is not None else None
        return feats, mask

    def embed(
        self, signal: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Speaker embedding ``(B, embedding_dim)`` (before the classifier)."""
        x, mask = self._features(signal, attention_mask)
        x = self.stem(x)
        outs = []
        for block in self.blocks:
            x = block(x, mask)
            outs.append(x)
        x = self.mfa(torch.cat(outs, dim=1))
        x = self.pool_bn(self.pool(x, mask))
        return self.embedding_bn(self.embedding(x))

    def _forward_features(
        self, signal: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        emb = self.embed(signal, attention_mask)
        if self.classifier is not None:
            return self.classifier(emb)
        cosine = F.linear(F.normalize(emb), F.normalize(self.weight))
        return self.config.aam_scale * cosine

    def compute_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if self.classifier is not None:
            return super().compute_loss(logits, labels)
        s, m = self.config.aam_scale, self.config.aam_margin
        cosine = (logits / s).clamp(-1 + 1e-7, 1 - 1e-7)
        target = cosine.gather(1, labels.unsqueeze(1))
        sine = (1.0 - target.pow(2)).sqrt()
        phi = target * math.cos(m) - sine * math.sin(m)  # cos(theta + m)
        # keep the target logit monotonic in theta once theta + m exceeds pi
        th, mm = math.cos(math.pi - m), math.sin(math.pi - m) * m
        phi = torch.where(target > th, phi, target - mm)
        adjusted = cosine.scatter(1, labels.unsqueeze(1), phi)
        return F.cross_entropy(s * adjusted, labels, label_smoothing=self.config.label_smoothing)
