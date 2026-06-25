"""Shared minimal concrete implementations for testing base class contracts."""

import torch
import torch.nn as nn

from signalkit.base import (
    BaseSignalClassifier,
    BaseSignalDenoiser,
    BaseSignalDetector,
    BaseSignalForecaster,
    BaseSignalSeparator,
)
from signalkit.core.config import BaseConfig


class _TinyClassifier(BaseSignalClassifier):
    def __init__(self, in_ch=1, num_classes=3):
        config = BaseConfig(in_channels=in_ch, num_classes=num_classes)
        super().__init__(config)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(in_ch, num_classes),
        )

    def _forward_features(self, signal):
        return self.net(signal)


class _TinyDetector(BaseSignalDetector):
    def __init__(self):
        super().__init__(BaseConfig())

    def forward(self, signal, targets=None, **kwargs):
        batch_size = signal.shape[0]
        detections = []
        for _ in range(batch_size):
            detections.append(
                {
                    "boxes": torch.tensor([[10, 50], [100, 200]]),
                    "scores": torch.tensor([0.9, 0.7]),
                    "labels": torch.tensor([0, 1]),
                }
            )
        loss = torch.tensor(0.5) if targets is not None else None
        return {"loss": loss, "detections": detections}


class _TinySeparator(BaseSignalSeparator):
    def __init__(self, num_sources=2):
        config = BaseConfig()
        config.num_sources = num_sources
        super().__init__(config)

    def _separate(self, mixture):
        batch, ch, time = mixture.shape
        return mixture.unsqueeze(1).expand(-1, self.num_sources, -1, -1).squeeze(2)


class _TinyDenoiser(BaseSignalDenoiser):
    def __init__(self):
        super().__init__(BaseConfig())

    def _denoise(self, noisy):
        return noisy * 0.9


class _TinyForecaster(BaseSignalForecaster):
    def __init__(self, pred_len=10):
        config = BaseConfig()
        config.prediction_length = pred_len
        super().__init__(config)
        self.linear = nn.Linear(100, pred_len)

    def _forecast(self, past):
        return self.linear(past[:, :, -100:])
