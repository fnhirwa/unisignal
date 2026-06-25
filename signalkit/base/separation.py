"""Base class for signal separation models."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from signalkit.core.config import BaseConfig


def si_snr_loss(estimates: torch.Tensor, references: torch.Tensor) -> torch.Tensor:
    """Scale-invariant signal-to-noise ratio loss (negative SI-SNR).

    Args:
        estimates: (batch, num_sources, time)
        references: (batch, num_sources, time)

    Returns:
        Scalar loss (negative mean SI-SNR).
    """
    # Zero-mean
    estimates = estimates - estimates.mean(dim=-1, keepdim=True)
    references = references - references.mean(dim=-1, keepdim=True)

    # SI-SNR
    dot = (estimates * references).sum(dim=-1, keepdim=True)
    s_target = dot * references / (references.pow(2).sum(dim=-1, keepdim=True) + 1e-8)
    e_noise = estimates - s_target

    si_snr = 10 * torch.log10(
        s_target.pow(2).sum(dim=-1) / (e_noise.pow(2).sum(dim=-1) + 1e-8) + 1e-8
    )
    return -si_snr.mean()


class BaseSignalSeparator(nn.Module):
    """Base class for source separation models.

    Use cases: speech separation, music source separation,
    RF interference cancellation.
    """

    _tags: Dict[str, Any] = {
        "input_type": "real",
    }

    def __init__(self, config: BaseConfig):
        super().__init__()
        self.config = config
        self.num_sources = getattr(config, "num_sources", 2)

    def _separate(self, mixture: torch.Tensor) -> torch.Tensor:
        """Separate mixture into individual sources.

        Args:
            mixture: (batch, channels, time)

        Returns:
            estimates: (batch, num_sources, time)
        """
        raise NotImplementedError

    def forward(
        self,
        mixture: torch.Tensor,
        sources: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        estimates = self._separate(mixture)

        loss = None
        if sources is not None:
            loss = si_snr_loss(estimates, sources)

        return {"loss": loss, "estimates": estimates}
