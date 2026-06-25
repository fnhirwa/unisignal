"""Base class for signal denoising models."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from signalkit.core.config import BaseConfig


class BaseSignalDenoiser(nn.Module):
    """Base class for signal denoising / enhancement models."""

    _tags: Dict[str, Any] = {
        "input_type": "real",
    }

    def __init__(self, config: BaseConfig):
        super().__init__()
        self.config = config

    def _denoise(self, noisy: torch.Tensor) -> torch.Tensor:
        """Denoise the input signal.

        Args:
            noisy: (batch, channels, time)

        Returns:
            enhanced: (batch, channels, time)
        """
        raise NotImplementedError

    def forward(
        self,
        noisy: torch.Tensor,
        clean: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        enhanced = self._denoise(noisy)

        loss = None
        if clean is not None:
            loss = F.l1_loss(enhanced, clean)

        return {"loss": loss, "enhanced": enhanced}
