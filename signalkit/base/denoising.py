"""Base class for signal denoising models."""

from __future__ import annotations

from typing import Any, ClassVar, Optional

import torch
import torch.nn.functional as F

from signalkit.base.model import BaseSignalModel
from signalkit.base.separation import si_snr_loss

DENOISING_LOSSES = ("l1", "mse", "si_snr")


class BaseSignalDenoiser(BaseSignalModel):
    """Base class for signal denoising / enhancement models.

    Contract:
        forward(noisy, clean=None) -> {"loss": ..., "enhanced": ...}
        noisy, clean, enhanced: (batch, channels, time)

    The loss is chosen by ``config.loss`` (``"l1"`` default, ``"mse"`` or
    ``"si_snr"``).
    """

    _tags: ClassVar[dict[str, Any]] = {"task": "denoising"}

    def _denoise(self, noisy: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_loss(self, enhanced: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
        kind = getattr(self.config, "loss", "l1")
        if kind == "l1":
            return F.l1_loss(enhanced, clean)
        if kind == "mse":
            return F.mse_loss(enhanced, clean)
        if kind == "si_snr":
            return si_snr_loss(enhanced, clean)
        raise ValueError(f"Unknown denoising loss '{kind}'; choose from {DENOISING_LOSSES}")

    def forward(
        self,
        noisy: torch.Tensor,
        clean: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> dict[str, Any]:
        enhanced = self._denoise(noisy)
        loss = self.compute_loss(enhanced, clean) if clean is not None else None
        return {"loss": loss, "enhanced": enhanced}
