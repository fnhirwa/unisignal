"""Losses for probabilistic outputs."""

from __future__ import annotations

from typing import Sequence, Union

import torch

__all__ = ["pinball", "quantile_loss"]


def pinball(
    pred: torch.Tensor, target: torch.Tensor, levels: Union[Sequence[float], torch.Tensor]
) -> torch.Tensor:
    """Elementwise pinball loss ``max(q (y - p), (q - 1)(y - p))``.

    Args:
        pred: quantile predictions ``(..., Q)``.
        target: observations ``(...)``.
        levels: the ``Q`` quantile levels in ``(0, 1)``.

    Returns:
        ``(..., Q)`` losses (NaN where ``target`` is NaN).
    """
    levels = torch.as_tensor(levels, dtype=pred.dtype, device=pred.device)
    if levels.numel() != pred.shape[-1]:
        raise ValueError(f"{levels.numel()} quantile levels for {pred.shape[-1]} predictions")
    diff = target.unsqueeze(-1).to(pred.dtype) - pred
    return torch.maximum(levels * diff, (levels - 1) * diff)


def quantile_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    levels: Union[Sequence[float], torch.Tensor],
) -> torch.Tensor:
    """Mean pinball loss over all observed targets and quantiles.

    NaN targets (missing values) are ignored, so series with gaps can be
    trained on directly. Returns 0 (with a gradient) if nothing is observed.
    """
    observed = ~torch.isnan(target)
    loss = pinball(pred, torch.where(observed, target, torch.zeros_like(target)), levels)
    weight = observed.unsqueeze(-1).to(loss.dtype)
    return (loss * weight).sum() / (weight.sum() * loss.shape[-1]).clamp_min(1.0)
