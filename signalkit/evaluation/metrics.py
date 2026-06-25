"""Evaluation metrics for signal processing tasks.

All metrics follow the signature:
    metric(predictions: Tensor, references: Tensor, **kwargs) -> float

Metrics are registered via @register_metric for discovery.
"""

from __future__ import annotations

import torch

from signalkit.core.registry import register_metric


@register_metric(name="accuracy", domains=["all"], tasks=["classification"])
def accuracy(predictions: torch.Tensor, references: torch.Tensor) -> float:
    """Simple classification accuracy."""
    return (predictions == references).float().mean().item()


@register_metric(name="f1_macro", domains=["all"], tasks=["classification"])
def f1_macro(predictions: torch.Tensor, references: torch.Tensor) -> float:
    """Macro-averaged F1 score."""
    classes = torch.unique(references)
    f1_scores = []

    for cls in classes:
        tp = ((predictions == cls) & (references == cls)).sum().float()
        fp = ((predictions == cls) & (references != cls)).sum().float()
        fn = ((predictions != cls) & (references == cls)).sum().float()

        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        f1_scores.append(f1.item())

    return sum(f1_scores) / len(f1_scores) if f1_scores else 0.0


@register_metric(name="mse", domains=["all"], tasks=["forecasting", "denoising"])
def mse(predictions: torch.Tensor, references: torch.Tensor) -> float:
    """Mean squared error."""
    return (predictions - references).pow(2).mean().item()


@register_metric(name="mae", domains=["all"], tasks=["forecasting", "denoising"])
def mae(predictions: torch.Tensor, references: torch.Tensor) -> float:
    """Mean absolute error."""
    return (predictions - references).abs().mean().item()


@register_metric(name="si_snr", domains=["audio"], tasks=["separation"])
def si_snr(estimates: torch.Tensor, references: torch.Tensor) -> float:
    """Scale-Invariant Signal-to-Noise Ratio (SI-SNR) in dB.

    Higher is better.
    """
    estimates = estimates - estimates.mean(dim=-1, keepdim=True)
    references = references - references.mean(dim=-1, keepdim=True)

    dot = (estimates * references).sum(dim=-1, keepdim=True)
    s_target = dot * references / (references.pow(2).sum(dim=-1, keepdim=True) + 1e-8)
    e_noise = estimates - s_target

    si_snr_val = 10 * torch.log10(
        s_target.pow(2).sum(dim=-1) / (e_noise.pow(2).sum(dim=-1) + 1e-8) + 1e-8
    )
    return si_snr_val.mean().item()


@register_metric(name="snr", domains=["all"], tasks=["denoising"])
def snr(enhanced: torch.Tensor, clean: torch.Tensor) -> float:
    """Signal-to-Noise Ratio improvement in dB."""
    noise = enhanced - clean
    signal_power = clean.pow(2).sum(dim=-1)
    noise_power = noise.pow(2).sum(dim=-1) + 1e-8
    return (10 * torch.log10(signal_power / noise_power)).mean().item()
