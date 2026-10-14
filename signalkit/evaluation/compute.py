"""Build `compute_metrics` callables for the trainer from registered metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import torch

from signalkit.core.registry import METRIC_REGISTRY

DEFAULT_METRICS: dict[str, list[str]] = {
    "classification": ["accuracy", "f1_macro", "balanced_accuracy", "auroc"],
    "multi_label": ["auroc", "average_precision", "multilabel_f1", "hamming_loss"],
    "forecasting": ["mse", "mae", "rmse"],
    "denoising": ["snr", "si_snr", "mae"],
    "separation": ["si_snr"],
}


@dataclass
class EvalPrediction:
    """Container for evaluation outputs passed to ``compute_metrics``.

    Attributes:
        predictions: class indices / multi-hot preds (classification) or the
            model's regression output (forecasting, denoising, separation).
        label_ids: references (labels, futures, clean signals, sources).
        scores: class probabilities for classification (None otherwise).
        extras: any extra per-sample fields gathered during evaluation
            (e.g. ``"snr"`` for RF datasets, ``"mixture"`` for separation).
    """

    predictions: torch.Tensor
    label_ids: torch.Tensor
    scores: Optional[torch.Tensor] = None
    extras: dict[str, Any] = field(default_factory=dict)


def build_compute_metrics(
    task: str = "classification",
    metrics: Optional[Sequence[str]] = None,
) -> Callable[[EvalPrediction], dict[str, float]]:
    """Return a ``compute_metrics(EvalPrediction) -> dict`` for registered metrics.

    Metrics registered with ``needs_scores=True`` receive ``scores``; the rest
    receive ``predictions``. ``task`` may be "multi_label" to pick multi-label
    defaults.
    """
    names = list(metrics) if metrics is not None else DEFAULT_METRICS.get(task, [])
    entries = [(n, METRIC_REGISTRY.get_entry(n)) for n in names]

    def compute(p: EvalPrediction) -> dict[str, float]:
        out: dict[str, float] = {}
        for name, entry in entries:
            needs_scores = entry.tags.get("needs_scores", False)
            arg = p.scores if needs_scores else p.predictions
            if arg is None:
                continue
            try:
                out[name] = float(entry.cls(arg, p.label_ids))
            except (ValueError, RuntimeError, IndexError):
                # Undefined for this batch (e.g. AUROC with one class present).
                out[name] = float("nan")
        return out

    return compute
