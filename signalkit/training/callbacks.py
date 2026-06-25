"""Trainer callbacks for customizing training behavior."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class TrainerState:
    """Tracks training state across the training loop."""

    epoch: int = 0
    global_step: int = 0
    best_metric: Optional[float] = None
    best_model_checkpoint: Optional[str] = None
    log_history: list = field(default_factory=list)


class TrainerCallback:
    """Base class for trainer callbacks.

    Override any of these methods to customize training behavior.
    """

    def on_train_begin(self, args, state, **kwargs): ...
    def on_train_end(self, args, state, **kwargs): ...
    def on_epoch_begin(self, args, state, **kwargs): ...
    def on_epoch_end(self, args, state, **kwargs): ...
    def on_step_end(self, args, state, **kwargs): ...
    def on_evaluate(self, args, state, **kwargs): ...
    def on_save(self, args, state, **kwargs): ...


class EarlyStoppingCallback(TrainerCallback):
    """Stop training when a metric has stopped improving.

    Args:
        patience: Number of evaluations with no improvement before stopping.
        min_delta: Minimum change to qualify as an improvement.
        metric_name: Name of the metric to monitor.
        greater_is_better: Whether a higher metric value is better.
    """

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.0,
        metric_name: str = "accuracy",
        greater_is_better: bool = True,
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.metric_name = metric_name
        self.greater_is_better = greater_is_better
        self.best_value = None
        self.wait = 0
        self.stopped = False

    def on_evaluate(self, args, state, metrics=None, **kwargs):
        if metrics is None or self.metric_name not in metrics:
            return

        current = metrics[self.metric_name]

        if self.best_value is None:
            self.best_value = current
            return

        improved = (
            (current > self.best_value + self.min_delta)
            if self.greater_is_better
            else (current < self.best_value - self.min_delta)
        )

        if improved:
            self.best_value = current
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped = True
                logger.info(
                    f"Early stopping triggered after {self.wait} evaluations "
                    f"without improvement. Best {self.metric_name}: {self.best_value:.4f}"
                )


class PrintMetricsCallback(TrainerCallback):
    """Print evaluation metrics to stdout."""

    def on_evaluate(self, args, state, metrics=None, **kwargs):
        if metrics:
            metric_str = " | ".join(f"{k}: {v:.4f}" for k, v in metrics.items())
            print(f"[Epoch {state.epoch}] {metric_str}")
