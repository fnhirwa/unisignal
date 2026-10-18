"""Trainer callbacks for customizing training behavior.

Callbacks receive ``(args, state, control, **kwargs)``. They may read the
`TrainerState` and flip flags on the `TrainerControl` to stop training or
force an evaluation / checkpoint.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)


@dataclass
class TrainerState:
    """Tracks training state across the training loop (serialisable)."""

    epoch: float = 0
    global_step: int = 0
    max_steps: int = 0
    best_metric: Optional[float] = None
    best_model_checkpoint: Optional[str] = None
    log_history: list = field(default_factory=list)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> TrainerState:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class TrainerControl:
    """Flags callbacks can set to steer the training loop."""

    should_training_stop: bool = False
    should_evaluate: bool = False
    should_save: bool = False
    should_log: bool = False

    def reset_step(self) -> None:
        self.should_evaluate = False
        self.should_save = False
        self.should_log = False


class TrainerCallback:
    """Base class for trainer callbacks. Override any event."""

    def on_init_end(self, args, state, control=None, **kwargs): ...
    def on_train_begin(self, args, state, control=None, **kwargs): ...
    def on_train_end(self, args, state, control=None, **kwargs): ...
    def on_epoch_begin(self, args, state, control=None, **kwargs): ...
    def on_epoch_end(self, args, state, control=None, **kwargs): ...
    def on_step_begin(self, args, state, control=None, **kwargs): ...
    def on_before_optimizer_step(self, args, state, control=None, **kwargs): ...
    def on_step_end(self, args, state, control=None, **kwargs): ...
    def on_evaluate(self, args, state, control=None, **kwargs): ...
    def on_save(self, args, state, control=None, **kwargs): ...
    def on_log(self, args, state, control=None, **kwargs): ...


class EarlyStoppingCallback(TrainerCallback):
    """Stop training when a metric has stopped improving.

    Args:
        patience: evaluations without improvement before stopping.
        min_delta: minimum change to qualify as an improvement.
        metric_name: metric to monitor (defaults to ``args.metric_for_best_model``
            when None).
        greater_is_better: direction (defaults to ``args.greater_is_better`` when None).
    """

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.0,
        metric_name: Optional[str] = "accuracy",
        greater_is_better: Optional[bool] = True,
    ):
        if patience < 1:
            raise ValueError("patience must be >= 1")
        self.patience = patience
        self.min_delta = min_delta
        self.metric_name = metric_name
        self.greater_is_better = greater_is_better
        self.best_value: Optional[float] = None
        self.wait = 0
        self.stopped = False

    def on_evaluate(self, args, state, control=None, metrics=None, **kwargs):
        name = self.metric_name or getattr(args, "metric_for_best_model", None)
        gib = self.greater_is_better
        if gib is None:
            gib = getattr(args, "greater_is_better", True)
        if metrics is None or name not in metrics:
            return
        current = metrics[name]
        if current is None or (isinstance(current, float) and math.isnan(current)):
            return
        if self.best_value is None:
            self.best_value = current
            return
        improved = (
            current > self.best_value + self.min_delta
            if gib
            else current < self.best_value - self.min_delta
        )
        if improved:
            self.best_value = current
            self.wait = 0
            return
        self.wait += 1
        if self.wait >= self.patience:
            self.stopped = True
            if control is not None:
                control.should_training_stop = True
            logger.info(
                "Early stopping after %d evaluations without improvement. Best %s: %.4f",
                self.wait,
                name,
                self.best_value,
            )


class PrintMetricsCallback(TrainerCallback):
    """Print evaluation metrics to stdout."""

    def on_evaluate(self, args, state, control=None, metrics=None, **kwargs):
        if metrics:
            metric_str = " | ".join(
                f"{k}: {v:.4f}" if isinstance(v, (int, float)) else f"{k}: {v}"
                for k, v in metrics.items()
            )
            print(f"[Epoch {state.epoch:.2f}] {metric_str}")


class MetricLoggingCallback(TrainerCallback):
    """Append every log / eval record as a JSON line to ``{output_dir}/metrics.jsonl``."""

    def __init__(self, filename: str = "metrics.jsonl"):
        self.filename = filename

    def _write(self, args, record: dict[str, Any]) -> None:
        path = Path(args.output_dir) / self.filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def on_log(self, args, state, control=None, logs=None, **kwargs):
        if logs:
            self._write(args, {"step": state.global_step, "epoch": state.epoch, **logs})

    def on_evaluate(self, args, state, control=None, metrics=None, **kwargs):
        if metrics:
            self._write(args, {"step": state.global_step, "epoch": state.epoch, "eval": metrics})


class GradientMonitorCallback(TrainerCallback):
    """Log the global gradient norm and flag vanishing / exploding gradients.

    Runs just before each optimizer step (after unscaling under AMP), every
    ``every_n_steps`` steps. Records go to ``state.log_history`` as
    ``{"grad_norm": ..., "step": ...}``; ``self.events`` collects warnings.
    Set ``stop_on_nonfinite`` to halt training on NaN/Inf gradients.
    """

    def __init__(
        self,
        every_n_steps: int = 50,
        vanish_threshold: float = 1e-7,
        explode_threshold: float = 1e3,
        stop_on_nonfinite: bool = False,
    ):
        self.every_n_steps = every_n_steps
        self.vanish_threshold = vanish_threshold
        self.explode_threshold = explode_threshold
        self.stop_on_nonfinite = stop_on_nonfinite
        self.events: list[tuple[int, str, float]] = []
        self.history: list[float] = []

    @staticmethod
    def grad_norm(model: torch.nn.Module) -> float:
        grads = [p.grad.detach() for p in model.parameters() if p.grad is not None]
        if not grads:
            return 0.0
        # One fused reduction instead of a Python loop of .item() calls.
        norms = (
            torch._foreach_norm(grads)
            if hasattr(torch, "_foreach_norm")
            else [g.norm() for g in grads]
        )
        return torch.linalg.vector_norm(torch.stack(list(norms))).item()

    def on_before_optimizer_step(self, args, state, control=None, model=None, **kwargs):
        if model is None or state.global_step % self.every_n_steps:
            return
        norm = self.grad_norm(model)
        self.history.append(norm)
        state.log_history.append({"step": state.global_step, "grad_norm": norm})
        if not math.isfinite(norm):
            self.events.append((state.global_step, "nonfinite", norm))
            logger.warning("Non-finite gradient norm at step %d", state.global_step)
            if self.stop_on_nonfinite and control is not None:
                control.should_training_stop = True
        elif norm < self.vanish_threshold:
            self.events.append((state.global_step, "vanishing", norm))
            logger.warning("Vanishing gradients at step %d: %.3e", state.global_step, norm)
        elif norm > self.explode_threshold:
            self.events.append((state.global_step, "exploding", norm))
            logger.warning("Exploding gradients at step %d: %.3e", state.global_step, norm)
