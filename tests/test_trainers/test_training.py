"""Tests for unisignal.training.

Tests cover:
    - TrainingArguments defaults and validation
    - Callback mechanics (EarlyStopping, PrintMetrics)
    - TrainerState tracking
    - SignalTrainer end-to-end integration (1 epoch on dummy data)
"""

from typing import Any, Optional

import pytest
import torch

from unisignal.core.imports import is_module_available
from unisignal.training.args import TrainingArguments
from unisignal.training.callbacks import (
    EarlyStoppingCallback,
    TrainerCallback,
    TrainerState,
)


# TrainingArguments Tests
def test_args_defaults():
    args = TrainingArguments()
    assert args.num_epochs == 50
    assert args.learning_rate == 1e-3
    assert args.mixed_precision is None
    assert args.seed == 42


def test_args_custom_values():
    args = TrainingArguments(
        output_dir="/tmp/test",
        num_epochs=10,
        learning_rate=5e-4,
        mixed_precision="fp16",
        per_device_train_batch_size=16,
    )
    assert args.num_epochs == 10
    assert args.learning_rate == 5e-4
    assert args.mixed_precision == "fp16"
    assert args.per_device_train_batch_size == 16


def test_args_scheduler_types():
    for sched in ["cosine", "linear", "constant"]:
        args = TrainingArguments(lr_scheduler_type=sched)
        assert args.lr_scheduler_type == sched


def test_args_warmup_ratio():
    args = TrainingArguments(warmup_ratio=0.05)
    assert args.warmup_ratio == 0.05


def test_args_warmup_steps_overrides_ratio():
    args = TrainingArguments(warmup_ratio=0.1, warmup_steps=100)
    assert args.warmup_steps == 100


# TrainerState Tests
def test_state_initial_state():
    state = TrainerState()
    assert state.epoch == 0
    assert state.global_step == 0
    assert state.best_metric is None
    assert state.log_history == []


def test_state_update():
    state = TrainerState()
    state.epoch = 5
    state.global_step = 500
    state.best_metric = 0.95
    assert state.epoch == 5
    assert state.global_step == 500


# EarlyStoppingCallback Tests
def test_early_stopping_no_stop_on_improvement():
    cb = EarlyStoppingCallback(patience=3, metric_name="accuracy")
    args = TrainingArguments()
    state = TrainerState()

    for val in [0.5, 0.6, 0.7, 0.8]:
        cb.on_evaluate(args, state, metrics={"accuracy": val})
        assert not cb.stopped


def test_early_stopping_stops_after_patience():
    cb = EarlyStoppingCallback(patience=3, metric_name="accuracy")
    args = TrainingArguments()
    state = TrainerState()

    cb.on_evaluate(args, state, metrics={"accuracy": 0.9})  # best
    cb.on_evaluate(args, state, metrics={"accuracy": 0.85})  # worse
    cb.on_evaluate(args, state, metrics={"accuracy": 0.84})  # worse
    assert not cb.stopped
    cb.on_evaluate(args, state, metrics={"accuracy": 0.83})  # patience exhausted
    assert cb.stopped


def test_early_stopping_resets_on_improvement():
    cb = EarlyStoppingCallback(patience=2, metric_name="accuracy")
    args = TrainingArguments()
    state = TrainerState()

    cb.on_evaluate(args, state, metrics={"accuracy": 0.8})
    cb.on_evaluate(args, state, metrics={"accuracy": 0.7})  # wait=1
    cb.on_evaluate(args, state, metrics={"accuracy": 0.85})  # improvement, reset
    assert cb.wait == 0
    assert not cb.stopped


def test_early_stopping_lower_is_better():
    cb = EarlyStoppingCallback(patience=2, metric_name="loss", greater_is_better=False)
    args = TrainingArguments()
    state = TrainerState()

    cb.on_evaluate(args, state, metrics={"loss": 1.0})
    cb.on_evaluate(args, state, metrics={"loss": 0.5})  # improvement
    assert cb.best_value == 0.5
    cb.on_evaluate(args, state, metrics={"loss": 0.6})  # worse
    cb.on_evaluate(args, state, metrics={"loss": 0.7})  # patience exhausted
    assert cb.stopped


def test_early_stopping_min_delta():
    cb = EarlyStoppingCallback(patience=2, metric_name="accuracy", min_delta=0.01)
    args = TrainingArguments()
    state = TrainerState()

    cb.on_evaluate(args, state, metrics={"accuracy": 0.80})
    cb.on_evaluate(args, state, metrics={"accuracy": 0.805})  # < min_delta
    assert cb.wait == 1  # Not considered improvement


def test_early_stopping_missing_metric_no_crash():
    cb = EarlyStoppingCallback(patience=3, metric_name="accuracy")
    args = TrainingArguments()
    state = TrainerState()
    # Should not raise
    cb.on_evaluate(args, state, metrics={"loss": 0.5})
    cb.on_evaluate(args, state, metrics=None)


def test_early_stopping_patience_one():
    cb = EarlyStoppingCallback(patience=1, metric_name="accuracy")
    args = TrainingArguments()
    state = TrainerState()

    cb.on_evaluate(args, state, metrics={"accuracy": 0.9})
    cb.on_evaluate(args, state, metrics={"accuracy": 0.8})
    assert cb.stopped


# Custom Callback Tests
def test_custom_callback_receives_events():
    events = []

    class TrackingCallback(TrainerCallback):
        def on_train_begin(self, args, state, **kwargs):
            events.append("begin")

        def on_evaluate(self, args, state, **kwargs):
            events.append("eval")

        def on_train_end(self, args, state, **kwargs):
            events.append("end")

    cb = TrackingCallback()
    args = TrainingArguments()
    state = TrainerState()

    cb.on_train_begin(args, state)
    cb.on_evaluate(args, state, metrics={"accuracy": 0.5})
    cb.on_train_end(args, state)

    assert events == ["begin", "eval", "end"]


# Trainer Integration Fixtures
@pytest.fixture
def dummy_train_data():
    """Create a simple in-memory dataset."""
    from unisignal.data.signal_dataset import BaseSignalDataset

    class InMemoryDataset(BaseSignalDataset):
        def __init__(self, n=32):
            self._n = n
            super().__init__(root="/tmp")

        def _load_metadata(self):
            self.samples = list(range(self._n))

        def _load_sample(self, idx):
            signal = torch.randn(1, 128)
            label = idx % 3
            return signal, label

        def _download(self):
            pass

    return InMemoryDataset(n=32)


@pytest.fixture
def simple_model():
    from unisignal.models import ResNet1D, ResNet1DConfig

    config = ResNet1DConfig(in_channels=1, num_classes=3, base_filters=16, num_blocks=1)
    return ResNet1D(config)


def requires_dependency(module_name: str, reason: Optional[str] = None) -> Any:
    """
    Generates a pytest skip marker for optional dependencies.
    """
    # Use the application's unified check
    has_module = is_module_available(module_name)

    if reason is None:
        reason = f"Optional dependency '{module_name}' is not installed."

    return pytest.mark.skipif(not has_module, reason=reason)


# Trainer Integration Tests
@requires_dependency("accelerate", reason="accelerate is required for integration tests")
def test_integration_train_one_epoch(simple_model, dummy_train_data):
    from unisignal.training import SignalTrainer, TrainingArguments

    args = TrainingArguments(
        output_dir="/tmp/unisignal_test",
        num_epochs=1,
        per_device_train_batch_size=8,
        logging_steps=1,
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
    )

    trainer = SignalTrainer(
        model=simple_model,
        args=args,
        train_dataset=dummy_train_data,
    )

    # Should complete without error
    state = trainer.train()
    assert state.epoch == 1
    assert state.global_step > 0


@requires_dependency("accelerate", reason="accelerate is required for integration tests")
def test_integration_train_with_eval(simple_model, dummy_train_data):
    from unisignal.evaluation import accuracy
    from unisignal.training import SignalTrainer, TrainingArguments

    args = TrainingArguments(
        output_dir="/tmp/unisignal_test_eval",
        num_epochs=2,
        per_device_train_batch_size=8,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
        logging_steps=100,
    )

    def compute_metrics(eval_pred):
        return {"accuracy": accuracy(eval_pred.predictions, eval_pred.label_ids)}

    trainer = SignalTrainer(
        model=simple_model,
        args=args,
        train_dataset=dummy_train_data,
        eval_dataset=dummy_train_data,  # Use same data for simplicity
        compute_metrics=compute_metrics,
    )

    state = trainer.train()
    assert state.epoch == 2


@requires_dependency("accelerate", reason="accelerate is required for integration tests")
def test_integration_train_with_callbacks(simple_model, dummy_train_data):
    from unisignal.training import SignalTrainer, TrainingArguments

    step_losses = []

    class LossTracker(TrainerCallback):
        def on_step_end(self, args, state, loss=None, **kwargs):
            if loss is not None:
                step_losses.append(loss)

    args = TrainingArguments(
        output_dir="/tmp/unisignal_test_cb",
        num_epochs=1,
        per_device_train_batch_size=8,
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
        logging_steps=100,
    )

    trainer = SignalTrainer(
        model=simple_model,
        args=args,
        train_dataset=dummy_train_data,
        callbacks=[LossTracker()],
    )

    trainer.train()
    assert len(step_losses) > 0
    assert all(isinstance(loss, float) for loss in step_losses)
