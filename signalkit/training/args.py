"""Training configuration for SignalTrainer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class TrainingArguments:
    """Arguments for SignalTrainer.

    Mirrors the HF Trainer API where applicable, but scoped to
    signal processing defaults.
    """

    # Output
    output_dir: str = "./output"
    overwrite_output_dir: bool = False
    run_name: Optional[str] = None

    # Training schedule
    num_epochs: int = 50
    max_steps: int = -1  # -1 = use num_epochs

    # Batch size
    per_device_train_batch_size: int = 32
    per_device_eval_batch_size: int = 64

    # Optimizer
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0

    # Scheduler
    lr_scheduler_type: str = "cosine"  # "cosine", "linear", "step", "constant"
    warmup_ratio: float = 0.1
    warmup_steps: int = 0  # Overrides warmup_ratio if > 0

    # Precision and performance
    mixed_precision: Optional[str] = None  # "fp16", "bf16"
    gradient_accumulation_steps: int = 1
    dataloader_num_workers: int = 4
    dataloader_pin_memory: bool = True

    # Evaluation
    eval_strategy: str = "epoch"  # "epoch", "steps", "no"
    eval_steps: int = 500
    metric_for_best_model: str = "accuracy"
    greater_is_better: bool = True

    # Checkpointing
    save_strategy: str = "epoch"  # "epoch", "steps", "no"
    save_steps: int = 500
    save_total_limit: int = 3
    load_best_model_at_end: bool = True

    # Logging
    logging_steps: int = 50
    logging_first_step: bool = True
    report_to: str = "tensorboard"  # "tensorboard", "wandb", "none"

    # Hub
    push_to_hub: bool = False
    hub_model_id: Optional[str] = None
    hub_token: Optional[str] = None

    # Reproducibility
    seed: int = 42
