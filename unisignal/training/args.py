"""Training configuration for SignalTrainer."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Optional, Union

SCHEDULERS = ("cosine", "linear", "constant", "step", "cosine_with_restarts")
STRATEGIES = ("epoch", "steps", "no")
PRECISIONS = (None, "no", "fp16", "bf16")
REPORTERS = ("tensorboard", "wandb", "none", "all")
# Substrings of metric names where lower values are better.
LOWER_IS_BETTER = (
    "loss", "mse", "mae", "rmse", "mape", "mase", "hamming", "error", "wer", "cer", "wql", "crps",
)  # fmt: skip


def infer_greater_is_better(metric: str) -> bool:
    name = metric.lower().removeprefix("eval_")
    return not any(tok in name for tok in LOWER_IS_BETTER)


@dataclass
class TrainingArguments:
    """Arguments for `SignalTrainer`.

    Mirrors the HF Trainer API where applicable, scoped to signal-processing
    defaults. All fields are JSON-serialisable (`to_json` / `from_json`).
    """

    # Output
    output_dir: str = "./output"
    overwrite_output_dir: bool = False
    run_name: Optional[str] = None

    # Training schedule
    num_epochs: int = 50
    max_steps: int = -1  # > 0 overrides num_epochs (counted in optimizer steps)

    # Batch size
    per_device_train_batch_size: int = 32
    per_device_eval_batch_size: int = 64

    # Optimizer
    optimizer: str = "adamw"  # "adamw", "adam", "sgd"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    sgd_momentum: float = 0.9
    max_grad_norm: float = 1.0

    # Scheduler
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.1
    warmup_steps: int = 0  # Overrides warmup_ratio if > 0
    step_size_epochs: int = 30  # "step" scheduler: decay every N epochs
    gamma: float = 0.1  # "step" scheduler decay factor
    num_cycles: int = 1  # "cosine_with_restarts"

    # Precision and performance
    mixed_precision: Optional[str] = None  # "fp16", "bf16"
    gradient_accumulation_steps: int = 1
    torch_compile: bool = False
    torch_compile_mode: Optional[str] = None  # e.g. "max-autotune"
    tf32: bool = True  # allow TF32 matmuls/convs on Ampere+ GPUs
    cudnn_benchmark: bool = True
    dataloader_num_workers: int = 0
    dataloader_pin_memory: bool = True
    dataloader_persistent_workers: bool = True
    dataloader_prefetch_factor: Optional[int] = None
    dataloader_drop_last: bool = True
    skip_nonfinite_loss: bool = True
    use_cpu: bool = False

    # Evaluation
    eval_strategy: str = "epoch"
    eval_steps: int = 500
    metric_for_best_model: str = "accuracy"
    greater_is_better: Optional[bool] = None  # None: inferred (False for *loss*)

    # Checkpointing
    save_strategy: str = "epoch"
    save_steps: int = 500
    save_total_limit: Optional[int] = 3
    save_optimizer_state: bool = True
    load_best_model_at_end: bool = True

    # Logging
    logging_steps: int = 50
    logging_first_step: bool = True
    report_to: str = "none"
    disable_tqdm: bool = True

    # Hub
    push_to_hub: bool = False
    hub_model_id: Optional[str] = None
    hub_token: Optional[str] = None
    hub_private_repo: bool = True

    # Reproducibility
    seed: int = 42

    def __post_init__(self):
        if self.lr_scheduler_type not in SCHEDULERS:
            raise ValueError(f"lr_scheduler_type must be one of {SCHEDULERS}")
        for name in ("eval_strategy", "save_strategy"):
            if getattr(self, name) not in STRATEGIES:
                raise ValueError(f"{name} must be one of {STRATEGIES}")
        if self.mixed_precision not in PRECISIONS:
            raise ValueError(f"mixed_precision must be one of {PRECISIONS}")
        if self.report_to not in REPORTERS:
            raise ValueError(f"report_to must be one of {REPORTERS}")
        if self.optimizer not in ("adamw", "adam", "sgd"):
            raise ValueError("optimizer must be 'adamw', 'adam' or 'sgd'")
        if self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be >= 1")
        if not 0.0 <= self.warmup_ratio < 1.0:
            raise ValueError("warmup_ratio must be in [0, 1)")
        if self.greater_is_better is None:
            self.greater_is_better = infer_greater_is_better(self.metric_for_best_model)
        if self.push_to_hub and not self.hub_model_id:
            raise ValueError("push_to_hub=True requires hub_model_id")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("hub_token", None)  # never persist secrets
        return d

    def to_json(self, path: Union[str, Path]) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> TrainingArguments:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})
