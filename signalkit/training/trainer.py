"""Accelerate-based trainer for signal processing models.

This is the core training infrastructure. It wraps a standard PyTorch
training loop with HF Accelerate for distributed training, mixed precision,
and gradient accumulation.

Usage:
    trainer = SignalTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        compute_metrics=my_metrics_fn,
    )
    trainer.train()
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

from signalkit.data.signal_dataset import SignalCollator
from signalkit.training.args import TrainingArguments
from signalkit.training.callbacks import TrainerCallback, TrainerState

logger = logging.getLogger(__name__)


@dataclass
class EvalPrediction:
    """Container for evaluation predictions."""

    predictions: torch.Tensor
    label_ids: torch.Tensor


class SignalTrainer:
    """Accelerate-based trainer for signal classification/regression models.

    The model contract: forward(signal, labels=None) -> {"loss": ..., "logits": ...}
    """

    def __init__(
        self,
        model: nn.Module,
        args: TrainingArguments,
        train_dataset: Optional[Dataset] = None,
        eval_dataset: Optional[Dataset] = None,
        data_collator: Optional[Callable] = None,
        compute_metrics: Optional[Callable] = None,
        callbacks: Optional[List[TrainerCallback]] = None,
        optimizers: tuple = (None, None),  # (optimizer, scheduler)
    ):
        self.model = model
        self.args = args
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.data_collator = data_collator or SignalCollator()
        self.compute_metrics = compute_metrics
        self.callbacks = callbacks or []
        self.state = TrainerState()

        self._custom_optimizer, self._custom_scheduler = optimizers

        # Lazy import accelerate to allow signalkit to be imported without it
        try:
            from accelerate import Accelerator

            self.accelerator = Accelerator(
                mixed_precision=args.mixed_precision,
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                log_with=args.report_to if args.report_to != "none" else None,
                project_dir=args.output_dir,
            )
        except ImportError:
            raise ImportError(
                "HF Accelerate is required for training. Install it with: pip install accelerate"
            )

    def _create_dataloader(self, dataset: Dataset, shuffle: bool = False) -> DataLoader:
        batch_size = (
            self.args.per_device_train_batch_size
            if shuffle
            else self.args.per_device_eval_batch_size
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            drop_last=shuffle,
        )

    def create_optimizer(self) -> torch.optim.Optimizer:
        if self._custom_optimizer is not None:
            return self._custom_optimizer

        # No weight decay on bias and layernorm
        no_decay = {"bias", "LayerNorm.weight", "layernorm.weight", "bn"}
        params = [
            {
                "params": [
                    p
                    for n, p in self.model.named_parameters()
                    if not any(nd in n for nd in no_decay) and p.requires_grad
                ],
                "weight_decay": self.args.weight_decay,
            },
            {
                "params": [
                    p
                    for n, p in self.model.named_parameters()
                    if any(nd in n for nd in no_decay) and p.requires_grad
                ],
                "weight_decay": 0.0,
            },
        ]
        return AdamW(
            params,
            lr=self.args.learning_rate,
            betas=(self.args.adam_beta1, self.args.adam_beta2),
            eps=self.args.adam_epsilon,
        )

    def create_scheduler(self, optimizer: torch.optim.Optimizer, num_training_steps: int):
        if self._custom_scheduler is not None:
            return self._custom_scheduler

        warmup_steps = self.args.warmup_steps
        if warmup_steps == 0:
            warmup_steps = int(num_training_steps * self.args.warmup_ratio)

        if self.args.lr_scheduler_type == "cosine":
            # Linear warmup then cosine decay
            def lr_lambda(step):
                if step < warmup_steps:
                    return step / max(1, warmup_steps)
                progress = (step - warmup_steps) / max(1, num_training_steps - warmup_steps)
                return 0.5 * (1.0 + math.cos(math.pi * progress))

            return LambdaLR(optimizer, lr_lambda)

        elif self.args.lr_scheduler_type == "linear":

            def lr_lambda(step):
                if step < warmup_steps:
                    return step / max(1, warmup_steps)
                return max(
                    0.0,
                    (num_training_steps - step) / max(1, num_training_steps - warmup_steps),
                )

            return LambdaLR(optimizer, lr_lambda)

        elif self.args.lr_scheduler_type == "constant":
            return LambdaLR(optimizer, lambda _: 1.0)

        raise ValueError(f"Unknown scheduler: {self.args.lr_scheduler_type}")

    def compute_loss(self, model: nn.Module, batch: Dict[str, Any]) -> torch.Tensor:
        """Compute loss from a batch. Override for custom loss logic."""
        outputs = model(signal=batch["signal"], labels=batch["labels"])
        return outputs["loss"]

    def _call_callbacks(self, event: str, **kwargs):
        for cb in self.callbacks:
            fn = getattr(cb, event, None)
            if fn is not None:
                fn(self.args, self.state, **kwargs)

    def train(self):
        """Run the full training loop."""
        train_loader = self._create_dataloader(self.train_dataset, shuffle=True)
        eval_loader = (
            self._create_dataloader(self.eval_dataset) if self.eval_dataset is not None else None
        )

        optimizer = self.create_optimizer()
        num_training_steps = len(train_loader) * self.args.num_epochs
        scheduler = self.create_scheduler(optimizer, num_training_steps)

        # Prepare with Accelerate
        self.model, optimizer, train_loader, scheduler = self.accelerator.prepare(
            self.model, optimizer, train_loader, scheduler
        )
        if eval_loader is not None:
            eval_loader = self.accelerator.prepare(eval_loader)

        # Init tracking
        if self.args.report_to != "none":
            self.accelerator.init_trackers(self.args.run_name or "signalkit_training")

        self._call_callbacks("on_train_begin")
        logger.info(
            f"Starting training: {self.args.num_epochs} epochs, {len(train_loader)} steps/epoch"
        )

        global_step = 0
        best_metric = None

        for epoch in range(self.args.num_epochs):
            self.model.train()
            epoch_loss = 0.0
            num_batches = 0

            for step, batch in enumerate(train_loader):
                with self.accelerator.accumulate(self.model):
                    loss = self.compute_loss(self.model, batch)
                    self.accelerator.backward(loss)

                    if self.args.max_grad_norm > 0:
                        self.accelerator.clip_grad_norm_(
                            self.model.parameters(), self.args.max_grad_norm
                        )

                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                epoch_loss += loss.detach().item()
                num_batches += 1
                global_step += 1

                # Logging
                if global_step % self.args.logging_steps == 0:
                    avg_loss = epoch_loss / num_batches
                    lr = scheduler.get_last_lr()[0]
                    self.accelerator.log(
                        {"train/loss": avg_loss, "train/lr": lr},
                        step=global_step,
                    )
                    logger.info(
                        f"Epoch {epoch + 1}/{self.args.num_epochs} "
                        f"Step {step + 1}/{len(train_loader)} "
                        f"Loss: {avg_loss:.4f} LR: {lr:.2e}"
                    )

                self._call_callbacks("on_step_end", loss=loss.item(), step=global_step)

            # Evaluation
            if eval_loader is not None and self.args.eval_strategy == "epoch":
                metrics = self.evaluate(eval_loader)
                self.accelerator.log(
                    {f"eval/{k}": v for k, v in metrics.items()},
                    step=global_step,
                )
                logger.info(f"Epoch {epoch + 1} eval: {metrics}")

                # Track best model
                if self.args.metric_for_best_model in metrics:
                    current = metrics[self.args.metric_for_best_model]
                    if (
                        best_metric is None
                        or (self.args.greater_is_better and current > best_metric)
                        or (not self.args.greater_is_better and current < best_metric)
                    ):
                        best_metric = current
                        self._save_checkpoint("best")

                self._call_callbacks("on_evaluate", metrics=metrics)

            # Checkpoint
            if self.args.save_strategy == "epoch":
                self._save_checkpoint(f"epoch_{epoch + 1}")

            self.state.epoch = epoch + 1
            self.state.global_step = global_step

        self._call_callbacks("on_train_end")

        if self.args.report_to != "none":
            self.accelerator.end_training()

        return self.state

    @torch.no_grad()
    def evaluate(self, eval_loader=None) -> Dict[str, float]:
        """Run evaluation and return metrics."""
        if eval_loader is None:
            if self.eval_dataset is None:
                raise ValueError("No evaluation dataset provided.")
            eval_loader = self._create_dataloader(self.eval_dataset)
            eval_loader = self.accelerator.prepare(eval_loader)

        self.model.eval()
        all_preds = []
        all_labels = []
        total_loss = 0.0
        num_batches = 0

        for batch in eval_loader:
            outputs = self.model(signal=batch["signal"], labels=batch["labels"])
            total_loss += outputs["loss"].item()
            num_batches += 1

            logits = outputs["logits"]
            preds = logits.argmax(dim=-1)

            # Gather across processes
            preds = self.accelerator.gather_for_metrics(preds)
            labels = self.accelerator.gather_for_metrics(batch["labels"])

            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())

        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)

        metrics = {"eval_loss": total_loss / max(num_batches, 1)}

        if self.compute_metrics is not None:
            eval_pred = EvalPrediction(predictions=all_preds, label_ids=all_labels)
            user_metrics = self.compute_metrics(eval_pred)
            metrics.update(user_metrics)

        self.model.train()
        return metrics

    def _save_checkpoint(self, name: str):
        """Save model checkpoint."""
        save_dir = Path(self.args.output_dir) / name
        save_dir.mkdir(parents=True, exist_ok=True)

        # Unwrap model from Accelerate wrappers
        unwrapped = self.accelerator.unwrap_model(self.model)

        if hasattr(unwrapped, "config"):
            unwrapped.config.save_pretrained(str(save_dir))

        self.accelerator.save(unwrapped.state_dict(), save_dir / "model.pt")
        logger.info(f"Saved checkpoint to {save_dir}")

    def push_to_hub(self, repo_id: Optional[str] = None, **kwargs):
        """Push model to HF Hub."""
        # Placeholder for hub integration
        raise NotImplementedError("Hub integration is Phase 2. Use save_pretrained() for now.")
