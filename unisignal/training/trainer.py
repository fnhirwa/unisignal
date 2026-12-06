"""Accelerate-based trainer for signal processing models.

Wraps a PyTorch training loop with HF Accelerate for distributed training,
mixed precision and gradient accumulation. Works for every task contract in
`unisignal.base` (classification, forecasting, denoising, separation,
detection) and for any ``nn.Module`` returning ``{"loss": ..., <output>: ...}``.

Usage:
    trainer = SignalTrainer(model, args, train_dataset=train_ds, eval_dataset=eval_ds,
                            compute_metrics=build_compute_metrics("classification"))
    trainer.train()
"""

from __future__ import annotations

import inspect
import logging
import math
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Union

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

from unisignal.core.imports import is_module_available
from unisignal.data.collators import default_collator
from unisignal.evaluation.compute import EvalPrediction
from unisignal.training.args import TrainingArguments
from unisignal.training.callbacks import TrainerCallback, TrainerControl, TrainerState

logger = logging.getLogger(__name__)

# task -> (input key, target key, output key)
TASK_IO: dict[str, tuple[str, str, str]] = {
    "classification": ("signal", "labels", "logits"),
    "forecasting": ("past", "future", "predictions"),
    "denoising": ("noisy", "clean", "enhanced"),
    "separation": ("mixture", "sources", "estimates"),
    "detection": ("signal", "targets", "detections"),
}

CHECKPOINT_PREFIX = "checkpoint"
_CKPT_RE = re.compile(rf"^{CHECKPOINT_PREFIX}-(\d+)$")

__all__ = ["EvalPrediction", "PredictionOutput", "SignalTrainer", "TASK_IO"]


@dataclass
class PredictionOutput:
    predictions: Any
    label_ids: Any
    scores: Optional[torch.Tensor]
    metrics: dict[str, float]


def _unwrap_compiled(model: nn.Module) -> nn.Module:
    return getattr(model, "_orig_mod", model)


def get_parameter_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    """Decay only weight matrices/kernels: biases, norm params and other 1-D
    tensors (and learned positional tables) are excluded."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "pos_embed" in name or "cls_token" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [{"params": decay, "weight_decay": weight_decay}]
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def _schedule_lambda(args: TrainingArguments, total: int, warmup: int, steps_per_epoch: int):
    kind = args.lr_scheduler_type

    def warm(step):
        return step / max(1, warmup)

    if kind == "constant":
        return lambda step: warm(step) if step < warmup else 1.0
    if kind == "linear":
        return lambda step: (
            warm(step) if step < warmup else max(0.0, (total - step) / max(1, total - warmup))
        )
    if kind == "step":
        period = max(1, args.step_size_epochs * steps_per_epoch)
        return lambda step: warm(step) if step < warmup else args.gamma ** (step // period)

    cycles = args.num_cycles if kind == "cosine_with_restarts" else None

    def cosine(step):
        if step < warmup:
            return warm(step)
        progress = (step - warmup) / max(1, total - warmup)
        if progress >= 1.0:
            return 0.0
        if cycles is not None:
            progress = (progress * cycles) % 1.0
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return cosine


class SignalTrainer:
    """Accelerate-based trainer for every UniSignal task.

    Args:
        model: model whose ``forward`` returns a dict with ``"loss"``.
        args: `TrainingArguments`.
        train_dataset: map-style dataset returning dicts.
        eval_dataset: map-style dataset returning dicts.
        data_collator: defaults to a task-appropriate `SignalCollator`.
        compute_metrics: ``EvalPrediction -> dict`` (see
            `unisignal.evaluation.build_compute_metrics`).
        callbacks: list of `TrainerCallback`.
        optimizers: optional ``(optimizer, scheduler)`` overrides.
        task: task name; inferred from the model's ``task`` tag when omitted.
        batch_transforms: callable applied on-device to the input tensor of
            each *training* batch (fast GPU augmentation).
        preprocessor: transform pipeline saved alongside checkpoints.
    """

    def __init__(
        self,
        model: nn.Module,
        args: TrainingArguments,
        train_dataset: Optional[Dataset] = None,
        eval_dataset: Optional[Dataset] = None,
        data_collator: Optional[Callable] = None,
        compute_metrics: Optional[Callable[[EvalPrediction], dict[str, float]]] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple = (None, None),
        task: Optional[str] = None,
        batch_transforms: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        preprocessor: Optional[Any] = None,
    ):
        if not is_module_available("accelerate"):
            raise ImportError(
                "HF Accelerate is required for training: pip install 'unisignal[train]'"
            )
        from accelerate import Accelerator
        from accelerate.utils import set_seed

        self.args = args
        set_seed(args.seed)
        self.task = task or self._infer_task(model)
        if self.task not in TASK_IO:
            raise ValueError(f"Unknown task '{self.task}'; expected one of {list(TASK_IO)}")
        self.input_key, self.target_key, self.output_key = TASK_IO[self.task]
        self.multi_label = getattr(getattr(model, "config", None), "problem_type", "") == (
            "multi_label"
        )

        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.data_collator = data_collator or default_collator(self.task)
        self.compute_metrics = compute_metrics
        self.callbacks = list(callbacks or [])
        self.batch_transforms = batch_transforms
        self.preprocessor = preprocessor
        self.state = TrainerState()
        self.control = TrainerControl()
        self._custom_optimizer, self._custom_scheduler = optimizers
        self._best_state: Optional[dict[str, torch.Tensor]] = None

        self._reset_accelerate_state()
        log_with = None
        if args.report_to != "none":
            log_with = self._available_trackers(args.report_to)
        self.accelerator = Accelerator(
            mixed_precision=args.mixed_precision or "no",
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            log_with=log_with,
            project_dir=args.output_dir,
            cpu=args.use_cpu,
        )
        self._configure_backends()

        self.model = model.to(self.accelerator.device)
        self._forward_params, self._forward_var_kw = self._inspect_forward(model)
        if args.torch_compile:
            self.model = torch.compile(self.model, mode=args.torch_compile_mode)
        self._call("on_init_end")

    # ---------------------------------------------------------------- setup
    @staticmethod
    def _infer_task(model: nn.Module) -> str:
        task = model.get_tag("task") if hasattr(model, "get_tag") else None
        return task or "classification"

    @staticmethod
    def _reset_accelerate_state() -> None:
        """Allow several trainers with different settings in one process.

        Accelerate keeps a process-wide singleton; in single-process runs
        (notebooks, sweeps, tests) we reset it so each trainer can choose its
        own precision/device. Distributed launches are left untouched.
        """
        from accelerate.state import AcceleratorState, PartialState

        if not AcceleratorState._shared_state:
            return
        if PartialState._shared_state and PartialState().num_processes > 1:
            return
        AcceleratorState._reset_state(reset_partial_state=True)

    @staticmethod
    def _available_trackers(report_to: str):
        wanted = ["tensorboard", "wandb"] if report_to == "all" else [report_to]
        modules = {"tensorboard": "tensorboard", "wandb": "wandb"}
        found = [t for t in wanted if is_module_available(modules[t])]
        missing = set(wanted) - set(found)
        if missing:
            logger.warning("Trackers %s not installed; logging to them is disabled", missing)
        return found or None

    def _configure_backends(self) -> None:
        if torch.cuda.is_available() and not self.args.use_cpu:
            torch.backends.cuda.matmul.allow_tf32 = self.args.tf32
            torch.backends.cudnn.allow_tf32 = self.args.tf32
            torch.backends.cudnn.benchmark = self.args.cudnn_benchmark

    @staticmethod
    def _inspect_forward(model: nn.Module) -> tuple[set[str], bool]:
        params = inspect.signature(_unwrap_compiled(model).forward).parameters
        named = {n for n, p in params.items() if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)}
        var_kw = any(p.kind == p.VAR_KEYWORD for p in params.values())
        return named, var_kw

    def _model_inputs(self, batch: dict[str, Any], with_targets: bool = True) -> dict[str, Any]:
        inputs = {k: v for k, v in batch.items() if k in self._forward_params}
        if not with_targets:
            inputs.pop(self.target_key, None)
        return inputs

    def _call(self, event: str, **kwargs) -> None:
        for cb in self.callbacks:
            fn = getattr(cb, event, None)
            if fn is not None:
                # `control` by keyword so callbacks written as (args, state, **kw) keep working
                fn(self.args, self.state, control=self.control, **kwargs)

    # ----------------------------------------------------------- dataloaders
    def _create_dataloader(self, dataset: Dataset, train: bool = False) -> DataLoader:
        args = self.args
        workers = args.dataloader_num_workers
        kwargs: dict[str, Any] = {}
        if workers > 0:
            kwargs["persistent_workers"] = args.dataloader_persistent_workers
            if args.dataloader_prefetch_factor is not None:
                kwargs["prefetch_factor"] = args.dataloader_prefetch_factor
        drop_last = train and args.dataloader_drop_last
        bs = args.per_device_train_batch_size if train else args.per_device_eval_batch_size
        if drop_last and len(dataset) < bs:
            drop_last = False  # never produce an empty epoch
        return DataLoader(
            dataset,
            batch_size=bs,
            shuffle=train,
            collate_fn=self.data_collator,
            num_workers=workers,
            pin_memory=args.dataloader_pin_memory and torch.cuda.is_available(),
            drop_last=drop_last,
            **kwargs,
        )

    def get_train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise ValueError("Training requires a train_dataset")
        return self._create_dataloader(self.train_dataset, train=True)

    # ------------------------------------------------- optimizer / scheduler
    def create_optimizer(self) -> torch.optim.Optimizer:
        if self._custom_optimizer is not None:
            return self._custom_optimizer
        args = self.args
        groups = get_parameter_groups(_unwrap_compiled(self.model), args.weight_decay)
        on_cuda = self.accelerator.device.type == "cuda"
        if args.optimizer == "sgd":
            return torch.optim.SGD(
                groups, lr=args.learning_rate, momentum=args.sgd_momentum, nesterov=True
            )
        cls = torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.Adam
        return cls(
            groups,
            lr=args.learning_rate,
            betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_epsilon,
            # Fused CUDA kernel: one launch for all params instead of per-tensor ops.
            fused=on_cuda,
        )

    def create_scheduler(
        self,
        optimizer: torch.optim.Optimizer,
        num_training_steps: int,
        steps_per_epoch: int = 1,
    ):
        if self._custom_scheduler is not None:
            return self._custom_scheduler
        warmup = self.args.warmup_steps or int(num_training_steps * self.args.warmup_ratio)
        fn = _schedule_lambda(self.args, num_training_steps, warmup, steps_per_epoch)
        return LambdaLR(optimizer, fn)

    # ---------------------------------------------------------------- loss
    def compute_loss(self, model: nn.Module, batch: dict[str, Any]):
        """Compute loss from a batch. Override for custom loss logic.

        Returns the loss tensor (and model outputs as second element when
        called internally with ``return_outputs=True``).
        """
        outputs = model(**self._model_inputs(batch))
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]
        if loss is None:
            raise ValueError(
                f"Model returned loss=None; does the batch contain '{self.target_key}'?"
            )
        return loss

    # ------------------------------------------------------------- training
    def _num_update_steps(self, loader_len: int) -> tuple[int, int]:
        per_epoch = max(1, math.ceil(loader_len / self.args.gradient_accumulation_steps))
        if self.args.max_steps > 0:
            return per_epoch, self.args.max_steps
        return per_epoch, per_epoch * self.args.num_epochs

    def train(self, resume_from_checkpoint: Optional[Union[str, bool]] = None) -> TrainerState:
        """Run the full training loop; returns the final `TrainerState`."""
        args = self.args
        acc = self.accelerator
        train_loader = self.get_train_dataloader()
        eval_loader = (
            self._create_dataloader(self.eval_dataset) if self.eval_dataset is not None else None
        )

        steps_per_epoch, max_steps = self._num_update_steps(len(train_loader))
        num_epochs = math.ceil(max_steps / steps_per_epoch)
        optimizer = self.create_optimizer()
        scheduler = self.create_scheduler(optimizer, max_steps, steps_per_epoch)

        self.model, optimizer, train_loader = acc.prepare(self.model, optimizer, train_loader)
        if eval_loader is not None:
            eval_loader = acc.prepare(eval_loader)
        self.optimizer, self.lr_scheduler = optimizer, scheduler
        self._eval_loader = eval_loader

        self.state = TrainerState(max_steps=max_steps)
        self.control = TrainerControl()
        start_epoch, skip_batches = 0, 0
        if resume_from_checkpoint:
            ckpt = self._resolve_checkpoint(resume_from_checkpoint)
            self._load_checkpoint(ckpt, optimizer, scheduler)
            start_epoch = self.state.global_step // steps_per_epoch
            skip_batches = (
                self.state.global_step % steps_per_epoch
            ) * args.gradient_accumulation_steps
            logger.info("Resumed from %s at step %d", ckpt, self.state.global_step)

        if args.report_to != "none" and acc.trackers is not None:
            acc.init_trackers(args.run_name or "unisignal", config=args.to_dict())

        self._call("on_train_begin")
        logger.info(
            "Training %s: %d epochs x %d update steps (max_steps=%d)",
            self.task,
            num_epochs,
            steps_per_epoch,
            max_steps,
        )
        observe_steps = any(
            type(cb).on_step_end is not TrainerCallback.on_step_end for cb in self.callbacks
        )
        tr_loss = torch.zeros((), device=acc.device)
        logged_steps = 0
        model = self.model

        for epoch in range(start_epoch, num_epochs):
            model.train()
            self._call("on_epoch_begin")
            loader = train_loader
            if skip_batches:
                loader = acc.skip_first_batches(train_loader, skip_batches)
                skip_batches = 0
            for batch in loader:
                self._call("on_step_begin")
                if self.batch_transforms is not None:
                    batch[self.input_key] = self.batch_transforms(batch[self.input_key])
                with acc.accumulate(model):
                    loss = self.compute_loss(model, batch)
                    if args.skip_nonfinite_loss and not torch.isfinite(loss.detach()):
                        logger.warning(
                            "Non-finite loss at step %d; skipping", self.state.global_step
                        )
                        optimizer.zero_grad(set_to_none=True)
                        continue
                    acc.backward(loss)
                    if acc.sync_gradients:
                        if args.max_grad_norm and args.max_grad_norm > 0:
                            acc.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                        self._call(
                            "on_before_optimizer_step",
                            model=_unwrap_compiled(acc.unwrap_model(model)),
                        )
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                tr_loss += loss.detach() / args.gradient_accumulation_steps
                if not acc.sync_gradients:
                    continue

                scheduler.step()
                self.state.global_step += 1
                logged_steps += 1
                self.state.epoch = (
                    epoch
                    + (self.state.global_step % steps_per_epoch or steps_per_epoch)
                    / steps_per_epoch
                )
                step = self.state.global_step

                if observe_steps:
                    self._call("on_step_end", loss=loss.detach().float().item(), step=step)
                else:
                    self._call("on_step_end", step=step)

                if step % args.logging_steps == 0 or (args.logging_first_step and step == 1):
                    avg = acc.reduce(tr_loss, reduction="mean").item() / max(1, logged_steps)
                    self._log({"loss": avg, "learning_rate": scheduler.get_last_lr()[0]})
                    tr_loss.zero_()
                    logged_steps = 0

                if args.eval_strategy == "steps" and step % args.eval_steps == 0:
                    self.control.should_evaluate = True
                if args.save_strategy == "steps" and step % args.save_steps == 0:
                    self.control.should_save = True
                self._maybe_evaluate_and_save()
                if self.control.should_training_stop or step >= max_steps:
                    break

            self.state.epoch = epoch + 1
            self._call("on_epoch_end")
            if args.eval_strategy == "epoch":
                self.control.should_evaluate = True
            if args.save_strategy == "epoch":
                self.control.should_save = True
            self._maybe_evaluate_and_save()
            if self.control.should_training_stop or self.state.global_step >= max_steps:
                break

        if args.load_best_model_at_end:
            self._load_best()
        self._call("on_train_end")
        if args.report_to != "none" and acc.trackers:
            acc.end_training()
        if args.push_to_hub:
            self.push_to_hub()
        return self.state

    def _log(self, logs: dict[str, float]) -> None:
        logs = {**logs, "epoch": round(float(self.state.epoch), 4), "step": self.state.global_step}
        self.state.log_history.append(logs)
        if self.accelerator.trackers:
            self.accelerator.log({f"train/{k}": v for k, v in logs.items()}, step=logs["step"])
        logger.info("%s", logs)
        self._call("on_log", logs=logs)

    def _maybe_evaluate_and_save(self) -> Optional[dict[str, float]]:
        metrics = None
        if self.control.should_evaluate and self._eval_loader is not None:
            metrics = self.evaluate(self._eval_loader)
            self._track_best(metrics)
        if self.control.should_save:
            self._save_checkpoint()
        self.control.reset_step()
        return metrics

    def _metric_value(self, metrics: dict[str, float]) -> Optional[float]:
        name = self.args.metric_for_best_model
        for key in (name, f"eval_{name}", name.removeprefix("eval_")):
            if key in metrics:
                return metrics[key]
        return None

    def _is_better(self, value: float, best: Optional[float]) -> bool:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return False
        if best is None:
            return True
        return value > best if self.args.greater_is_better else value < best

    def _track_best(self, metrics: dict[str, float]) -> None:
        value = self._metric_value(metrics)
        if not self._is_better(value, self.state.best_metric):
            return
        self.state.best_metric = value
        if self.args.save_strategy == "no":
            if self.args.load_best_model_at_end:
                unwrapped = self._unwrapped()
                self._best_state = {
                    k: v.detach().to("cpu", copy=True) for k, v in unwrapped.state_dict().items()
                }
        else:
            path = self._save_checkpoint(best=True)
            self.state.best_model_checkpoint = str(path)

    def _load_best(self) -> None:
        unwrapped = self._unwrapped()
        if self._best_state is not None:
            unwrapped.load_state_dict(self._best_state)
        elif self.state.best_model_checkpoint:
            from unisignal.hub.hub_mixin import load_state_dict

            state = load_state_dict(Path(self.state.best_model_checkpoint), map_location="cpu")
            unwrapped.load_state_dict(state)
        else:
            return
        logger.info(
            "Loaded best model (%s=%s)", self.args.metric_for_best_model, self.state.best_metric
        )

    # ----------------------------------------------------------- evaluation
    def _unwrapped(self) -> nn.Module:
        return _unwrap_compiled(self.accelerator.unwrap_model(self.model))

    @torch.no_grad()
    def _run_eval(self, loader, with_targets: bool = True):
        acc = self.accelerator
        model = self.model
        was_training = model.training
        model.eval()
        preds, scores, refs, extras_acc = [], [], [], {}
        loss_sum = torch.zeros((), device=acc.device, dtype=torch.float64)
        n_sum = torch.zeros((), device=acc.device, dtype=torch.float64)
        has_targets = False
        for batch in loader:
            has_t = with_targets and batch.get(self.target_key) is not None
            has_targets = has_targets or has_t
            outputs = model(**self._model_inputs(batch, with_targets=has_t))
            out = outputs[self.output_key]
            bs = batch[self.input_key].shape[0]
            if has_t and outputs.get("loss") is not None:
                loss_sum += outputs["loss"].detach().double() * bs
                n_sum += bs
            if self.task == "detection":
                preds.extend(out)
                if has_t:
                    refs.extend(batch[self.target_key])
                continue
            if self.task == "classification":
                logits = out.float()
                prob = torch.sigmoid(logits) if self.multi_label else logits.softmax(-1)
                pred = (prob > 0.5).long() if self.multi_label else logits.argmax(-1)
                scores.append(acc.gather_for_metrics(prob).cpu())
                preds.append(acc.gather_for_metrics(pred).cpu())
            else:
                preds.append(acc.gather_for_metrics(out.float().contiguous()).cpu())
                quantiles = outputs.get("quantiles") if isinstance(outputs, dict) else None
                if quantiles is not None:
                    scores.append(acc.gather_for_metrics(quantiles.float().contiguous()).cpu())
            if has_t:
                refs.append(acc.gather_for_metrics(batch[self.target_key]).cpu())
            for k, v in batch.items():
                if k in (self.input_key, self.target_key, "attention_mask", "lengths"):
                    continue
                if isinstance(v, torch.Tensor) and v.dim() == 1 and v.shape[0] == bs:
                    extras_acc.setdefault(k, []).append(acc.gather_for_metrics(v).cpu())
        model.train(was_training)

        total_loss = acc.reduce(loss_sum, reduction="sum")
        total_n = acc.reduce(n_sum, reduction="sum")
        loss = (total_loss / total_n).item() if total_n.item() > 0 else None
        cat = (
            (lambda xs: torch.cat(xs) if xs else None)
            if self.task != "detection"
            else (lambda xs: xs)
        )
        extras: dict[str, Any] = {k: torch.cat(v) for k, v in extras_acc.items()}
        levels = getattr(getattr(self._unwrapped(), "config", None), "quantiles", None)
        if scores and self.task == "forecasting" and levels is not None:
            extras["quantile_levels"] = torch.tensor(list(levels), dtype=torch.float32)
        return EvalPrediction(
            predictions=cat(preds),
            label_ids=cat(refs) if has_targets else None,
            scores=torch.cat(scores) if scores else None,
            extras=extras,
        ), loss

    def evaluate(self, eval_loader=None) -> dict[str, float]:
        """Evaluate and return metrics (``eval_loss`` plus ``compute_metrics`` output)."""
        if eval_loader is None:
            if self.eval_dataset is None:
                raise ValueError("No evaluation dataset provided.")
            eval_loader = self.accelerator.prepare(self._create_dataloader(self.eval_dataset))
        pred, loss = self._run_eval(eval_loader)
        metrics: dict[str, float] = {}
        if loss is not None:
            metrics["eval_loss"] = loss
        if self.compute_metrics is not None and pred.label_ids is not None:
            metrics.update(self.compute_metrics(pred))
        self.state.log_history.append({**metrics, "step": self.state.global_step})
        if self.accelerator.trackers:
            self.accelerator.log(
                {f"eval/{k}": v for k, v in metrics.items()}, step=self.state.global_step
            )
        self._call("on_evaluate", metrics=metrics)
        return metrics

    def predict(self, dataset: Dataset) -> PredictionOutput:
        """Run inference on ``dataset``; computes metrics if targets are present."""
        loader = self.accelerator.prepare(self._create_dataloader(dataset))
        pred, loss = self._run_eval(loader)
        metrics: dict[str, float] = {}
        if loss is not None:
            metrics["test_loss"] = loss
        if self.compute_metrics is not None and pred.label_ids is not None:
            metrics.update({f"test_{k}": v for k, v in self.compute_metrics(pred).items()})
        return PredictionOutput(pred.predictions, pred.label_ids, pred.scores, metrics)

    # ---------------------------------------------------------- checkpoints
    def _save_model(self, directory: Path) -> None:
        unwrapped = self._unwrapped()
        if hasattr(unwrapped, "save_pretrained"):
            unwrapped.save_pretrained(directory, model_card=False)
        else:
            from unisignal.hub.hub_mixin import save_state_dict

            save_state_dict(unwrapped.state_dict(), directory)
        if self.preprocessor is not None and hasattr(self.preprocessor, "save"):
            try:
                self.preprocessor.save(directory)
            except TypeError as err:
                logger.warning("Preprocessor not serialisable: %s", err)

    def _save_checkpoint(self, best: bool = False) -> Path:
        acc = self.accelerator
        out = Path(self.args.output_dir)
        directory = out / ("best" if best else f"{CHECKPOINT_PREFIX}-{self.state.global_step}")
        acc.wait_for_everyone()
        if acc.is_main_process:
            directory.mkdir(parents=True, exist_ok=True)
            self._save_model(directory)
            if not best and self.args.save_optimizer_state:
                torch.save(self.optimizer.state_dict(), directory / "optimizer.pt")
                torch.save(self.lr_scheduler.state_dict(), directory / "scheduler.pt")
                torch.save(
                    {
                        "torch": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state_all()
                        if torch.cuda.is_available()
                        else None,
                    },
                    directory / "rng_state.pt",
                )
            self.state.save(directory / "trainer_state.json")
            self.args.to_json(directory / "training_args.json")
            if not best:
                self._rotate_checkpoints()
        acc.wait_for_everyone()
        self._call("on_save", path=str(directory))
        return directory

    def _sorted_checkpoints(self) -> list[Path]:
        out = Path(self.args.output_dir)
        if not out.exists():
            return []
        ckpts = [(int(m.group(1)), p) for p in out.iterdir() if (m := _CKPT_RE.match(p.name))]
        return [p for _, p in sorted(ckpts)]

    def _rotate_checkpoints(self) -> None:
        limit = self.args.save_total_limit
        if not limit or limit <= 0:
            return
        ckpts = self._sorted_checkpoints()
        for path in ckpts[: max(0, len(ckpts) - limit)]:
            if self.state.best_model_checkpoint and Path(self.state.best_model_checkpoint) == path:
                continue
            shutil.rmtree(path, ignore_errors=True)

    def _resolve_checkpoint(self, resume: Union[str, bool]) -> Path:
        if resume is True:
            ckpts = self._sorted_checkpoints()
            if not ckpts:
                raise FileNotFoundError(f"No checkpoints in {self.args.output_dir}")
            return ckpts[-1]
        path = Path(resume)
        if not path.is_dir():
            raise FileNotFoundError(path)
        return path

    def _load_checkpoint(self, path: Path, optimizer, scheduler) -> None:
        from unisignal.hub.hub_mixin import load_state_dict

        self._unwrapped().load_state_dict(load_state_dict(path, map_location="cpu"))
        if (path / "optimizer.pt").exists():
            optimizer.load_state_dict(
                torch.load(path / "optimizer.pt", map_location="cpu", weights_only=True)
            )
        if (path / "scheduler.pt").exists():
            scheduler.load_state_dict(torch.load(path / "scheduler.pt", weights_only=False))
        if (path / "rng_state.pt").exists():
            rng = torch.load(path / "rng_state.pt", weights_only=False)
            torch.set_rng_state(rng["torch"])
            if rng.get("cuda") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(rng["cuda"])
        if (path / "trainer_state.json").exists():
            loaded = TrainerState.load(path / "trainer_state.json")
            loaded.max_steps = self.state.max_steps
            self.state = loaded

    # ------------------------------------------------------------------ hub
    def save_model(self, output_dir: Optional[str] = None) -> Path:
        """Save the (unwrapped) model and preprocessor for deployment."""
        directory = Path(output_dir or self.args.output_dir) / "final"
        if self.accelerator.is_main_process:
            self._save_model(directory)
        return directory

    def push_to_hub(self, repo_id: Optional[str] = None, **kwargs) -> str:
        repo_id = repo_id or self.args.hub_model_id
        if not repo_id:
            raise ValueError("push_to_hub needs repo_id or args.hub_model_id")
        model = self._unwrapped()
        if not hasattr(model, "push_to_hub"):
            raise TypeError("Model does not implement push_to_hub (use BaseSignalModel)")
        metrics = None
        evals = [h for h in self.state.log_history if "eval_loss" in h]
        if evals:
            metrics = {k: v for k, v in evals[-1].items() if isinstance(v, float)}
        return model.push_to_hub(
            repo_id,
            private=self.args.hub_private_repo,
            token=self.args.hub_token,
            model_card_kwargs={"metrics": metrics, "transforms": self.preprocessor},
            **kwargs,
        )
