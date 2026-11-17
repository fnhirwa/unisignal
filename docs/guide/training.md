# Training

[`SignalTrainer`][signalkit.training.trainer.SignalTrainer] trains any
SignalKit model. It reads the task from the model's tags and wires up the
right batch keys, collator, loss and metrics.

```python
from signalkit.data import SyntheticSignalDataset
from signalkit.evaluation import build_compute_metrics
from signalkit.models import create
from signalkit.training import EarlyStoppingCallback, SignalTrainer, TrainingArguments

train_ds = SyntheticSignalDataset(num_samples=128, num_classes=3, length=128)
eval_ds = SyntheticSignalDataset(num_samples=48, num_classes=3, length=128, seed=1)

args = TrainingArguments(
    output_dir="./runs/resnet",
    num_epochs=2,
    per_device_train_batch_size=32,
    learning_rate=1e-3,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    overwrite_output_dir=True,
)
trainer = SignalTrainer(
    model=create("resnet1d", in_channels=1, num_classes=3, base_filters=16),
    args=args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    compute_metrics=build_compute_metrics("classification"),
    callbacks=[EarlyStoppingCallback(patience=5, metric_name="f1_macro")],
)
state = trainer.train()
print(state.best_metric, state.best_model_checkpoint)
```

## Performance switches

| Argument | Effect |
|---|---|
| `mixed_precision="bf16"` / `"fp16"` | autocast with Accelerate (fp16 uses loss scaling) |
| `torch_compile=True` | `torch.compile` the model (`torch_compile_mode="max-autotune"` for more) |
| `gradient_accumulation_steps` | larger effective batch at the same memory |
| `tf32`, `cudnn_benchmark` | TF32 matmuls and cuDNN autotuning (on by default on CUDA) |
| `dataloader_num_workers`, `dataloader_pin_memory` | input pipeline throughput |

On CUDA, AdamW uses the fused kernel. Weight decay is not applied to biases,
norm parameters or position embeddings.

## Checkpoints and resuming

Each checkpoint stores the model, optimizer, scheduler, RNG states, trainer
state and the preprocessor. To resume, pass a checkpoint path, or `True`
for the latest checkpoint in `output_dir`:

```py
trainer.train(resume_from_checkpoint=True)
```

`save_total_limit` rotates old checkpoints but never deletes the best one.

## Callbacks

Subclass [`TrainerCallback`][signalkit.training.callbacks.TrainerCallback]
and override any hook: `on_train_begin`, `on_epoch_begin`, `on_step_end`,
`on_before_optimizer_step`, `on_evaluate`, `on_save`, `on_train_end`, and
others. Hooks receive `args` and `state`, the shared `control` object, and
event-specific keyword arguments. Setting `control.should_training_stop`
ends training.

```python
from signalkit.training import TrainerCallback

class StopAtLoss(TrainerCallback):
    def __init__(self, threshold):
        self.threshold = threshold

    def on_evaluate(self, args, state, control=None, metrics=None, **kwargs):
        if metrics and metrics["eval_loss"] < self.threshold:
            control.should_training_stop = True
```

Built-in callbacks: `EarlyStoppingCallback`, `PrintMetricsCallback`,
`MetricLoggingCallback` (JSON lines) and `GradientMonitorCallback` (gradient
norms and non-finite gradients).

## Other tasks

The trainer handles every task. Use the dataset keys that match the model
contract (`past`/`future`, `mixture`/`sources`, `noisy`/`clean`):

```python
import torch
from signalkit.data import WindowedForecastingDataset
from signalkit.evaluation import build_compute_metrics
from signalkit.models import create
from signalkit.training import SignalTrainer, TrainingArguments

series = torch.sin(torch.linspace(0, 60, 2000)).repeat(2, 1)
ds = WindowedForecastingDataset(series, context_length=96, prediction_length=24, stride=8)
trainer = SignalTrainer(
    model=create("tcn_forecaster", in_channels=2, context_length=96, prediction_length=24,
                 hidden_channels=[16, 16]),
    args=TrainingArguments(output_dir="./runs/fc", num_epochs=1, metric_for_best_model="mse",
                           overwrite_output_dir=True),
    train_dataset=ds,
    eval_dataset=ds,
    compute_metrics=build_compute_metrics("forecasting"),
)
trainer.train()
```

`TrainingArguments` validates its values when constructed and serializes to
`training_args.json`. The Hub token is never written out.
