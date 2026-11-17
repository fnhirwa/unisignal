# Quickstart

This page trains a classifier on synthetic data, evaluates it, saves it and
serves it. It runs in under a minute on a CPU.

## 1. Data and preprocessing

```python
from signalkit.data import SyntheticSignalDataset
from signalkit.transforms import AddGaussianNoise, Normalize, TransformPipeline

preprocess = TransformPipeline([Normalize("zscore")])
augment = TransformPipeline([AddGaussianNoise(snr_range=(10.0, 30.0), p=0.5), Normalize("zscore")])

common = dict(num_classes=4, num_channels=2, length=256, noise_std=0.5)
train_ds = SyntheticSignalDataset(num_samples=256, seed=0, transform=augment, **common)
eval_ds = SyntheticSignalDataset(num_samples=64, seed=1, transform=preprocess, **common)

sample = train_ds[0]
print(sample["signal"].shape, sample["labels"])   # torch.Size([2, 256]) 0
```

Datasets return dicts with a `signal` tensor of shape `(channels, time)` and a
target (`labels` for classification).

## 2. Model

```python
from signalkit.models import create

model = create(
    "inception_time",
    in_channels=2,
    num_classes=4,
    depth=3,
    num_filters=16,
    label_names=["slow", "medium", "fast", "faster"],
)
print(f"{model.num_parameters():,} parameters")
```

`create` builds any registered model from its config fields. You can also
construct one directly with `InceptionTime(InceptionTimeConfig(...))`.

## 3. Training

```python
from signalkit.evaluation import build_compute_metrics
from signalkit.training import SignalTrainer, TrainingArguments

args = TrainingArguments(
    output_dir="./results",
    num_epochs=2,
    per_device_train_batch_size=32,
    learning_rate=3e-3,
    metric_for_best_model="f1_macro",
    overwrite_output_dir=True,
)
trainer = SignalTrainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    compute_metrics=build_compute_metrics("classification"),
    preprocessor=preprocess,
)
trainer.train()
print(trainer.evaluate())
```

When training ends, the best checkpoint by `metric_for_best_model` is
restored.

## 4. Save and serve

```python
import signalkit

final_dir = trainer.save_model()       # config.json, model.safetensors, preprocessor.json
pipe = signalkit.pipeline(str(final_dir), device="cpu")

raw = SyntheticSignalDataset(num_samples=1, seed=7, **common)[0]["signal"]
print(pipe(raw, top_k=2))
```

The pipeline replays the saved `preprocessor.json`, so it takes raw signals.

## Next steps

- [Models](../guide/models.md): what is available and what each model expects.
- [Data](../guide/data.md): real datasets, collation and variable-length batching.
- [Training](../guide/training.md): mixed precision, resuming, callbacks.
