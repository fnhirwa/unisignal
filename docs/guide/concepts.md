# Concepts

## Signals

Signals are plain tensors with time on the last axis:

| Kind | Shape | Example |
|---|---|---|
| real, multichannel | `(channels, time)` | 12-lead ECG `(12, 5000)` |
| complex baseband (IQ) | `(channels, time, 2)` | RadioML `(1, 128, 2)` |
| spectrogram | `(channels, freq, frames)` | log-mel `(1, 128, 101)` |

A batch adds a leading batch axis. When metadata matters, such as the sample
rate for a resampler or the domain, wrap the tensor in
[`SignalData`][unisignal.core.signal.SignalData]:

```python
import torch
from unisignal import SignalData, SignalMetadata
from unisignal.transforms import Resample

ecg = SignalData(torch.randn(12, 5000), metadata=SignalMetadata(sample_rate=500, domain="biomedical"))
out = Resample(100)(ecg)
print(out.tensor.shape, out.metadata.sample_rate)   # torch.Size([12, 1000]) 100
```

Transforms accept both forms. Given `SignalData`, they keep the metadata up to
date: a resample updates `sample_rate`, and `MelSpectrogram` changes the
representation.

## Tasks and the model contract

Every model subclasses one task base class in `unisignal.base`. Each base
class fixes the forward signature, so the trainer, metrics and inference
pipeline work with any model:

| Base class | Forward | Returns |
|---|---|---|
| `BaseSignalClassifier` | `(signal, labels=None, attention_mask=None)` | `{"loss", "logits"}` |
| `BaseSignalForecaster` | `(past, future=None)` | `{"loss", "predictions"}` |
| `BaseSignalSeparator` | `(mixture, sources=None)` | `{"loss", "estimates"}` |
| `BaseSignalDenoiser` | `(noisy, clean=None)` | `{"loss", "enhanced"}` |
| `BaseSignalDetector` | `(signal, targets=None)` | `{"loss", ...}` |

`loss` is `None` when no target is given. Classifiers also provide
`predict` and `predict_proba`, and handle multi-label problems when the config
has `problem_type="multi_label"`.

## Configs

Each model has a dataclass config that validates itself when constructed and
serializes to JSON. Its `model_type` field lets
[`AutoModel`][unisignal.models.auto.AutoModel] rebuild the right class:

```python
from unisignal.models import ResNet1DConfig

cfg = ResNet1DConfig(in_channels=12, num_classes=5)
print(cfg.to_dict()["model_type"])          # resnet1d
smaller = cfg.update(base_filters=32)       # returns a new, validated copy

try:
    ResNet1DConfig(num_blocks=0)
except ValueError as err:
    print(err)
```

## Tags

Models, datasets and transforms declare *tags*: small facts about what they
need or provide. A class's tags merge along its inheritance chain:

```python
from unisignal.models import ECGResNet, ECGResNetConfig

print(ECGResNet.get_class_tags()["domains"])     # ['biomedical']
model = ECGResNet(ECGResNetConfig(pooling="flatten", seq_length=4096))
print(model.get_tag("variable_length"))          # False: this instance needs fixed-length input
```

Common tags are `task`, `domains`, `input_type` (`real`/`complex`/
`spectrogram`), `variable_length`, `causal`, `multichannel` and
`sample_rate`. [`check_compatibility`][unisignal.core.tags.check_compatibility]
compares a model's tags with a dataset's and explains any mismatch:

```python
from unisignal.core.tags import check_compatibility
from unisignal.models import ComplexCNN, ResNet1D

rf_data = {"domain": "rf", "input_type": "complex"}
print(check_compatibility(ComplexCNN, rf_data))   # []
print(check_compatibility(ResNet1D, rf_data))     # explains the mismatch
```

## Registries

Models, datasets, metrics and transforms are registered by name:

```python
from unisignal.models import list_models

print(list_models(domain="audio"))
print(list_models(task="forecasting"))
```

Registration makes a component discoverable by name, lets `AutoModel` and
`create` find it, and lets serialized pipelines refer to transforms by name.
See [Extending UniSignal](extending.md) to register your own components.
