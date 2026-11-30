# Inference

[`unisignal.pipeline`][unisignal.inference.pipeline] wraps a model and its
preprocessing into one callable. It accepts:

- a directory written by `save_pretrained` or `SignalTrainer.save_model`
- a Hub repo id
- a model instance

```python
import torch
import unisignal
from unisignal.models import create
from unisignal.transforms import Normalize

model = create("resnet1d", in_channels=1, num_classes=3, base_filters=8,
               label_names=["normal", "afib", "other"])
pipe = unisignal.pipeline(model, preprocessor=Normalize("zscore"), device="cpu")

print(pipe(torch.randn(1, 500)))                        # one input -> one result
results = pipe([torch.randn(1, 500), torch.randn(400)], top_k=1)   # list -> list
```

## Inputs

| Input | Handling |
|---|---|
| `torch.Tensor` / `numpy.ndarray` | `(time,)` or `(channels, time)`; IQ as `(channels, time, 2)` or complex |
| `SignalData` | metadata (such as `sample_rate`) is available to transforms |
| `str` / `Path` | audio file loaded with `load_audio`, carrying its sample rate |

Pass `sample_rate=` to the pipeline to attach a sample rate to raw tensors.

## Outputs

| Task | Result per input |
|---|---|
| classification | `[{"label", "score"}, ...]` sorted by score. Multi-label returns the labels above `threshold` unless `top_k` is given. |
| forecasting | `(channels, prediction_length)` tensor |
| separation | `(num_sources, time)` tensor, trimmed to the input length |
| denoising | enhanced tensor, trimmed to the input length |

Labels come from `config.label_names` when it is set, and are class indices
otherwise.

## Batching

Inputs are sorted by length and batched (`batch_size=32` by default).
Results always come back in input order. Models that accept an
`attention_mask` get padded mixed-length batches. For other models, a batch
only contains inputs of the same shape, so padding can never change a
prediction.

## Deployment tips

- Use `device="cuda"` and `dtype=torch.float16` for GPU serving.
- Call `model.reparameterize()` on ModernTCN models before wrapping them.
- Inference runs under `torch.inference_mode()`.
