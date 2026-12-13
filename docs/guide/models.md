# Models

```python
from unisignal.models import list_models

print(list_models())
```

## General (any domain)

| Name | Notes |
|---|---|
| `inception_time` / `inception_time_ensemble` | Strong baseline for UCR/UEA. The ensemble averages member probabilities. |
| `resnet1d` | Simple and fast residual CNN. |
| `patch_tst` / `patch_tst_forecaster` | Patch transformer. Channels are processed independently; RevIN is used for forecasting. |
| `tcn` / `tcn_forecaster` | Dilated causal convolutions, suitable for streaming. |
| `modern_tcn` / `modern_tcn_forecaster` | Large-kernel depthwise convs plus grouped ConvFFNs. Call `reparameterize()` before deployment. |
| `minirocket` | Random-convolution features with a closed-form ridge head. Trains in seconds. |
| `patch_recurrent_forecaster` | TiRex-style pretrainable quantile forecaster (sLSTM by default). NaN-aware, zero-shot `forecast()`. See [Foundation models](foundation.md). |
| `recurrent_classifier` | Framed recurrent classifier (RG-LRU by default) with exact chunked `stream()`. |

## Audio

| Name | Input | Notes |
|---|---|---|
| `ast` | 16 kHz waveform or log-mel | ViT over spectrogram patches. Position embeddings resize to any clip length. |
| `ecapa_tdnn` | 16 kHz waveform or fbank | Speaker classification with AAM-softmax. `embed()` returns speaker embeddings. |
| `conv_tasnet` | waveform | Separation trained with permutation-invariant SI-SNR. `causal=True` with `norm="cLN"` for streaming. |

## RF

| Name | Input | Notes |
|---|---|---|
| `complex_cnn` | IQ: complex `(B, C, T)`, interleaved `(B, C, T, 2)` or stacked `(B, 2C, T)` | Each complex conv runs as one real conv. |

## Biomedical

| Name | Notes |
|---|---|
| `ecg_resnet` | Ribeiro et al. 12-lead ECG network. Multi-label by default. |
| `eeg_conformer` | Conv front end plus transformer, for motor imagery and ERP decoding. |
| `medformer` | Cross-channel, multi-granularity patching with router attention. |

## Creating and inspecting models

```python
import torch
from unisignal.models import create

model = create("ecg_resnet", num_classes=5, filters=[32, 32, 64, 64], stem_filters=16)
x = torch.randn(4, 12, 1000)
out = model(x)
print(out["logits"].shape, model.is_multi_label)

probs = model.predict_proba(x)     # sigmoid, because ECG-ResNet is multi-label
preds = model.predict(x)           # multi-hot, threshold 0.5
```

## Variable-length input

Models tagged `variable_length=True` accept any length. Models whose
`_forward_features` takes an `attention_mask` also ignore padded positions
when pooling. [`SignalCollator`][unisignal.data.collators.SignalCollator]
produces that mask, and the trainer and inference pipeline pass it through
automatically.

```python
import torch
from unisignal.models import create

model = create("resnet1d", in_channels=1, num_classes=3, base_filters=8).eval()
batch = torch.zeros(2, 1, 300)
batch[0, :, :300] = torch.randn(1, 300)
batch[1, :, :200] = torch.randn(1, 200)
mask = torch.arange(300) < torch.tensor([[300], [200]])
logits = model(batch, attention_mask=mask)["logits"]
```

## MiniRocket

MiniRocket is not trained by gradient descent. It fits random-convolution
biases on the training data, then fits a ridge classifier in closed form:

```python
import torch
from unisignal.models import MiniRocketClassifier, MiniRocketConfig

x, y = torch.randn(64, 1, 200), torch.randint(0, 2, (64,))
model = MiniRocketClassifier(MiniRocketConfig(in_channels=1, num_classes=2, seq_length=200, num_features=2000))
model.fit_transform_parameters(x)
model.fit_ridge(x, y)
print(model.predict(x[:4]))
```

On CPU the compiled kernel computes features with OpenMP; on GPU a
grouped-convolution implementation is used.
