# Foundation models & recurrent layers

UniSignal includes a pretrainable, TiRex-style forecasting foundation model
and the recurrent layers it is built from:

| Piece | Where | What it gives you |
|---|---|---|
| Recurrent mixers | `unisignal.nn.recurrent` | sLSTM, mLSTM, minGRU, RG-LRU, Mamba-2 with exact streaming |
| Scan kernels | `unisignal.nn.scan` | parallel linear scan, chunked gated linear attention |
| `PatchRecurrentForecaster` | `unisignal.models` | zero-shot quantile forecasting, NaN-aware, any channel count |
| `RecurrentClassifier` | `unisignal.models` | classify live signals chunk by chunk |
| Zero-shot API, LoRA, checkpoints, synthetic data | `unisignal.foundation` | `forecast()`, `apply_lora`, `load_pretrained`, `SyntheticForecastingDataset` |

The [foundation-model notebook](../examples/notebooks/07_foundation_models.ipynb)
pretrains a model, evaluates it zero-shot on unseen signal families, adapts
it with LoRA, and streams a classifier.

## Recurrent mixers

Every mixer maps `(B, T, D) -> (B, T, D)` and returns its state. You can
process a sequence whole, in pieces, or one step at a time, and the results
are identical:

```python
import torch
from unisignal.nn.recurrent import make_mixer

mixer = make_mixer("rglru", 32).eval()
x = torch.randn(2, 100, 32)

y, state = mixer(x)                          # whole sequence
y1, s = mixer(x[:, :60])                     # ...or in pieces
y2, s = mixer(x[:, 60:], s)
assert torch.allclose(torch.cat([y1, y2], 1), y, atol=1e-5)

y_t, s = mixer.step(torch.randn(2, 32), s)   # one sample at a time
```

| Mixer | Recurrence | Training form | Notes |
|---|---|---|---|
| `slstm` | xLSTM scalar memory, exponential gating, block-diagonal recurrent weights | fused Triton kernel on GPU, loop elsewhere | Can track state, which linear recurrences cannot. TiRex is built from these. |
| `mlstm` | xLSTM matrix memory | stabilised parallel form, chunked | Fast. Up-projection block with conv and output gate. |
| `mingru` | `h = (1 - z) h + z h~`, gates from the input only | scan (Triton on GPU) | Smallest and fastest. |
| `rglru` | Hawk/Griffin real-gated LRU with conv and GELU gate | scan (Triton on GPU) | Strong default for raw signals. |
| `mamba2` | selective SSM with scalar decay per head (SSD) | chunked matmuls | Large state (`d_state × head_dim` per head). |

`RecurrentBlock` adds a pre-norm residual and a SwiGLU FFN around a mixer.
`RecurrentStack` stacks blocks; pass a list such as
`["mlstm"] * 3 + ["slstm"]` to build hybrids. `detach_state` cuts the graph
for truncated backpropagation through time.

The kernels in `unisignal.nn.scan` only multiply decays and add, or exponentiate
differences of cumulative log-decays that are always ≤ 0. They therefore
neither overflow nor divide by vanishing products, however long the
sequence.

### Fused GPU kernels

On CUDA, two Triton kernels (`unisignal.kernels`) replace the PyTorch code
paths automatically:

* **sLSTM.** The whole recurrence runs in one persistent kernel per
  (batch block, head). The recurrent matrices stay in registers, and the
  backward kernel walks time in reverse.
* **Linear scan** (minGRU, RG-LRU). The kernel is sequential in time and
  parallel over channels, and its backward is a reverse scan.

Both accumulate in fp32 and match the PyTorch paths to float tolerance; the
GPU parity tests check this. The sLSTM kernel supports head sizes 16, 32 and
64, and other sizes fall back to the loop. Measured on an RTX 2050:

| Workload | PyTorch | Triton |
|---|---|---|
| sLSTM forecaster training step (B=128, context 512, bf16) | 212 ms | 46 ms |
| sLSTM fwd+bwd, T=1024, D=128 | 2376 ms | 41 ms |
| minGRU fwd+bwd, T=1024 | 28 ms | 3.9 ms |
| RG-LRU fwd+bwd, T=1024 | 35 ms | 11 ms |

Set `UNISIGNAL_DISABLE_TRITON=1` or call
`unisignal.kernels.set_triton_enabled(False)` to force the PyTorch paths.

## PatchRecurrentForecaster

The design follows TiRex (Auer et al., 2025):

* **Channel independent.** Each channel is a univariate series, so one
  pretrained model fits any number of channels.
* **NaN-aware.** Patches are embedded together with their missing-value
  mask. Gaps, short histories (left-padded with NaN) and masked patches all
  look the same to the model.
* **Recurrent backbone.** sLSTM by default; any mixer or hybrid can be used.
* **Quantile head.** It predicts 9 quantiles of the next patch and is trained
  with the pinball loss.
* **Contiguous patch masking.** During training, random spans of input
  patches are blanked. At inference, masked placeholders are appended after
  the context, and the whole horizon comes out of **one forward pass**, with
  no autoregressive error build-up. Set `inference="autoregressive"` to feed
  the median back instead; the recurrent state is reused, so each extra patch
  costs a single step.

```python
import torch
from unisignal.models import PatchRecurrentForecaster, PatchRecurrentForecasterConfig

config = PatchRecurrentForecasterConfig(
    context_length=128, prediction_length=32, patch_size=16, d_model=32, n_layers=2
)
model = PatchRecurrentForecaster(config).eval()

# Trainer contract: past (B, C, T) -> median (B, C, H) and quantiles (B, C, H, Q)
out = model(torch.randn(4, 3, 128))
print(out["predictions"].shape, out["quantiles"].shape)

# Zero-shot API: raw series, ragged lengths, NaN gaps, any horizon
series = [torch.randn(50), torch.randn(400), torch.randn(128)]
series[2][40:60] = float("nan")
fc = model.forecast(series, horizon=80, quantile_levels=[0.1, 0.5, 0.9])
print(fc.quantiles.shape)   # (3, 80, 3)
print(fc.median.shape)      # (3, 80)
```

`forecast()` accepts `(T,)`, `(B, T)`, `(B, C, T)` or a list of 1-D series:

* Longer contexts keep their last `context_length` values.
* Shorter ones are padded with NaN.
* Horizons longer than `prediction_length` are rolled out automatically.

`embed()` returns per-patch hidden states for downstream tasks.

With `SignalTrainer`, the forecast quantiles are gathered into
`PredictionOutput.scores`, and the probabilistic metrics `wql`, `crps` and
`coverage` are computed automatically. See [Evaluation](evaluation.md).

## Pretraining on synthetic data

`SyntheticForecastingDataset` produces a fresh, reproducible series for each
index. It draws from three generator families:

* Gaussian-process samples from random kernel compositions (KernelSynth).
* Structural trend, seasonality and AR series.
* Signal-like chirps, AM/FM tones, bursts and square waves.

On top of that it adds TSMixup blends, random scales over five orders of
magnitude, NaN gaps, and truncated contexts.

```python
from unisignal.foundation import SyntheticForecastingDataset

ds = SyntheticForecastingDataset(num_samples=10_000, context_length=512, prediction_length=64)
item = ds[0]
print(item["past"].shape, item["future"].shape)  # (1, 512) (1, 64)
```

Gaussian-process draws are the expensive part, since each needs a Cholesky
factorisation. The dataset therefore builds a bank of `kernel_bank_size`
series once, batched and on the GPU when one is available. GP items are drawn
from the bank with a random sign and time reversal; Chronos similarly
pretrains on a fixed KernelSynth set. Data loading then takes about 10 ms per
batch of 128 and stays well below a training step. Pass
`kernel_bank_size=None` to draw a fresh GP for every item instead.

`examples/pretrain_forecaster.py` wraps the whole loop. It reports
zero-shot WQL on held-out series next to the naive forecast:

```bash
python examples/pretrain_forecaster.py --steps 6000 --output-dir checkpoints/prf-tiny
```

## Adapting a pretrained model

```python
import torch
from unisignal.foundation import apply_lora, count_parameters, merge_lora
from unisignal.models import PatchRecurrentForecaster, PatchRecurrentForecasterConfig

model = PatchRecurrentForecaster(
    PatchRecurrentForecasterConfig(context_length=128, prediction_length=32, patch_size=16, d_model=32)
)
adapted = apply_lora(model, targets=["backbone.*"], rank=8, trainable=["head"])
print(len(adapted), "layers adapted;", count_parameters(model, trainable_only=True), "trainable")
# ... train with SignalTrainer as usual ...
model = merge_lora(model)   # plain nn.Linear again: saves and loads like the original
```

`freeze_backbone(model, ["head"])` does linear probing, and `lora_state_dict`
/ `load_lora_state_dict` save just the adapters.

## Pretrained checkpoints and licenses

`unisignal.foundation` keeps a registry of named checkpoints. Each entry
records the source (a Hub repo or local directory), a pinned revision, the
license, and optional SHA-256 checksums. If a license is not on the
permissive list, `load_pretrained` refuses to load the checkpoint until you
accept it explicitly:

```py
from unisignal.foundation import PretrainedSpec, accept_license, load_pretrained, register_pretrained

register_pretrained(PretrainedSpec(
    name="my-forecaster",
    source="my-org/patch-recurrent-small",   # or a local directory
    revision="<commit sha>",
    license="cc-by-nc-4.0",
    sha256={"model.safetensors": "<digest>"},
))
accept_license("my-forecaster")              # or UNISIGNAL_ACCEPT_LICENSES=my-forecaster
model = load_pretrained("my-forecaster")
```

!!! note "Relation to TiRex"
    `PatchRecurrentForecaster` is an independent implementation of the ideas
    in TiRex. It cannot load the published TiRex weights, which use a
    different module layout. TiRex v1 weights are also under the NX-AI
    community license; check it before use.

## Streaming classification

`RecurrentClassifier` frames a raw signal into tokens and runs a recurrent
stack. `stream()` takes chunks of any size, buffers partial frames, and
carries the state and the running pool. The logits are identical to a single
pass over everything received so far:

```python
import torch
from unisignal.models import RecurrentClassifier, RecurrentClassifierConfig

clf = RecurrentClassifier(
    RecurrentClassifierConfig(in_channels=2, num_classes=4, frame_size=16, d_model=32)
).eval()
signal = torch.randn(1, 2, 640)

state = None
for start in range(0, 640, 100):             # chunks need not align with frames
    logits, state = clf.stream(signal[..., start : start + 100], state)
assert torch.allclose(logits, clf(signal)["logits"], atol=1e-5)
```
