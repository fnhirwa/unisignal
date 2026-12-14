# UniSignal

A unified deep learning library for signal processing across domains: audio,
RF/communications, biomedical (ECG/EEG) and general time series.

One set of abstractions for every domain: task-oriented base classes,
a model registry with capability tags, domain-aware transforms and collation,
an Accelerate-based trainer and Hugging Face Hub integration.

**Status:** alpha (`0.1.0`). APIs may still change.

## Installation

```bash
pip install unisignal                 # core: torch, numpy, scipy, safetensors
pip install "unisignal[train,hub]"    # + accelerate (SignalTrainer), Hugging Face Hub
```

Prebuilt wheels (with the compiled MiniRocket kernel) are published for
Python 3.10–3.13 on Linux x86-64, macOS arm64 and Windows x86-64. From source:

```bash
git clone https://github.com/fnhirwa/unisignal && cd unisignal
pip install -e ".[dev]"               # everything, plus test/lint tooling
```

Optional extras:

| Extra | Contents |
|---|---|
| `train` | `accelerate` |
| `hub` | `huggingface-hub` |
| `audio` | `soundfile` (any libsndfile format; WAV works without it) |
| `rf` | `h5py` (RadioML 2018) |
| `eval` | `scikit-learn` |

If a C compiler is available, installing also builds an optional Cython/OpenMP
kernel for MiniRocket (about 40x faster than the PyTorch CPU path). Without a
compiler the build is skipped and the pure-PyTorch implementation is used.
Set `UNISIGNAL_NO_EXT=1` to skip the build on purpose.

## Quick start

```python
import unisignal
from unisignal.data import SyntheticSignalDataset
from unisignal.evaluation import build_compute_metrics
from unisignal.models import create
from unisignal.training import SignalTrainer, TrainingArguments
from unisignal.transforms import Normalize, TransformPipeline

preprocess = TransformPipeline([Normalize("zscore")])
train_ds = SyntheticSignalDataset(num_samples=512, num_classes=4, num_channels=2, transform=preprocess)
eval_ds = SyntheticSignalDataset(num_samples=128, num_classes=4, num_channels=2, seed=1, transform=preprocess)

model = create("inception_time", in_channels=2, num_classes=4)

trainer = SignalTrainer(
    model=model,
    args=TrainingArguments(output_dir="./results", num_epochs=5, metric_for_best_model="f1_macro"),
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    compute_metrics=build_compute_metrics("classification"),
    preprocessor=preprocess,          # saved next to the weights
)
trainer.train()
final_dir = trainer.save_model()      # config.json + model.safetensors + preprocessor.json

pipe = unisignal.pipeline(str(final_dir))   # also accepts a Hub repo id
signal = eval_ds[0]["signal"]               # (channels, time) tensor, array or file path
pipe(signal, top_k=3)                       # -> [{"label": ..., "score": ...}, ...]
```

[`examples/train_classifier.py`](https://github.com/fnhirwa/unisignal/blob/main/examples/train_classifier.py) runs this whole
flow in about a minute on CPU.

## Documentation and examples

The full documentation, including the user guide, API reference and rendered
notebooks, is at **https://fnhirwa.github.io/unisignal/**.

[`examples/notebooks/`](https://github.com/fnhirwa/unisignal/tree/main/examples/notebooks) has end-to-end notebooks:
quickstart classification, RF modulation recognition, ECG preprocessing with
multi-label classification, forecasting with ModernTCN and PatchTST,
Conv-TasNet source separation, MiniRocket, and recurrent foundation models
(synthetic pretraining, zero-shot quantile forecasts, LoRA, streaming).

## Models

All models are registered. `unisignal.models.list_models(domain="biomedical")`
filters them, `create(name, **config)` builds one, and
`AutoModel.from_pretrained(path_or_repo)` reloads any saved model.

| Name | Model | Domains | Task | Paper |
|---|---|---|---|---|
| `inception_time`, `inception_time_ensemble` | InceptionTime | all | classification | Fawaz et al. 2020 |
| `resnet1d` | ResNet1D | all | classification | Wang et al. 2017 |
| `patch_tst`, `patch_tst_forecaster` | PatchTST | all | classification, forecasting | Nie et al. 2023 |
| `tcn`, `tcn_forecaster` | TCN | all | classification, forecasting | Bai et al. 2018 |
| `modern_tcn`, `modern_tcn_forecaster` | ModernTCN | all | classification, forecasting | Luo & Wang 2024 |
| `minirocket` | MiniRocket + ridge | all | classification | Dempster et al. 2021 |
| `patch_recurrent_forecaster` | TiRex-style patch xLSTM, quantile forecasts, zero-shot `forecast()` | all | forecasting (probabilistic) | Auer et al. 2025 |
| `recurrent_classifier` | Framed recurrent classifier (RG-LRU, sLSTM, mLSTM, minGRU, Mamba-2) with streaming | all | classification | De et al. 2024 |
| `ast` | Audio Spectrogram Transformer | audio | classification | Gong et al. 2021 |
| `ecapa_tdnn` | ECAPA-TDNN (AAM-softmax) | audio | classification / speaker embedding | Desplanques et al. 2020 |
| `conv_tasnet` | Conv-TasNet | audio, rf, biomedical | separation | Luo & Mesgarani 2019 |
| `complex_cnn` | Complex-valued CNN | rf | classification | Trabelsi et al. 2018 |
| `ecg_resnet` | ECG-ResNet | biomedical | classification (multi-label) | Ribeiro et al. 2020 |
| `eeg_conformer` | EEG-Conformer | biomedical | classification | Song et al. 2022 |
| `medformer` | Medformer | biomedical | classification | Wang et al. 2024 |

Each model implements a task contract:

| Task | Forward | Output |
|---|---|---|
| classification | `model(signal, labels=None, attention_mask=None)` | `{"loss", "logits"}` |
| forecasting | `model(past, future=None)` | `{"loss", "predictions"}` (+ `"quantiles"` for probabilistic forecasters) |
| separation | `model(mixture, sources=None)` | `{"loss", "estimates"}` (PIT SI-SNR) |
| denoising | `model(noisy, clean=None)` | `{"loss", "enhanced"}` |
| detection | `model(signal, targets=None)` | `{"loss", ...}` |

Models also declare capability tags (`variable_length`, `causal`,
`input_type`, `sample_rate`, ...), which the library uses to check that a
dataset, its transforms and a model are compatible.

## Foundation models and recurrent layers

`unisignal.nn.recurrent` provides sLSTM, mLSTM, minGRU, RG-LRU and Mamba-2
mixers with exact streaming state. `PatchRecurrentForecaster` builds on them
as a TiRex-style forecaster that can be pretrained on the bundled synthetic
data (`examples/pretrain_forecaster.py`) and then used zero-shot:

```py
fc = model.forecast([series_a, series_b], horizon=96)   # ragged, NaN-aware
fc.quantiles      # (2, 96, 9); fc.median -> (2, 96)
```

`unisignal.foundation` adds LoRA (`apply_lora` / `merge_lora`) and a
license-gated checkpoint registry. See the
[guide](https://fnhirwa.github.io/unisignal/guide/foundation/).

## Data

* **Datasets:** UCR/UEA (`.ts` and `.tsv`), ESC-50, Speech Commands, PTB-XL
  (multi-label superdiagnostic/diagnostic/form/rhythm), RadioML 2016/2018,
  plus synthetic classification, modulation and windowed forecasting datasets.
  Downloads are atomic and checksummed, and archive extraction is protected
  against path traversal.
* **I/O:** WAV/libsndfile audio, and WFDB read/write (formats 16/80/212).
* **Collation:** `SignalCollator` pads variable-length batches and emits an
  `attention_mask`, which mask-aware models use for pooling and attention.

## Transforms

Transforms accept `(..., T)` tensors or `SignalData` (which carries sample
rate and domain metadata), run on CPU or GPU, and cache their constant
tensors (filterbanks, windows, resampling kernels).

* **Common:** `Normalize`, `PadOrTrim`, `RandomCrop`, `Resample` (polyphase sinc),
  `Spectrogram`, `TimeMask`, `RandomGain`, `AddGaussianNoise`, ...
* **Audio:** `MelSpectrogram`, `MFCC`, `FrequencyMask` (SpecAugment),
  `TimeStretch`, `PitchShift`, `SpeedPerturb`
* **RF:** `IQNormalize`, `AWGN`, `AddChannelImpairment` (phase/frequency
  offset, fading), `ComplexToReal`, `RealToComplex`
* **Biomedical:** zero-phase `BandpassFilter`, `HighpassFilter`, `LowpassFilter`, `NotchFilter`
  (scipy `sosfiltfilt` on CPU, FFT on GPU), `BaselineWanderRemoval`,
  `ReferenceElectrode`

A `TransformPipeline` serializes to `preprocessor.json`, so the inference
pipeline replays exactly the preprocessing used in training.

## Training

`SignalTrainer` is task-agnostic and built on Accelerate. It supports:

* mixed precision (fp16/bf16) and gradient accumulation
* fused AdamW on CUDA, and optional `torch.compile`
* cosine/linear/step schedules with warmup
* resuming from a checkpoint, with checkpoint rotation and best-model restore
* callbacks such as early stopping, gradient monitoring and JSONL metric logs
* `push_to_hub` with a generated model card

## Evaluation

Metrics cover classification, multi-label, regression/forecasting,
separation and detection. Examples: accuracy, top-k, F1 (macro/weighted),
balanced accuracy, AUROC, AP, Hamming loss, MSE/MAE/sMAPE/MASE, WQL/CRPS/coverage,
SI-SNR(i)/SDR/SNR, optional PESQ/STOI, and 1D mAP. Classification metrics are
tested for parity with scikit-learn.
`build_compute_metrics(task)` returns a ready-to-use `compute_metrics` function.

## Development

```bash
pip install -e ".[dev,docs]"
python setup.py build_ext --inplace    # optional Cython kernels
pytest                                 # unit, end-to-end, docs and notebook tests
mkdocs serve                           # docs preview
ruff check unisignal tests && ruff format --check unisignal tests
```

CI ([.github/workflows/ci.yml](https://github.com/fnhirwa/unisignal/blob/main/.github/workflows/ci.yml)) runs:

* lint
* tests on Python 3.10–3.12 (Linux), plus macOS and Windows
* a job without the compiled extensions
* a minimal-dependency install

Wheels are built with cibuildwheel on tags. The docs are deployed to GitHub Pages from `main`.

See [DESIGN.md](https://github.com/fnhirwa/unisignal/blob/main/DESIGN.md) for the architecture and roadmap.

## License

Apache 2.0
