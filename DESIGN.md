# UniSignal: A Unified Deep Learning Library for Signal Processing

**Version:** 0.1.0-alpha
**Status:** Design Document
**Date:** June 2026

## 1. Motivation

Deep learning for signal processing is fragmented. Audio researchers use SpeechBrain, RF engineers use TorchSig, biomedical researchers use torch_ecg, and general time-series practitioners use tsai. Each library reinvents dataloading, training loops, and model interfaces. There is no unified framework analogous to Hugging Face Transformers (NLP/vision) or sktime (classical time series) that lets researchers:

1. Swap models across domains with a consistent API
2. Add new models from literature with minimal boilerplate
3. Share pretrained weights via a model hub
4. Run training with modern distributed/mixed-precision support out of the box

UniSignal fills this gap. It provides a task-oriented abstraction layer over PyTorch, with domain-specific signal representations, a registry system for models and datasets, and an Accelerate-based trainer.

## 2. Design Principles

- **Minimal model contract.** A new model is an `nn.Module` whose `forward` returns `{"loss": ..., "logits": ...}`. No framework-specific base class required, though convenience base classes are provided.
- **Domain-aware, not domain-locked.** Signal representations carry metadata (sample rate, channel layout, complex vs. real). Domain modules provide transforms and loaders. But a model registered for one domain can be tested on another if the tensor shapes are compatible.
- **Accelerate-native.** Training uses HF Accelerate. No Lightning dependency. Integration with HF Hub, PEFT, DeepSpeed/FSDP is automatic.
- **Registry-driven extensibility.** Models, datasets, transforms, and metrics are registered via decorators. New papers are integrated by implementing a base class and calling `@register_model(...)`.
- **sktime-inspired tag system.** Each model declares capabilities via tags: supported tasks, input types (real, complex, multichannel), required transforms, GPU requirements. This enables automated compatibility checking.

## 3. Architecture Overview

```
unisignal/
    core/
        signal.py             # SignalData, SignalMetadata
        registry.py           # Global model/dataset/transform/metric registry
        config.py             # BaseConfig dataclass
        tags.py               # Tag system for capability declaration
    transforms/
        common.py             # Shared: windowing, FFT, normalize, resample
        audio.py              # Mel spectrogram, MFCC, augmentations
        rf.py                 # IQ normalization, channel impairments
        biomed.py             # Bandpass, R-peak alignment, montage re-ref
        pipeline.py           # Composable TransformPipeline
    data/
        signal_dataset.py     # BaseSignalDataset (wraps torch Dataset)
        collators.py          # Domain-aware batch collation
        audio/                # ESC-50, AudioSet, LibriSpeech loaders
        rf/                   # Sig53, WidebandSig53, DeepSig loaders
        biomed/               # PhysioNet (PTB-XL, MIMIC), Chapman loaders
        timeseries/           # UCR/UEA archive loaders
    base/
        classification.py     # BaseSignalClassifier
        detection.py          # BaseSignalDetector
        separation.py         # BaseSignalSeparator
        denoising.py          # BaseSignalDenoiser
        forecasting.py        # BaseSignalForecaster
    models/
        general/              # Domain-agnostic 1D architectures
            inception_time.py
            resnet1d.py
            patch_tst.py
            tcn.py
            modern_tcn.py
            rocket.py
        audio/
            ast.py            # Audio Spectrogram Transformer
            conv_tasnet.py    # Source separation
            ecapa_tdnn.py     # Speaker verification
        rf/
            complex_cnn.py    # Complex-valued CNN for modulation recognition
            rf_transformer.py # Transformer for wideband detection
        biomed/
            ecg_resnet.py     # PTB-XL baseline ResNet
            eeg_conformer.py  # EEG Conformer (BCI)
    training/
        trainer.py            # SignalTrainer (Accelerate-based)
        callbacks.py          # EarlyStopping, Checkpointing, MetricLogging
        args.py               # TrainingArguments dataclass
    evaluation/
        metrics.py            # Metric registry + domain-specific metrics
    hub/
        hub_mixin.py          # push_to_hub / from_pretrained
        model_card.py         # Auto-generate model cards
```

## 4. Signal Representation Layer

The fundamental design challenge: signals across domains differ in representation (real vs. complex, single vs. multichannel, with domain-specific metadata). UniSignal addresses this with `SignalData`, a thin wrapper that carries the tensor plus metadata.

```python
@dataclass
class SignalMetadata:
    sample_rate: Optional[float] = None          # Hz
    num_channels: int = 1
    is_complex: bool = False                     # True for IQ data
    duration_seconds: Optional[float] = None
    domain: Optional[str] = None                 # "audio", "rf", "biomedical", "general"
    channel_names: Optional[List[str]] = None    # e.g., ["I", "Q"] or EEG electrode names
    center_frequency: Optional[float] = None     # RF-specific, Hz
    bandwidth: Optional[float] = None            # RF-specific, Hz
    extra: Dict[str, Any] = field(default_factory=dict)

class SignalData:
    tensor: torch.Tensor           # (channels, time) or (channels, time, 2) for complex
    metadata: SignalMetadata
    label: Optional[Any] = None    # Classification label, bounding boxes, etc.
```

Design decisions:
- Complex signals use interleaved `float32[..., 2]` representation (matches TVM Relax convention and avoids PyTorch complex tensor limitations in older ops).
- Metadata is optional. A plain tensor works. Metadata enables automatic transform selection and compatibility checking.
- `SignalData` is not required as model input. Models receive plain tensors. `SignalData` is a dataset/pipeline construct.

## 5. Task-Oriented Base Classes

Each task defines a contract: what `forward` expects and returns. Models subclass these for convenience but can also be raw `nn.Module`s that follow the same return signature.

### 5.1 BaseSignalClassifier

```python
class BaseSignalClassifier(nn.Module):
    """Base class for signal classification models."""

    # --- Tag declarations (sktime-style) ---
    _tags = {
        "task": "classification",
        "input_type": "real",           # "real", "complex", "spectrogram"
        "domains": ["general"],         # compatible domains
        "multichannel": True,           # accepts multi-channel input
        "variable_length": False,       # handles variable-length sequences
    }

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_classes = config.num_classes

    def forward(self, signal, labels=None):
        """
        Args:
            signal: (batch, channels, time) or (batch, channels, time, 2) for complex
            labels: (batch,) integer class labels, optional

        Returns:
            dict with keys:
                "loss": scalar loss if labels provided, else None
                "logits": (batch, num_classes) raw predictions
        """
        raise NotImplementedError

    def predict(self, signal):
        """Convenience: returns class predictions."""
        with torch.no_grad():
            logits = self.forward(signal)["logits"]
            return logits.argmax(dim=-1)
```

### 5.2 BaseSignalDetector

For detecting signals within a wideband capture (RF), voice activity detection (audio), or QRS complex detection (ECG).

```python
class BaseSignalDetector(nn.Module):
    _tags = {"task": "detection"}

    def forward(self, signal, targets=None):
        """
        Returns:
            dict with keys:
                "loss": scalar if targets provided
                "detections": list of dicts per batch item, each with
                    "boxes": (N, 2) start/end indices or (N, 4) time-freq boxes
                    "scores": (N,) confidence scores
                    "labels": (N,) class labels
        """
        raise NotImplementedError
```

### 5.3 BaseSignalSeparator

```python
class BaseSignalSeparator(nn.Module):
    _tags = {"task": "separation"}

    def forward(self, mixture, sources=None):
        """
        Args:
            mixture: (batch, channels, time) mixed signal
            sources: (batch, num_sources, channels, time) ground truth, optional

        Returns:
            dict with keys:
                "loss": scalar if sources provided (SI-SNR or similar)
                "estimates": (batch, num_sources, channels, time)
        """
        raise NotImplementedError
```

### 5.4 BaseSignalDenoiser

```python
class BaseSignalDenoiser(nn.Module):
    _tags = {"task": "denoising"}

    def forward(self, noisy, clean=None):
        """
        Returns:
            dict with keys:
                "loss": scalar if clean provided
                "enhanced": (batch, channels, time) denoised signal
        """
        raise NotImplementedError
```

### 5.5 BaseSignalForecaster

```python
class BaseSignalForecaster(nn.Module):
    _tags = {"task": "forecasting"}

    def forward(self, past, future=None):
        """
        Args:
            past: (batch, channels, context_length)
            future: (batch, channels, prediction_length) ground truth, optional

        Returns:
            dict with keys:
                "loss": scalar if future provided
                "predictions": (batch, channels, prediction_length)
        """
        raise NotImplementedError
```

## 6. Initial Model Selection

Models are chosen based on three criteria: (a) strong empirical results in recent literature, (b) architectural diversity (CNN, Transformer, hybrid), (c) cross-domain applicability.

### 6.1 General / Domain-Agnostic (Priority: implement first)

| Model | Architecture | Paper | Task | Why |
|-------|-------------|-------|------|-----|
| InceptionTime | CNN ensemble | Fawaz et al. 2020 | Classification | SOTA on UCR archive, strong baseline across all 1D domains |
| ResNet1D | Residual CNN | Wang et al. 2017 | Classification | Simple, reliable, fast to train |
| PatchTST | Patch Transformer | Nie et al. 2023 (ICLR) | Classification + Forecasting | Best balance of accuracy, robustness, and efficiency across domains |
| TCN | Dilated causal conv | Bai et al. 2018 | All tasks | Causal architecture, good for streaming |
| ModernTCN | Updated TCN | Luo & Wang 2024 | Classification + Forecasting | Recent improvement over classical TCN |
| ROCKET/MiniRocket | Random convolution | Dempster et al. 2020/2021 | Classification | Near-SOTA with trivial training time |

### 6.2 Audio-Specific

| Model | Architecture | Paper | Task | Why |
|-------|-------------|-------|------|-----|
| AST | Vision Transformer on spectrograms | Gong et al. 2021 | Classification | SOTA audio event classification |
| Conv-TasNet | Encoder-separator-decoder | Luo & Mesgarani 2019 | Separation | Foundational source separation model |
| ECAPA-TDNN | 1D-CNN + attention | Desplanques et al. 2020 | Classification (speaker) | SOTA speaker verification |

### 6.3 RF / Communications

| Model | Architecture | Paper | Task | Why |
|-------|-------------|-------|------|-----|
| ComplexCNN | Complex-valued CNN | TorchSig / Sig53 baseline | Classification | Operates natively on IQ data |
| RF-Transformer | Transformer for wideband | TorchSig WBSig53 | Detection | Wideband signal detection + recognition |

### 6.4 Biomedical

| Model | Architecture | Paper | Task | Why |
|-------|-------------|-------|------|-----|
| ECG-ResNet | 1D ResNet | Ribeiro et al. 2020 | Classification | Clinical-grade arrhythmia detection |
| EEG-Conformer | CNN + Transformer | Song et al. 2022 | Classification | SOTA for BCI motor imagery |
| Medformer | Multi-granularity Transformer | Wang et al. 2024 | Classification | Designed specifically for medical time series |

### Implementation order:
1. **Phase 1 (core):** InceptionTime, ResNet1D, PatchTST, TCN
2. **Phase 2 (domain):** AST, Conv-TasNet, ComplexCNN, ECG-ResNet
3. **Phase 3 (advanced):** ModernTCN, ROCKET, ECAPA-TDNN, EEG-Conformer, Medformer, RF-Transformer

## 7. Dataset / DataLoader Design

### 7.1 BaseSignalDataset

```python
class BaseSignalDataset(torch.utils.data.Dataset):
    """Base dataset that returns (signal_tensor, label) or SignalData."""

    _tags = {
        "domain": "general",
        "task": "classification",
        "num_classes": None,
        "sample_rate": None,
        "signal_length": None,     # None = variable length
    }

    def __init__(self, root, split="train", transform=None, download=False):
        self.root = Path(root)
        self.split = split
        self.transform = transform
        if download:
            self._download()
        self._load_metadata()

    def __getitem__(self, idx):
        signal, label = self._load_sample(idx)
        if self.transform:
            signal = self.transform(signal)
        return {"signal": signal, "labels": label}

    def _load_sample(self, idx):
        raise NotImplementedError

    def _download(self):
        raise NotImplementedError

    def _load_metadata(self):
        raise NotImplementedError
```

### 7.2 Initial Datasets

| Dataset | Domain | Task | Samples | Classes | Loader Priority |
|---------|--------|------|---------|---------|----------------|
| UCR/UEA Archive | General | Classification | Varies | Varies | Phase 1 |
| ESC-50 | Audio | Classification | 2,000 | 50 | Phase 1 |
| AudioSet (subset) | Audio | Classification | 2M+ | 527 | Phase 2 |
| Sig53 | RF | Classification | 5M | 53 | Phase 1 |
| PTB-XL | Biomedical/ECG | Classification | 21,837 | 5 superclasses | Phase 1 |
| Chapman | Biomedical/ECG | Classification | 10,646 | 4 | Phase 2 |
| Speech Commands v2 | Audio | Classification | 105,829 | 35 | Phase 1 |

### 7.3 Domain-Aware Collation

Variable-length signals require padding. Different domains have different padding conventions:

```python
class SignalCollator:
    def __init__(self, pad_value=0.0, max_length=None, padding="longest"):
        self.pad_value = pad_value
        self.max_length = max_length
        self.padding = padding  # "longest", "max_length", "none"

    def __call__(self, batch):
        signals = [item["signal"] for item in batch]
        labels = torch.tensor([item["labels"] for item in batch])

        if self.padding == "none":
            signals = torch.stack(signals)
        else:
            max_len = self.max_length or max(s.shape[-1] for s in signals)
            padded = torch.full((len(signals), signals[0].shape[0], max_len),
                                self.pad_value)
            attention_mask = torch.zeros(len(signals), max_len, dtype=torch.bool)
            for i, s in enumerate(signals):
                length = s.shape[-1]
                padded[i, :, :length] = s
                attention_mask[i, :length] = True
            signals = padded

        return {"signal": signals, "labels": labels,
                "attention_mask": attention_mask if self.padding != "none" else None}
```

## 8. Transform Pipeline

Transforms are composable and domain-aware. Shared primitives live in `transforms/common.py`; domain-specific transforms extend them.

### 8.1 Shared Transforms

```
Resample(target_sr)           # Resample to target sample rate
Window(size, hop, type)       # Windowing (Hann, Hamming, etc.)
FFT(n_fft)                    # Short-time Fourier transform
Normalize(method)             # "zscore", "minmax", "peak"
RandomCrop(length)            # Random temporal crop
TimeMask(max_mask)            # SpecAugment-style time masking
AddNoise(snr_range)           # Add Gaussian noise at random SNR
```

### 8.2 Domain-Specific Transforms

**Audio:**
```
MelSpectrogram(n_mels, n_fft, hop_length)
MFCC(n_mfcc)
FrequencyMask(max_mask)       # SpecAugment frequency masking
TimeStretch(rate_range)
PitchShift(semitone_range)
```

**RF:**
```
IQNormalize()                 # Normalize IQ to unit power
AddChannelImpairment(config)  # Phase offset, frequency offset, fading
ComplexToReal(method)         # "interleave", "concat_iq", "magnitude_phase"
```

**Biomedical:**
```
BandpassFilter(low, high, order)
NotchFilter(freq, q)         # Powerline noise removal (50/60 Hz)
BaselineWander(method)       # Baseline drift removal
ReferenceElectrode(montage)  # Re-reference EEG to common average, etc.
```

### 8.3 TransformPipeline

```python
class TransformPipeline:
    def __init__(self, transforms: List[Callable]):
        self.transforms = transforms

    def __call__(self, signal):
        for t in self.transforms:
            signal = t(signal)
        return signal

    @classmethod
    def default_for(cls, domain: str, task: str) -> "TransformPipeline":
        """Returns a sensible default pipeline for a domain/task pair."""
        defaults = {
            ("audio", "classification"): [
                Resample(16000),
                Normalize("peak"),
                MelSpectrogram(n_mels=128, n_fft=1024, hop_length=320),
            ],
            ("rf", "classification"): [
                IQNormalize(),
                Normalize("zscore"),
            ],
            ("biomedical", "classification"): [
                BandpassFilter(0.5, 40.0),
                Normalize("zscore"),
            ],
        }
        return cls(defaults.get((domain, task), [Normalize("zscore")]))
```

## 9. Training Infrastructure

### 9.1 TrainingArguments

```python
@dataclass
class TrainingArguments:
    output_dir: str = "./output"
    num_epochs: int = 50
    per_device_train_batch_size: int = 32
    per_device_eval_batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    lr_scheduler_type: str = "cosine"      # "cosine", "linear", "step", "none"
    warmup_ratio: float = 0.1
    mixed_precision: Optional[str] = None  # "fp16", "bf16", None
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    logging_steps: int = 50
    eval_strategy: str = "epoch"           # "epoch", "steps", "no"
    save_strategy: str = "epoch"
    save_total_limit: int = 3
    metric_for_best_model: str = "accuracy"
    seed: int = 42
    dataloader_num_workers: int = 4
    report_to: str = "tensorboard"         # "tensorboard", "wandb", "none"
    push_to_hub: bool = False
    hub_model_id: Optional[str] = None
```

### 9.2 SignalTrainer

The trainer wraps Accelerate and follows the HF Trainer pattern:

- `trainer.train()` runs the full loop
- `trainer.evaluate()` runs evaluation
- `trainer.predict(dataset)` returns predictions
- `trainer.push_to_hub()` uploads to HF Hub

Key methods users can override:
- `compute_loss(model, batch)` for custom loss logic
- `create_optimizer()` for custom optimizer
- `create_scheduler()` for custom schedule

### 9.3 Callbacks

```python
class EarlyStoppingCallback(TrainerCallback):
    def __init__(self, patience=5, min_delta=0.0):
        ...

class MetricLoggingCallback(TrainerCallback):
    """Logs domain-specific metrics (PESQ, BER, etc.)."""
    ...

class CheckpointCallback(TrainerCallback):
    """Saves best model based on metric_for_best_model."""
    ...

class GradientMonitorCallback(TrainerCallback):
    """Logs gradient norms, detects vanishing/exploding gradients."""
    ...
```

## 10. Model Registry

```python
# Registration
@register_model(
    name="inception_time",
    domains=["audio", "rf", "biomedical", "general"],
    tasks=["classification"],
    paper="https://arxiv.org/abs/1909.04939",
)
class InceptionTime(BaseSignalClassifier):
    ...

# Lookup
model_cls = unisignal.models.get("inception_time")
model = model_cls(config)

# List available
unisignal.models.list(domain="audio", task="classification")
# -> ["inception_time", "resnet1d", "patch_tst", "ast", ...]
```

## 11. Evaluation / Metrics

### 11.1 Metric Registry

```python
@register_metric(name="accuracy", domains=["all"], tasks=["classification"])
def accuracy(predictions, references):
    return (predictions == references).float().mean().item()

@register_metric(name="si_snr", domains=["audio"], tasks=["separation"])
def scale_invariant_snr(estimates, references):
    ...

@register_metric(name="pesq", domains=["audio"], tasks=["denoising"])
def pesq_score(enhanced, clean, sample_rate=16000):
    ...
```

### 11.2 Standard Metric Sets Per Task

| Task | Default Metrics |
|------|----------------|
| Classification | Accuracy, F1 (macro), AUROC, confusion matrix |
| Detection | mAP, precision, recall at IoU thresholds |
| Separation | SI-SNR improvement, SDR |
| Denoising | PESQ, STOI (audio); SNR improvement (general) |
| Forecasting | MSE, MAE, MASE |

## 12. Hub Integration

Models follow the `huggingface_hub.ModelHubMixin` pattern:

```python
# Save and upload
model.save_pretrained("./my_model")
model.push_to_hub("username/inception-time-ecg-ptbxl")

# Load
model = InceptionTime.from_pretrained("username/inception-time-ecg-ptbxl")
```

Model cards are auto-generated with:
- Model architecture and config
- Training dataset and transforms used
- Evaluation metrics
- Domain and task tags
- Signal representation details (sample rate, channels, etc.)

## 13. Usage Example (End-to-End)

```python
import unisignal
from unisignal.data.biomedical import PTBXLDataset
from unisignal.models.general import InceptionTime, InceptionTimeConfig
from unisignal.transforms import TransformPipeline, BandpassFilter, Normalize
from unisignal.training import SignalTrainer, TrainingArguments
from unisignal.evaluation import accuracy, f1_macro

# 1. Dataset
transform = TransformPipeline([
    BandpassFilter(0.5, 40.0),
    Normalize("zscore"),
])
train_ds = PTBXLDataset(root="./data", split="train", transform=transform, download=True)
eval_ds = PTBXLDataset(root="./data", split="val", transform=transform)

# 2. Model
config = InceptionTimeConfig(
    in_channels=12,          # 12-lead ECG
    num_classes=5,           # PTB-XL superclasses
    depth=6,
    num_filters=32,
)
model = InceptionTime(config)

# 3. Training
args = TrainingArguments(
    output_dir="./results",
    num_epochs=50,
    per_device_train_batch_size=64,
    learning_rate=1e-3,
    mixed_precision="fp16",
)
trainer = SignalTrainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    compute_metrics=lambda p: {
        "accuracy": accuracy(p.predictions, p.label_ids),
        "f1_macro": f1_macro(p.predictions, p.label_ids),
    },
)

trainer.train()
trainer.push_to_hub("unisignal/inception-time-ptbxl")
```

## 14. Roadmap

Status as of 2026-12: `[x]` done, `[~]` partial, `[ ]` open.

### Phase 1: Foundation (Weeks 1-4)
- [x] Core: SignalData, registry, config, tags
- [x] Transforms: common + audio + biomedical basics
- [x] Data: BaseSignalDataset, collator, UCR loader, PTB-XL loader, ESC-50 loader
- [x] Models: InceptionTime, ResNet1D, PatchTST, TCN
- [x] Training: SignalTrainer with Accelerate, basic callbacks
- [x] Metrics: accuracy, F1, MSE, MAE

### Phase 2: Domain Expansion (Weeks 5-8)
- [x] Models: AST, Conv-TasNet, ComplexCNN, ECG-ResNet
- [~] Data: Speech Commands loader (done), RadioML 2016/2018 (done, in place of Sig53), Sig53 loader, Chapman loader
- [x] Transforms: RF transforms, advanced audio (SpecAugment)
- [x] Metrics: SI-SNR, PESQ, STOI
- [x] Hub: push_to_hub / from_pretrained

### Phase 3: Advanced (Weeks 9-12)
- [x] Models: ModernTCN, MiniRocket, ECAPA-TDNN, EEG-Conformer, Medformer
- [ ] Models: RF-Transformer (wideband detection)
- [~] Data: UEA archive (done), AudioSet subset, WidebandSig53
- [~] Transforms: EEG re-referencing (done), montage/channel-position support, advanced RF impairments (done)
- [ ] Benchmarks: reproduce paper results for each model
- [x] Documentation + tutorials (MkDocs site, API reference, example notebooks)

### Phase 4: Publication (Weeks 13-16)
- [ ] Benchmark suite across all domains
- [ ] Workshop paper (MLSP / SigPort / NeurIPS workshop)
- [ ] Pretrained model zoo on HF Hub

Phases 5–8 (foundation models and newer architectures) are planned in §16.

### Phase 5: Foundations (in progress)
- [x] Probabilistic forecasting: pinball loss, `wql` / `crps` / `coverage` metrics, trainer support for quantile outputs
- [x] LoRA for `nn.Linear`, `freeze_backbone`, adapter-only state dicts
- [~] Pretrained registry: license gate and checksums (done); upstream weight converters (open)
- [x] Recurrent / state-space mixers (`nn.recurrent`, `nn.scan`): sLSTM, mLSTM, minGRU, RG-LRU, Mamba-2
- [x] Own pretrainable foundation forecaster (`PatchRecurrentForecaster`, TiRex-style) and synthetic pretraining data
- [x] Streaming recurrent classifier
- [x] Fused Triton kernels for sLSTM and the linear scan
- [ ] LoRA for grouped `Conv1d`, `msis` metric, Chronos-style tokenizer, montage embeddings
- [ ] Benchmark harness (GIFT-Eval, fev-bench, UCR, PTB-XL)

## 15. References

### Core Papers (implement these models first)
1. Fawaz et al. (2020). InceptionTime: Finding AlexNet for Time Series Classification. *Data Mining and Knowledge Discovery*.
2. Nie et al. (2023). A Time Series is Worth 64 Words: Long-term Forecasting with Transformers. *ICLR 2023*.
3. Bai et al. (2018). An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling. *arXiv:1803.01271*.
4. Dempster et al. (2020). ROCKET: Exceptionally fast and accurate time series classification using random convolutional kernels. *Data Mining and Knowledge Discovery*.
5. Gong et al. (2021). AST: Audio Spectrogram Transformer. *Interspeech 2021*.
6. Luo & Mesgarani (2019). Conv-TasNet: Surpassing Ideal Time-Frequency Magnitude Masking for Speech Separation. *IEEE/ACM TASLP*.
7. Ribeiro et al. (2020). Automatic diagnosis of the 12-lead ECG using a deep neural network. *Nature Communications*.
8. Boegner et al. (2022). Large Scale Radio Frequency Signal Classification (TorchSig). *arXiv:2207.09918*.
9. Luo & Wang (2024). ModernTCN: A Modern Pure Convolution Structure for General Time Series Analysis. *ICLR 2024*.
10. Wang et al. (2024). Medformer: A Multi-Granularity Patching Transformer for Medical Time-Series Classification. *NeurIPS 2024*.

## 16. State-of-the-Art Roadmap (planned, as of December 2026)

The Phase 1–3 models are strong supervised baselines from 2017–2024. Since
then, the field has shifted in three ways:

1. **Foundation models.** Large self-supervised or multi-dataset encoders,
   used zero-shot, linear-probed or fine-tuned, are now the reference
   points. This holds for time-series forecasting (Chronos, TimesFM, Moirai,
   TTM), ECG (HuBERT-ECG, ECG-FM, ECGFounder), EEG (LaBraM, CBraMod, REVE),
   audio (BEATs, EAT) and, more recently, RF (IQFM, LWM-Spectro).
2. **Probabilistic outputs.** Forecasting leaderboards (GIFT-Eval, fev-bench)
   rank models by CRPS/WQL and MASE, not by point MSE alone.
3. **Efficient sequence mixers.** State-space (Mamba-style) layers are
   competitive for long sequences, notably in speech separation.

This section plans how UniSignal adopts these developments without losing its
core property: one API across domains.

### 16.1 Selection policy

A model enters the zoo only if it meets all of the following:

- **Open weights with a license that permits redistribution or download**
  (Apache-2.0/MIT/CC-BY preferred). The license is recorded in the model
  card, and any non-commercial restriction is shown in the README table.
- **A peer-reviewed paper, or wide adoption.** Preprint-only models go on a
  watchlist (§16.4) until they are published or reproduced independently.
- **Reproduced results.** Before merging, we reproduce one headline number
  from the paper within a stated tolerance, using the benchmark harness
  (§16.3), and record it in `benchmarks/results/`.
- **A strong cheap baseline next to it.** Recent controlled studies report
  that random-init models and band-power/linear probes are competitive with
  some EEG foundation models, and that zero-shot forecasting scores can be
  inflated by overlap between pretraining data and the benchmark. Every
  foundation-model benchmark therefore also reports a supervised baseline
  that is already in the zoo, plus a trivial one (seasonal naive,
  band-power + logistic regression, MiniRocket).

### 16.2 Infrastructure (Phase 5)

The new models need infrastructure that does not exist yet:

| Component | Design |
|---|---|
| `unisignal.models.pretrained` | A registry mapping upstream checkpoints (HF repo + revision + sha256) to a UniSignal config, plus a **weight converter** (upstream state-dict keys → ours). `AutoModel.from_pretrained("chronos-2-small")` resolves through it. The model card records the license, citation and converter version. |
| `BaseFoundationModel` mixin | `embed(signal, attention_mask) -> (B, D)` for every encoder, and `forecast(context, horizon, quantiles)` for forecasting foundation models. Probe and fine-tune helpers build on `embed`. |
| Probabilistic forecasting | `ForecastingConfig.quantiles`, a pinball/quantile loss, and `crps`, `wql` and `msis` metrics. `SignalPipeline` returns quantile tensors for forecasters. |
| Parameter-efficient fine-tuning | Built-in LoRA for `nn.Linear` and grouped `Conv1d`, with no hard dependency on `peft`. `freeze_backbone()` and `linear_probe()` utilities. The trainer saves only adapter weights when only adapters train. |
| Tokenizers / patchers | Shared mean-scaling + quantization tokenizer (Chronos-style), patch embedding with variable patch size, and channel-position embeddings for EEG/ECG montages (needed for topology-agnostic models such as LUNA/REVE and lead-agnostic ECG models). |
| `unisignal.nn.ssm` | A selective state-space (Mamba-style) block. It uses a pure-PyTorch chunked parallel scan by default and the fused CUDA kernel when `mamba-ssm` is installed. A Cython/CPU scan is a candidate under the existing `_ext` policy: it needs a PyTorch fallback and a parity test. |
| `unisignal.benchmarks` | Reproducible harnesses: GIFT-Eval and fev-bench (forecasting), UCR/UEA (TSC), PTB-XL (ECG), EEG-FM-Bench subsets, ESC-50/AudioSet-20K, WSJ0-2mix/Libri2Mix, RadioML/Sig53. Each run writes JSON with git SHA, seeds and hardware. |

### 16.3 Model plan by domain

Tier A means established models with open weights, which are implemented
first. Tier B means recent models whose weights and results need checking
before work starts.

#### General time series: forecasting

| Tier | Model | Why | Notes |
|---|---|---|---|
| A | **Chronos-2** (Amazon) | Ranked #1 on the GIFT-Eval pretrained section in April 2026 | Possible pretraining overlap with GIFT-Eval; report fev-bench too |
| A | **TimesFM** (Google; latest open release) | Widely used decoder-only patch model | Quantile head |
| A | **Moirai 2** (Salesforce) | Any-variate attention; native multivariate | Uses our montage-free variate embedding |
| A | **TTM** (IBM TinyTimeMixers, latest release) | < 5M params, CPU-friendly; top-5 on GIFT-Eval in April 2026 | Good default for edge deployment |
| A | iTransformer, TimeMixer, DLinear | Cheap supervised baselines | DLinear is required as the floor baseline |
| A | **TiRex** (NX-AI) | xLSTM (sLSTM) decoder with contiguous patch masking; strong short- and long-horizon GIFT-Eval results | Our `PatchRecurrentForecaster` follows its design (§16.6). Loading the original weights needs a converter; check each release's license (v1 is under the NX-AI community license) |
| B | Timestral, TimeH2O | Recent preprints claiming top GIFT-Eval scores | Watchlist until results are verified on the public leaderboard |

#### General time series: classification and representation

| Tier | Model | Why |
|---|---|---|
| A | **MultiRocket + Hydra** | Fastest strong UCR/UEA baselines; extends our MiniRocket Cython kernel (shared PPV/feature code path) |
| A | **MOMENT** | Open multi-task time-series encoder (classification, anomaly detection, imputation) |
| B | Mantis and other TSC-specific foundation models | Check open weights and UCR/UEA reproduction |

#### Biomedical: ECG

| Tier | Model | Why |
|---|---|---|
| A | **HuBERT-ECG** | Self-supervised, pretrained on 9.1M 12-lead ECGs, open code and weights |
| A | **ECG-FM**, **ECGFounder** | Included in the 2026 holistic ECG-FM benchmark; widely compared |
| B | DeepECG-SSL, ECG-LFM (Nature Comms 2026) | Large self-supervised pretraining; check weight availability |
| B | RELAY / LAEF | Lead-agnostic (works from reduced-lead devices); needs the montage embeddings from Phase 5 |

#### Biomedical: EEG

| Tier | Model | Why |
|---|---|---|
| A | **LaBraM**, **CBraMod** | The standard EEG foundation-model baselines in 2025–2026 benchmarks |
| A | EEGNet, band-power + linear | Required cheap baselines (see §16.1) |
| B | **REVE** (largest pretraining corpus, 4D positional encoding), **LUNA** (topology-agnostic, NeurIPS 2025), **CodeBrain** (ICLR 2026) | Newer and topology-agnostic; benchmark results are mixed |
| B | NeuroRVQ, BrainRVQ, MSBraM, CSBrain | Multi-scale and residual-VQ tokenizers; watchlist |

#### Audio

| Tier | Model | Task | Why |
|---|---|---|---|
| A | **BEATs**, **EAT** | classification / embeddings | Still the reference self-supervised AudioSet encoders (about 48–50 mAP on AS-2M) |
| A | **TF-GridNet**, **SepReformer**, MossFormer2 | separation | Strong WSJ0-2mix results (SepReformer-L reported at 24.2 dB SI-SNRi) |
| A | Mamba separators (e.g. SPMamba/DPMamba) | separation | Linear-complexity long-sequence separation; uses `nn.ssm` |
| B | CAM++ / ERes2NetV2, WavLM-based speaker models | speaker verification | Successors to our ECAPA-TDNN |
| B | SSLAM, BAT | classification | Claimed improvements over EAT/BEATs; secondary sources only so far |
| B | Flow-matching and early-exit separators | separation | Generative and adaptive-compute directions; watchlist |

#### RF / communications

| Tier | Model | Why |
|---|---|---|
| A | TorchSig-style 1D baselines (EfficientNet-1D, XCiT-1D), MCLDNN | Strong supervised modulation-recognition baselines; needed with a Sig53 loader |
| A | **RF-Transformer / DETR-1D detector** | Wideband detection (already in the Phase 3 plan); builds on `BaseSignalDetector`, `nms_1d` and `mean_average_precision_1d` |
| B | **IQFM** | Foundation model operating directly on raw IQ; modulation classification and RF fingerprinting |
| B | **LWM-Spectro** | Spectrogram foundation model pretrained on 9.2M IQ spectrograms |
| B | RFShape | Small (7.4M) encoder pretrained only on synthetic IQ; fits our `SyntheticModulationDataset` |
| B | EMind, Radio-FM | Multi-task electromagnetic or radio models; watchlist |

### 16.4 Watchlist

Preprint-only or unverified claims are tracked in
`benchmarks/WATCHLIST.md`, with the claim, source and date checked. They
move to Tier B once weights are available and one result is reproduced.
Initial entries: TimeH2O, Timestral (forecasting); BrainRVQ, NeuroRVQ,
MSBraM (EEG); RELAY/LAEF, ECG-Fyler (ECG); SSLAM, BAT (audio); Radio-FM,
RFPrompt, EMind (RF).

### 16.5 Phases

| Phase | Scope | Exit criteria |
|---|---|---|
| **5. Foundations** | §16.2 infrastructure; CRPS/WQL metrics; LoRA; `nn.ssm`; benchmark harness with GIFT-Eval + UCR + PTB-XL | Harness reproduces our own ModernTCN/PatchTST/InceptionTime numbers end to end in CI (small subsets) |
| **6. Time-series FMs** | Chronos-2, TimesFM, Moirai 2, TTM; DLinear/iTransformer/TimeMixer; MultiRocket/Hydra; MOMENT | Each reproduces one published GIFT-Eval or fev-bench number within ±2% relative |
| **7. Biomedical FMs** | HuBERT-ECG, ECG-FM/ECGFounder, LaBraM, CBraMod; montage embeddings; Chapman loader | PTB-XL macro-AUROC and one EEG-FM-Bench task reproduced; baselines reported next to them |
| **8. Audio & RF** | BEATs, EAT, TF-GridNet, SepReformer, a Mamba separator; Sig53 loader, TorchSig baselines, RF-Transformer detector; IQFM if weights allow | ESC-50 / AS-20K and WSJ0-2mix numbers reproduced; Sig53 accuracy reported |

Each phase keeps the project's existing rules: small commits, unit tests for
every component, docs pages and an example notebook per domain, and no
compiled kernel without a PyTorch fallback and a parity test.

### 16.6 Sources consulted

- GIFT-Eval benchmark: https://arxiv.org/abs/2410.10393
- Fine-tuning study citing the April 2026 GIFT-Eval snapshot: https://arxiv.org/abs/2607.23146
- TimeH2O preprint (unverified leaderboard claims): https://arxiv.org/abs/2612.13597
- EEG: ICLR 2026 evaluation of EEG foundation models (https://proceedings.iclr.cc/paper_files/paper/2026/file/f0f39b7686634fc81ca0112566b2c05f-Paper-Conference.pdf); EEG-FM-Bench (https://arxiv.org/abs/2508.17742); CBraMod (https://arxiv.org/abs/2412.07236); controlled evaluation (https://arxiv.org/abs/2610.32067)
- ECG: holistic ECG-FM benchmark (https://arxiv.org/abs/2601.21830); open ECG/PPG model review (https://www.nature.com/articles/s41746-026-03101-7); HuBERT-ECG (https://github.com/Edoar-do/HuBERT-ECG); LAEF (https://arxiv.org/abs/2608.03690)
- Audio: EAT (https://ijcai.org/proceedings/2024/421); separation survey (https://www.mdpi.com/2504-2289/9/11/289)
- RF: IQFM (https://arxiv.org/abs/2506.06718); LWM-Spectro (https://arxiv.org/abs/2601.08780); RFShape (https://arxiv.org/abs/2611.03947); EMind (https://arxiv.org/abs/2508.18785)

### 16.6 Recurrent foundation models (implemented)

Rather than only wrapping upstream checkpoints, UniSignal ships a
pretrainable foundation forecaster built from its own recurrent layers.
This gives a license-clean model that users can pretrain, inspect and
adapt end to end.

| Component | Module | Notes |
|---|---|---|
| Scan kernels | `unisignal.nn.scan` | Hillis-Steele `linear_scan` (multiplications and additions only, so it is stable for any decay) and `chunked_gla` (intra-chunk masked attention plus inter-chunk state scan; every exponent is ≤ 0). Both accept and return state. |
| Mixers | `unisignal.nn.recurrent` | `slstm` (exponential gating with normaliser and stabiliser, block-diagonal recurrence; loop), `mlstm` (stabilised parallel form, chunked), `mingru`, `rglru` (Hawk), `mamba2` (SSD). One interface: `forward(x, state) -> (y, state)` and `step`. Streaming parity is tested for every mixer. |
| `PatchRecurrentForecaster` | `unisignal.models` | Channel-independent; NaN-aware patch embedding with a mask channel; next-patch quantile head; contiguous patch masking, so a multi-patch horizon needs one pass; optional autoregressive rollout that reuses the state. |
| Zero-shot API | `unisignal.foundation.base` | `forecast(context, horizon, quantile_levels)` on ragged or NaN-containing series; `embed`. |
| Pretraining data | `unisignal.foundation.synthetic` | KernelSynth-style GP, structural and signal-like generators, TSMixup, scale randomisation, gaps, short contexts; deterministic per index. |
| Adaptation | `unisignal.foundation.adapt` | LoRA (zero-initialised B, exact merge), backbone freezing. |
| Streaming classifier | `RecurrentClassifier` | Framed recurrence with an exact chunked `stream()`. |
| Fused kernels | `unisignal.kernels` | Triton sLSTM (persistent per batch-block and head; reverse-time backward; stabiliser treated as constant) and linear scan. The sLSTM forecaster's training step drops from 212 ms to 46 ms; PyTorch fallback everywhere else. |

Next steps:

- Pretrain a larger checkpoint on synthetic data plus permissively
  licensed real corpora, and publish it through the registry.
- Evaluate on GIFT-Eval and fev-bench once the harness exists.
- Use the same backbone for an IQ and biosignal encoder (masked-patch
  pretraining).

