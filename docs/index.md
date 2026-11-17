# SignalKit

**A unified deep learning library for signal processing**: audio,
RF/communications, biomedical (ECG/EEG) and general time series, behind one
set of abstractions.

<div class="grid cards" markdown>

- **One API across domains.** Task-oriented base classes for classification,
  forecasting, separation, denoising and detection. Every model follows the
  same `forward` contract.
- **Models from the literature.** InceptionTime, PatchTST, ModernTCN,
  MiniRocket, AST, ECAPA-TDNN, Conv-TasNet, ComplexCNN, ECG-ResNet,
  EEG-Conformer, Medformer and more.
- **Domain-aware data.** Transforms run on CPU or GPU and carry sample-rate
  metadata. Collation handles variable lengths and complex IQ. Loaders cover
  UCR/UEA, PTB-XL, ESC-50, Speech Commands and RadioML.
- **Built for production.** An Accelerate-based trainer, saving to
  safetensors and the Hub, serialized preprocessing, and a one-line
  inference pipeline.

</div>

```py
import signalkit

pipe = signalkit.pipeline("./results/final")   # model + saved preprocessing
pipe(ecg_record, top_k=3)
# [{'label': 'NORM', 'score': 0.91}, {'label': 'STTC', 'score': 0.05}, ...]
```

## Where to go next

- [Install](getting-started/installation.md) the package and the optional
  compiled kernels.
- Follow the [quickstart](getting-started/quickstart.md) to train, evaluate and
  serve a model in under a minute.
- Read [Concepts](guide/concepts.md) for signals, tags, registries and configs.
- Browse the [API reference](api/signalkit.md).
