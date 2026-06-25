# SignalKit

A unified deep learning library for signal processing across domains: audio, RF/communications, biomedical (ECG/EEG), and general time series.

**Status:** Early development (Phase 1)

## Installation

```bash
pip install -e ".[dev]"
```

## Quick Start

```python
from signalkit.models.general import InceptionTime, InceptionTimeConfig
from signalkit.transforms import TransformPipeline, Normalize, RandomCrop
from signalkit.training import SignalTrainer, TrainingArguments

# Configure model
config = InceptionTimeConfig(in_channels=1, num_classes=10, depth=6)
model = InceptionTime(config)

# Train
args = TrainingArguments(output_dir="./output", num_epochs=50)
trainer = SignalTrainer(model=model, args=args, train_dataset=train_ds)
trainer.train()
```

## Available Models

| Model | Type | Domains | Tasks |
|-------|------|---------|-------|
| InceptionTime | CNN ensemble | All | Classification |
| ResNet1D | Residual CNN | All | Classification |
| PatchTST | Patch Transformer | All | Classification, Forecasting |
| TCN | Dilated causal CNN | All | Classification, Forecasting |

## Design Document

See [DESIGN.md](DESIGN.md) for the full architecture, model selection rationale, and roadmap.

## License

Apache 2.0
