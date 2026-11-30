# Extending UniSignal

## Custom models

Subclass the base class for your task, define a config dataclass with a
unique `model_type`, and register the model. Classifiers only implement
`_forward_features`; the base class handles the loss, `predict` and
multi-label problems.

```python
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from unisignal.base.classification import BaseSignalClassifier
from unisignal.core.config import ClassificationConfig
from unisignal.core.registry import register_model
from unisignal.nn.layers import masked_mean


@dataclass
class TinyCNNConfig(ClassificationConfig):
    model_type = "tiny_cnn"
    in_channels: int = 1
    num_classes: int = 2
    width: int = 32

    def validate(self) -> None:
        super().validate()
        if self.width < 1:
            raise ValueError("width must be >= 1")


@register_model("tiny_cnn", domains=["general"], tasks=["classification"])
class TinyCNN(BaseSignalClassifier):
    config_class = TinyCNNConfig
    _tags = {"variable_length": True}

    def __init__(self, config: TinyCNNConfig):
        super().__init__(config)
        self.conv = nn.Conv1d(config.in_channels, config.width, 7, padding=3)
        self.head = nn.Linear(config.width, config.num_classes)

    # Taking `attention_mask` opts the model into padded batches.
    def _forward_features(self, signal, attention_mask: Optional[torch.Tensor] = None):
        return self.head(masked_mean(torch.relu(self.conv(signal)), attention_mask))


from unisignal.models import AutoModel, create

model = create("tiny_cnn", num_classes=3)
model.save_pretrained("./tiny")
print(type(AutoModel.from_pretrained("./tiny")).__name__)   # TinyCNN
```

The model now works with the trainer, `AutoModel` and the inference
pipeline. Building blocks in `unisignal.nn` (SDPA attention, transformer
encoder, RevIN, causal conv, squeeze-excitation, masked pooling) help keep
custom models short.

## Custom transforms

Implement `apply(x, metadata)`. Constructor arguments must be stored as
attributes of the same name so the transform can serialize itself. Register
it so pipelines can be restored from `preprocessor.json`:

```python
import torch
from unisignal.core.registry import register_transform
from unisignal.transforms import Transform, TransformPipeline


@register_transform("clip_amplitude")
class ClipAmplitude(Transform):
    def __init__(self, limit: float = 1.0):
        self.limit = limit

    def apply(self, x, metadata=None):
        return x.clamp(-self.limit, self.limit)


pipe = TransformPipeline([ClipAmplitude(0.5)])
pipe.save("./clip")
print(TransformPipeline.load("./clip")(torch.tensor([2.0, -0.1])))   # tensor([ 0.5000, -0.1000])
```

Set `_tags = {"complex_aware": True}` if `apply` handles interleaved IQ
itself. Otherwise UniSignal moves the IQ axis out of the way for you.
Subclass `RandomTransform` for stochastic augmentations that take a
probability `p`.

## Custom datasets

Subclass `BaseSignalDataset`, set its tags (`domain`, `task`, `num_classes`,
`sample_rate`, ...), and return dicts that use the target key for the task.
To use `register_dataset`, follow the same pattern as `register_model`.
