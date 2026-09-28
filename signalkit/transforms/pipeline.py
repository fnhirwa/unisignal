"""Composable, serializable transform pipelines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import torch

from signalkit.core.registry import TRANSFORM_REGISTRY, register_transform
from signalkit.transforms.base import RandomTransform, SignalLike, Transform

PIPELINE_NAME = "preprocessor.json"


def transform_from_dict(spec: dict[str, Any]) -> Callable:
    """Rebuild a registered transform from ``{"name": ..., "params": {...}}``."""
    name = spec["name"]
    if name == "pipeline":
        return TransformPipeline.from_dict(spec)
    params = dict(spec.get("params", {}))
    for key in ("transforms",):
        if key in params:
            params[key] = [transform_from_dict(s) for s in params[key]]
    return TRANSFORM_REGISTRY.get(name)(**params)


def _to_dict(t: Callable) -> dict[str, Any]:
    if hasattr(t, "to_dict"):
        return t.to_dict()
    raise TypeError(f"{t!r} is not serializable (not a signalkit Transform)")


class TransformPipeline(Transform):
    """Apply transforms sequentially.

    Accepts any callables; pipelines made only of registered `Transform`s
    can be saved to / loaded from JSON with `save` / `load`, so the exact
    preprocessing can ship next to a trained model.
    """

    def __init__(self, transforms: Sequence[Callable]):
        self.transforms = list(transforms)

    def __call__(self, signal: SignalLike) -> SignalLike:
        for t in self.transforms:
            signal = t(signal)
        return signal

    def apply(self, x, metadata=None):  # pragma: no cover - __call__ overrides
        return self(x)

    def __len__(self) -> int:
        return len(self.transforms)

    def __getitem__(self, idx):
        return self.transforms[idx]

    def __repr__(self) -> str:
        names = [t.__class__.__name__ for t in self.transforms]
        return f"TransformPipeline([{', '.join(names)}])"

    def describe(self) -> str:
        """Multi-line repr including every transform's parameters."""
        return "TransformPipeline([\n" + "".join(f"  {t!r},\n" for t in self.transforms) + "])"

    # ------------------------------------------------------ serialization
    def to_dict(self) -> dict[str, Any]:
        return {"name": "pipeline", "transforms": [_to_dict(t) for t in self.transforms]}

    @classmethod
    def from_dict(cls, spec: dict[str, Any]) -> TransformPipeline:
        return cls([transform_from_dict(s) for s in spec["transforms"]])

    def save(self, path: Union[str, Path]) -> Path:
        path = Path(path)
        if path.suffix != ".json":
            path.mkdir(parents=True, exist_ok=True)
            path = path / PIPELINE_NAME
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> TransformPipeline:
        path = Path(path)
        if path.is_dir():
            path = path / PIPELINE_NAME
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    # ----------------------------------------------------------- defaults
    @classmethod
    def default_for(cls, domain: str, task: str = "classification") -> TransformPipeline:
        """A sensible default pipeline for a domain/task pair."""
        from signalkit.transforms.audio import MelSpectrogram
        from signalkit.transforms.biomed import BandpassFilter
        from signalkit.transforms.common import Normalize, Resample
        from signalkit.transforms.rf import IQNormalize

        defaults: dict[tuple[str, str], list[Callable]] = {
            ("audio", "classification"): [
                Resample(16000),
                Normalize("peak"),
                MelSpectrogram(sample_rate=16000, n_mels=128, n_fft=1024, hop_length=320),
            ],
            ("rf", "classification"): [IQNormalize()],
            ("biomedical", "classification"): [
                BandpassFilter(0.5, 40.0),
                Normalize("zscore"),
            ],
            ("general", "classification"): [Normalize("zscore")],
        }
        return cls(defaults.get((domain, task), [Normalize("zscore")]))


Compose = TransformPipeline


@register_transform("random_apply", domains=["all"])
class RandomApply(RandomTransform):
    """Apply a list of transforms (in order) with probability ``p``."""

    def __init__(self, transforms: Sequence[Callable], p: float = 0.5):
        super().__init__(p)
        self.transforms = list(transforms)

    def __call__(self, signal):
        if torch.rand(()) >= self.p:
            return signal
        for t in self.transforms:
            signal = t(signal)
        return signal

    def get_params(self):
        return {"transforms": [_to_dict(t) for t in self.transforms], "p": self.p}


@register_transform("one_of", domains=["all"])
class OneOf(Transform):
    """Apply exactly one transform, chosen with optional ``weights``."""

    _tags = {"randomized": True}

    def __init__(self, transforms: Sequence[Callable], weights: Optional[Sequence[float]] = None):
        if not transforms:
            raise ValueError("OneOf needs at least one transform")
        self.transforms = list(transforms)
        self.weights = list(weights) if weights is not None else None
        w = torch.tensor(self.weights if self.weights else [1.0] * len(self.transforms))
        if w.numel() != len(self.transforms) or (w < 0).any() or w.sum() <= 0:
            raise ValueError("weights must be non-negative, one per transform")
        self._probs = w / w.sum()

    def __call__(self, signal):
        idx = int(torch.multinomial(self._probs, 1).item())
        return self.transforms[idx](signal)

    def get_params(self):
        return {"transforms": [_to_dict(t) for t in self.transforms], "weights": self.weights}
