"""Transform base classes.

A transform is a callable on either

* a ``torch.Tensor`` with time on the last axis: ``(..., time)``; or
* a `SignalData`, in which case the transform can read metadata (e.g. the
  sample rate) and returns a new `SignalData` with updated metadata.

Transforms are batch-agnostic: anything before the time axis is treated as
leading dims, so the same object works on ``(C, T)`` samples inside a
dataset and on ``(B, C, T)`` batches on the GPU.

Interleaved complex signals ``(C, T, 2)`` are handled transparently for
transforms that are not complex-aware: the I/Q axis is moved in front of
time, the op runs on ``(C, 2, T)`` and the layout is restored. Complex-aware
transforms (``_tags["complex_aware"] = True``) receive the raw layout.
"""

from __future__ import annotations

import inspect
from dataclasses import replace
from typing import Any, ClassVar, Optional, Union

import torch

from unisignal.core.signal import SignalData, SignalMetadata
from unisignal.core.tags import TagMixin

SignalLike = Union[torch.Tensor, SignalData]


class Transform(TagMixin):
    """Base class for all UniSignal transforms.

    Subclasses implement ``apply(x, metadata)`` returning the new tensor and
    optionally ``update_metadata(metadata, x_out)``.
    """

    _tags: ClassVar[dict[str, Any]] = {
        "complex_aware": False,
        "randomized": False,
        "changes_representation": False,
    }

    def apply(self, x: torch.Tensor, metadata: Optional[SignalMetadata]) -> torch.Tensor:
        raise NotImplementedError

    def update_metadata(self, metadata: SignalMetadata, out: torch.Tensor) -> SignalMetadata:
        return metadata

    def _apply_tensor(self, x: torch.Tensor, metadata: Optional[SignalMetadata]) -> torch.Tensor:
        if (
            metadata is not None
            and metadata.is_complex
            and not self.get_class_tag("complex_aware", False)
        ):
            out = self.apply(x.movedim(-1, -2), metadata)
            return out.movedim(-2, -1)
        return self.apply(x, metadata)

    def __call__(self, signal: SignalLike) -> SignalLike:
        if isinstance(signal, SignalData):
            out = self._apply_tensor(signal.tensor, signal.metadata)
            meta = self.update_metadata(replace(signal.metadata), out)
            return SignalData(tensor=out, metadata=meta, label=signal.label)
        return self.apply(signal, None)

    # ------------------------------------------------------- serialization
    def get_params(self) -> dict[str, Any]:
        """Constructor arguments, read back from same-named attributes."""
        params = {}
        for name, p in inspect.signature(type(self).__init__).parameters.items():
            if name == "self" or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                continue
            if hasattr(self, name):
                value = getattr(self, name)
                params[name] = list(value) if isinstance(value, tuple) else value
        return params

    def to_dict(self) -> dict[str, Any]:
        entry = getattr(type(self), "_registry_entry", None)
        name = entry.name if entry is not None else type(self).__name__
        return {"name": name, "params": self.get_params()}

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"{type(self).__name__}({args})"


class RandomTransform(Transform):
    """A transform applied with probability ``p`` (augmentation)."""

    _tags: ClassVar[dict[str, Any]] = {"randomized": True}

    def __init__(self, p: float = 1.0):
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be in [0, 1]")
        self.p = p

    def __call__(self, signal: SignalLike) -> SignalLike:
        if self.p < 1.0 and torch.rand(()) >= self.p:
            return signal
        return super().__call__(signal)


def resolve_sample_rate(
    explicit: Optional[float], metadata: Optional[SignalMetadata], who: str
) -> float:
    """Pick an explicit sample rate, else the metadata's, else raise."""
    if explicit is not None:
        return float(explicit)
    if metadata is not None and metadata.sample_rate is not None:
        return float(metadata.sample_rate)
    raise ValueError(
        f"{who} needs a sample rate: pass sample_rate=... or use SignalData with metadata"
    )
