"""sktime-style tag system for declaring component capabilities.

Every model, dataset and transform can declare *tags*: small, typed facts
about what it supports (task, input type, multichannel, ...). Tags are
declared as a class-level ``_tags`` dict and are merged along the MRO, so a
subclass only states what differs from its parent:

    class MyModel(BaseSignalClassifier):
        _tags = {"input_type": "complex", "variable_length": True}

    MyModel.get_class_tags()["task"]        # "classification" (inherited)
    MyModel.get_class_tags()["input_type"]  # "complex" (overridden)

Instances may override tags at runtime with ``set_tags`` (e.g. a model whose
causality depends on a config flag).

The module also provides compatibility checks between a model's tags and a
signal's metadata or a dataset's tags.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Iterable, Optional

VALID_DOMAINS = ("general", "audio", "rf", "biomedical", "all")
VALID_TASKS = ("classification", "detection", "separation", "denoising", "forecasting")
VALID_INPUT_TYPES = ("real", "complex", "spectrogram")


@dataclass(frozen=True)
class TagSpec:
    """Specification of a single known tag."""

    name: str
    types: tuple
    description: str
    allowed: Optional[tuple] = None


# Registry of tags with a defined meaning. Unknown tags are allowed (the
# system is extensible) but known ones are type-checked by `validate_tags`.
TAG_SPECS: dict[str, TagSpec] = {
    spec.name: spec
    for spec in [
        TagSpec("task", (str,), "Primary task the component solves.", VALID_TASKS),
        TagSpec(
            "input_type",
            (str,),
            "Representation the model consumes.",
            VALID_INPUT_TYPES,
        ),
        TagSpec("domains", (list, tuple), "Domains the component is designed for."),
        TagSpec("domain", (str,), "Domain of a dataset.", VALID_DOMAINS),
        TagSpec("multichannel", (bool,), "Accepts more than one input channel."),
        TagSpec("variable_length", (bool,), "Accepts inputs of varying length."),
        TagSpec("causal", (bool,), "Output at t depends only on inputs <= t."),
        TagSpec("requires_gpu", (bool,), "Impractical to run without a GPU."),
        TagSpec("num_classes", (int, type(None)), "Number of target classes."),
        TagSpec("sample_rate", (int, float, type(None)), "Native sample rate in Hz."),
        TagSpec("signal_length", (int, type(None)), "Fixed length, None if variable."),
        TagSpec(
            "required_transforms",
            (list, tuple),
            "Transform names the model expects to be applied upstream.",
        ),
    ]
}


def validate_tags(tags: dict[str, Any]) -> None:
    """Raise ``ValueError``/``TypeError`` if a known tag has a bad value."""
    for name, value in tags.items():
        spec = TAG_SPECS.get(name)
        if spec is None:
            continue
        if not isinstance(value, spec.types):
            raise TypeError(
                f"Tag '{name}' must be of type {spec.types}, got {type(value).__name__}"
            )
        if spec.allowed is not None and value not in spec.allowed:
            raise ValueError(f"Tag '{name}'={value!r} not in {spec.allowed}")
        if name == "domains":
            bad = [d for d in value if d not in VALID_DOMAINS]
            if bad:
                raise ValueError(f"Unknown domains {bad}; valid: {VALID_DOMAINS}")


class TagMixin:
    """Mixin providing class- and instance-level tag access."""

    _tags: ClassVar[dict[str, Any]] = {}

    @classmethod
    def get_class_tags(cls) -> dict[str, Any]:
        """Tags merged along the MRO (subclass values win)."""
        merged: dict[str, Any] = {}
        for klass in reversed(cls.__mro__):
            merged.update(klass.__dict__.get("_tags", {}) or {})
        return merged

    @classmethod
    def get_class_tag(cls, name: str, default: Any = None) -> Any:
        return cls.get_class_tags().get(name, default)

    def get_tags(self) -> dict[str, Any]:
        """Class tags overlaid with instance overrides from `set_tags`."""
        tags = type(self).get_class_tags()
        tags.update(self.__dict__.get("_tags_dynamic", {}))
        return tags

    def get_tag(self, name: str, default: Any = None) -> Any:
        return self.get_tags().get(name, default)

    def set_tags(self, **tags: Any):
        """Override tags on this instance only. Returns self for chaining."""
        validate_tags(tags)
        # object.__setattr__ bypasses nn.Module.__setattr__ bookkeeping.
        dynamic = self.__dict__.get("_tags_dynamic")
        if dynamic is None:
            dynamic = {}
            object.__setattr__(self, "_tags_dynamic", dynamic)
        dynamic.update(tags)
        return self


def _tags_of(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    if isinstance(obj, TagMixin):
        return obj.get_tags()
    if isinstance(obj, type) and issubclass(obj, TagMixin):
        return obj.get_class_tags()
    return dict(getattr(obj, "_tags", {}) or {})


def check_compatibility(model: Any, data: Any) -> list[str]:
    """Return human-readable incompatibilities between a model and data.

    Args:
        model: model class, instance, or a tag dict.
        data: a ``SignalMetadata``, a dataset (class/instance) or a tag dict.

    An empty list means no known incompatibility.
    """
    from signalkit.core.signal import SignalMetadata

    mtags = _tags_of(model)
    issues: list[str] = []

    if isinstance(data, SignalMetadata):
        is_complex = data.is_complex
        num_channels = data.num_channels
        domain = data.domain
        fixed_length = None
        dtask = None
    else:
        dtags = _tags_of(data)
        is_complex = dtags.get("input_type") == "complex" or dtags.get("is_complex", False)
        num_channels = dtags.get("num_channels")
        domain = dtags.get("domain")
        fixed_length = dtags.get("signal_length", "unknown")
        dtask = dtags.get("task")

    input_type = mtags.get("input_type", "real")
    if is_complex and input_type == "real":
        issues.append("data is complex but model expects real input; apply ComplexToReal first")
    if input_type == "complex" and not is_complex:
        issues.append("model expects complex (IQ) input but data is real")

    if num_channels is not None and num_channels > 1 and not mtags.get("multichannel", True):
        issues.append(f"model is single-channel but data has {num_channels} channels")

    domains = mtags.get("domains")
    if domain and domains and domain not in domains and "all" not in domains:
        issues.append(f"model not declared for domain '{domain}' (declared: {list(domains)})")

    if fixed_length is None and mtags.get("variable_length") is False:
        issues.append("data is variable-length but model requires fixed-length input")

    mtask = mtags.get("task")
    mtasks = mtags.get("tasks")
    if dtask and mtask and dtask != mtask and not (mtasks and dtask in mtasks):
        issues.append(f"task mismatch: model '{mtask}' vs data '{dtask}'")

    return issues


def is_compatible(model: Any, data: Any) -> bool:
    return not check_compatibility(model, data)


def filter_by_tags(items: Iterable[Any], **required: Any) -> list[Any]:
    """Keep items whose tags match every ``required`` key/value."""
    out = []
    for item in items:
        tags = _tags_of(item)
        if all(tags.get(k) == v for k, v in required.items()):
            out.append(item)
    return out
