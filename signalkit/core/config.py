"""Base configuration for all SignalKit models."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, ClassVar, Optional, TypeVar, Union

CONFIG_NAME = "config.json"

C = TypeVar("C", bound="BaseConfig")


@dataclass
class BaseConfig:
    """Base configuration that all model configs inherit from.

    Provides JSON (de)serialization, validation and HF Hub compatibility.
    Subclasses set ``model_type`` to the registry name of the model they
    configure; it is written to ``config.json`` so `AutoModel` can rebuild
    the right class.

    Override ``validate`` to check invariants; it runs after ``__init__``.
    """

    model_type: ClassVar[Optional[str]] = None

    # Common fields across all models
    in_channels: int = 1
    num_classes: Optional[int] = None

    def __post_init__(self):
        self.validate()

    def validate(self) -> None:
        """Check field invariants. Raise ``ValueError`` on bad values."""
        if self.in_channels is not None and self.in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {self.in_channels}")
        if self.num_classes is not None and self.num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {self.num_classes}")

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict[str, Any]:
        """Convert the configuration instance into a dictionary."""
        d = asdict(self)
        if self.model_type is not None:
            d["model_type"] = self.model_type
        return d

    def to_json_string(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    def save_pretrained(self, save_directory: Union[str, Path]) -> Path:
        """Save the configuration file to a directory as a JSON file."""
        path = Path(save_directory)
        path.mkdir(parents=True, exist_ok=True)
        out = path / CONFIG_NAME
        out.write_text(self.to_json_string(), encoding="utf-8")
        return out

    @classmethod
    def from_pretrained(cls: type[C], pretrained_path: Union[str, Path]) -> C:
        """Load a configuration from a saved directory (or a JSON file path)."""
        path = Path(pretrained_path)
        if path.is_dir():
            path = path / CONFIG_NAME
        with open(path, encoding="utf-8") as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)

    @classmethod
    def from_dict(cls: type[C], config_dict: dict[str, Any]) -> C:
        """Instantiate the class using only keys that exist as valid dataclass fields."""
        valid_fields = {f.name for f in fields(cls) if f.init}
        filtered = {k: v for k, v in config_dict.items() if k in valid_fields}
        return cls(**filtered)

    # ------------------------------------------------------------- helpers
    def update(self: C, **kwargs: Any) -> C:
        """Return a copy with the given fields replaced (validated)."""
        valid = {f.name for f in fields(self)}
        unknown = set(kwargs) - valid
        if unknown:
            raise AttributeError(f"{type(self).__name__} has no fields {sorted(unknown)}")
        new = copy.deepcopy(self)
        for k, v in kwargs.items():
            setattr(new, k, v)
        new.validate()
        return new


def load_config_dict(path: Union[str, Path]) -> dict[str, Any]:
    """Read a raw ``config.json`` dict from a directory or file."""
    path = Path(path)
    if path.is_dir():
        path = path / CONFIG_NAME
    with open(path, encoding="utf-8") as f:
        return json.load(f)


PROBLEM_TYPES = ("single_label", "multi_label")


@dataclass
class ClassificationConfig(BaseConfig):
    """Config fields shared by every classifier.

    ``problem_type="multi_label"`` switches the loss to BCE-with-logits and
    expects float multi-hot labels of shape (batch, num_classes), as needed
    for e.g. PTB-XL diagnostic statements.
    """

    num_classes: Optional[int] = 2
    problem_type: str = "single_label"
    label_smoothing: float = 0.0
    label_names: Optional[list[str]] = None  # human-readable class names, by index

    def validate(self) -> None:
        super().validate()
        if self.label_names is not None and self.num_classes is not None:
            if len(self.label_names) != self.num_classes:
                raise ValueError(
                    f"label_names has {len(self.label_names)} entries but "
                    f"num_classes={self.num_classes}"
                )
        if self.problem_type not in PROBLEM_TYPES:
            raise ValueError(f"problem_type must be one of {PROBLEM_TYPES}")
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError("label_smoothing must be in [0, 1)")


@dataclass
class ForecastingConfig(BaseConfig):
    """Config fields shared by every forecaster."""

    context_length: int = 512
    prediction_length: int = 96

    def validate(self) -> None:
        super().validate()
        if self.context_length < 1 or self.prediction_length < 1:
            raise ValueError("context_length and prediction_length must be >= 1")


@dataclass
class SeparationConfig(BaseConfig):
    """Config fields shared by every source separator."""

    num_sources: int = 2

    def validate(self) -> None:
        super().validate()
        if self.num_sources < 1:
            raise ValueError("num_sources must be >= 1")
