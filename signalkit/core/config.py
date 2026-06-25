"""Base configuration for all SignalKit models."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Optional


@dataclass
class BaseConfig:
    """Base configuration that all model configs inherit from.

    Provides serialization (to/from JSON) and HF Hub compatibility.
    """

    # Common fields across all models
    in_channels: int = 1
    num_classes: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert the configuration instance into a dictionary."""
        return asdict(self)

    def save_pretrained(self, save_directory: str):
        """Save the configuration file to a directory as a JSON file."""
        path = Path(save_directory)
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "config.json", "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_pretrained(cls, pretrained_path: str) -> BaseConfig:
        """Load a configuration from a saved directory."""
        path = Path(pretrained_path)
        with open(path / "config.json", "r", encoding="utf-8") as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any]) -> BaseConfig:
        """Instantiate the class using only keys that exist as valid dataclass fields."""
        # Cleanly extract all valid field names for the current class context
        valid_fields = {f.name for f in fields(cls)}

        # Filter the input dictionary down to valid attributes
        filtered_dict = {k: v for k, v in config_dict.items() if k in valid_fields}
        return cls(**filtered_dict)
