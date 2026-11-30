"""Registry-backed model lookup: `get`, `list`, `create` and `AutoModel`."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

from unisignal.core.config import BaseConfig, load_config_dict
from unisignal.core.registry import MODEL_REGISTRY


def get(name: str) -> type:
    """Return the model class registered under ``name``."""
    return MODEL_REGISTRY.get(name)


def list_models(domain: Optional[str] = None, task: Optional[str] = None) -> list[str]:
    """Names of registered models, optionally filtered by domain/task."""
    return MODEL_REGISTRY.list(domain=domain, task=task)


def get_config_class(name: str) -> type[BaseConfig]:
    return getattr(get(name), "config_class", BaseConfig)


def create(name: str, config: Optional[BaseConfig] = None, **config_kwargs: Any):
    """Instantiate a registered model from a config or config keyword args.

    >>> model = create("resnet1d", in_channels=12, num_classes=5)
    """
    cls = get(name)
    if config is None:
        config = get_config_class(name)(**config_kwargs)
    elif config_kwargs:
        config = config.update(**config_kwargs)
    return cls(config)


class AutoModel:
    """Instantiate the right model class from a saved config's ``model_type``."""

    def __init__(self):
        raise OSError("Use AutoModel.from_pretrained(...) or AutoModel.from_config(...)")

    @staticmethod
    def from_config(config: BaseConfig):
        if config.model_type is None:
            raise ValueError(f"{type(config).__name__} has no model_type")
        return get(config.model_type)(config)

    @staticmethod
    def from_pretrained(pretrained: Union[str, Path], **kwargs: Any):
        from unisignal.hub.hub_mixin import resolve_pretrained_dir

        hub_kwargs = {k: kwargs[k] for k in ("revision", "cache_dir", "token") if k in kwargs}
        directory = resolve_pretrained_dir(pretrained, **hub_kwargs)
        model_type = load_config_dict(directory).get("model_type")
        if model_type is None:
            raise ValueError(f"config.json in {directory} has no 'model_type'")
        return get(model_type).from_pretrained(directory, **kwargs)
