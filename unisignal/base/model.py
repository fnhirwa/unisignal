"""Root class shared by every UniSignal model."""

from __future__ import annotations

from typing import Any, ClassVar

import torch
import torch.nn as nn

from unisignal.core.config import BaseConfig
from unisignal.core.tags import TagMixin
from unisignal.hub.hub_mixin import HubMixin


class BaseSignalModel(nn.Module, TagMixin, HubMixin):
    """An ``nn.Module`` with a config, capability tags and Hub I/O.

    Task base classes (classifier, forecaster, ...) derive from this. Using it
    is optional: any ``nn.Module`` returning the task's output dict works with
    the trainer.
    """

    config_class: ClassVar[type[BaseConfig]] = BaseConfig

    _tags: ClassVar[dict[str, Any]] = {
        "input_type": "real",
        "multichannel": True,
        "variable_length": False,
        "causal": False,
        "requires_gpu": False,
    }

    def __init__(self, config: BaseConfig):
        super().__init__()
        self.config = config

    @property
    def device(self) -> torch.device:
        for p in self.parameters():
            return p.device
        for b in self.buffers():
            return b.device
        return torch.device("cpu")

    def num_parameters(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)

    def extra_repr(self) -> str:
        return f"params={self.num_parameters():,}"
