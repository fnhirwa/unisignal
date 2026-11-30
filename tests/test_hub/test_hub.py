"""Tests for save_pretrained / from_pretrained and model cards."""

from dataclasses import dataclass

import pytest
import torch
import torch.nn as nn

from unisignal.base.model import BaseSignalModel
from unisignal.core.config import BaseConfig
from unisignal.hub import generate_model_card
from unisignal.hub.hub_mixin import SAFE_WEIGHTS_NAME, WEIGHTS_NAME, resolve_pretrained_dir


@dataclass
class _Cfg(BaseConfig):
    hidden: int = 8


class _Net(BaseSignalModel):
    config_class = _Cfg
    _tags = {"task": "classification", "variable_length": True}

    def __init__(self, config):
        super().__init__(config)
        self.lin = nn.Linear(config.in_channels, config.hidden)
        self.register_buffer("running", torch.arange(3.0))

    def forward(self, x):
        return self.lin(x)


def test_save_and_load_round_trip(tmp_path):
    model = _Net(_Cfg(in_channels=3, hidden=5))
    model.save_pretrained(tmp_path)
    assert (tmp_path / "config.json").exists()
    assert (tmp_path / SAFE_WEIGHTS_NAME).exists()
    assert (tmp_path / "README.md").exists()

    loaded = _Net.from_pretrained(tmp_path)
    assert loaded.config.hidden == 5
    for (k, a), (_, b) in zip(model.state_dict().items(), loaded.state_dict().items()):
        assert torch.equal(a, b), k


def test_legacy_bin_format(tmp_path):
    model = _Net(_Cfg())
    model.save_pretrained(tmp_path, safe_serialization=False, model_card=False)
    assert (tmp_path / WEIGHTS_NAME).exists()
    assert not (tmp_path / "README.md").exists()
    loaded = _Net.from_pretrained(tmp_path)
    assert torch.equal(loaded.lin.weight, model.lin.weight)


def test_from_pretrained_config_overrides(tmp_path):
    _Net(_Cfg(hidden=4)).save_pretrained(tmp_path)
    with pytest.raises(RuntimeError):
        # Shape mismatch is surfaced in strict mode
        _Net.from_pretrained(tmp_path, hidden=6)
    m = _Net.from_pretrained(tmp_path, strict=False, in_channels=1)
    assert m.config.in_channels == 1


def test_missing_weights_raises(tmp_path):
    _Cfg().save_pretrained(tmp_path)
    with pytest.raises(FileNotFoundError):
        _Net.from_pretrained(tmp_path)


def test_resolve_local_dir(tmp_path):
    assert resolve_pretrained_dir(tmp_path) == tmp_path


def test_base_model_helpers():
    m = _Net(_Cfg(in_channels=2, hidden=3))
    assert m.num_parameters() == 2 * 3 + 3
    m.lin.bias.requires_grad_(False)
    assert m.num_parameters(trainable_only=True) == 6
    assert m.device.type == "cpu"
    assert "params=" in repr(m)
    assert m.get_tag("variable_length") is True
    assert m.get_tag("input_type") == "real"


def test_model_card_contents():
    m = _Net(_Cfg())
    card = generate_model_card(m, dataset="ptb-xl", metrics={"accuracy": 0.91})
    assert card.startswith("---")
    assert "library_name: unisignal" in card
    assert "| accuracy | 0.9100 |" in card
    assert "ptb-xl" in card
    assert '"hidden": 8' in card
