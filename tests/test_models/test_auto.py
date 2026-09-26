"""Tests for registry-backed lookup and AutoModel."""

import pytest
import torch

import signalkit.models as models
from signalkit.models import AutoModel, ResNet1D, ResNet1DConfig


def test_get_and_list():
    assert models.get("resnet1d") is ResNet1D
    assert "resnet1d" in models.list(domain="audio", task="classification")
    assert "tcn_forecaster" in models.list(task="forecasting")
    assert "tcn_forecaster" not in models.list(task="classification")


def test_create_from_kwargs_and_config():
    m = models.create("resnet1d", in_channels=3, num_classes=4, num_blocks=1)
    assert isinstance(m, ResNet1D)
    assert m.config.in_channels == 3
    m2 = models.create("resnet1d", config=ResNet1DConfig(num_blocks=1), num_classes=7)
    assert m2.config.num_classes == 7


def test_registered_tags_include_domains():
    assert "rf" in ResNet1D.get_class_tag("domains")
    assert ResNet1D.get_class_tag("task") == "classification"


def test_automodel_round_trip(tmp_path):
    m = models.create("tcn", hidden_channels=[4], num_classes=3)
    m.save_pretrained(tmp_path)
    loaded = AutoModel.from_pretrained(tmp_path)
    assert type(loaded).__name__ == "TCN"
    x = torch.randn(1, 1, 32)
    assert torch.allclose(m.eval()(x)["logits"], loaded.eval()(x)["logits"])


def test_automodel_from_config():
    m = AutoModel.from_config(ResNet1DConfig(num_blocks=1))
    assert isinstance(m, ResNet1D)


def test_automodel_errors(tmp_path):
    from signalkit.core.config import BaseConfig

    with pytest.raises(OSError):
        AutoModel()
    with pytest.raises(ValueError):
        AutoModel.from_config(BaseConfig())
    BaseConfig().save_pretrained(tmp_path)
    with pytest.raises(ValueError):
        AutoModel.from_pretrained(tmp_path)


def test_every_registered_model_has_matching_model_type():
    for name in models.list():
        cfg_cls = models.get_config_class(name)
        assert cfg_cls.model_type == name, name
