"""Tests for signalkit.core.config."""

from signalkit.core.config import BaseConfig
from signalkit.models import InceptionTimeConfig, PatchTSTConfig


def test_base_config_to_dict():
    cfg = BaseConfig(in_channels=3, num_classes=10)
    d = cfg.to_dict()
    assert d["in_channels"] == 3
    assert d["num_classes"] == 10


def test_base_config_from_dict():
    cfg = BaseConfig.from_dict({"in_channels": 5, "num_classes": 20})
    assert cfg.in_channels == 5
    assert cfg.num_classes == 20


def test_base_config_from_dict_ignores_unknown_keys():
    cfg = BaseConfig.from_dict({"in_channels": 1, "unknown_field": "ignored"})
    assert cfg.in_channels == 1
    assert not hasattr(cfg, "unknown_field")


def test_base_config_save_and_load(tmp_path):
    cfg = BaseConfig(in_channels=7, num_classes=3)
    cfg.save_pretrained(str(tmp_path))

    assert (tmp_path / "config.json").exists()

    loaded = BaseConfig.from_pretrained(str(tmp_path))
    assert loaded.in_channels == 7
    assert loaded.num_classes == 3


def test_inception_time_config_defaults():
    cfg = InceptionTimeConfig()
    assert cfg.in_channels == 1
    assert cfg.depth == 6
    assert cfg.num_filters == 32
    assert cfg.kernel_sizes == [39, 19, 9]
    assert cfg.use_bottleneck is True
    assert cfg.ensemble_size == 5


def test_inception_time_config_custom_values():
    cfg = InceptionTimeConfig(in_channels=12, num_classes=5, depth=3, kernel_sizes=[15, 7, 3])
    assert cfg.in_channels == 12
    assert cfg.depth == 3
    assert cfg.kernel_sizes == [15, 7, 3]


def test_inception_time_config_round_trip_serialization(tmp_path):
    cfg = InceptionTimeConfig(in_channels=6, num_classes=8, depth=4, num_filters=64)
    cfg.save_pretrained(str(tmp_path))
    loaded = InceptionTimeConfig.from_pretrained(str(tmp_path))
    assert loaded.in_channels == 6
    assert loaded.num_classes == 8
    assert loaded.depth == 4
    assert loaded.num_filters == 64


def test_patch_tst_config_defaults():
    cfg = PatchTSTConfig()
    assert cfg.patch_length == 16
    assert cfg.stride == 8
    assert cfg.d_model == 128
    assert cfg.n_heads == 4


def test_patch_tst_round_trip_serialization(tmp_path):
    cfg = PatchTSTConfig(seq_length=1024, d_model=64, n_heads=8)
    cfg.save_pretrained(str(tmp_path))
    loaded = PatchTSTConfig.from_pretrained(str(tmp_path))
    assert loaded.seq_length == 1024
    assert loaded.d_model == 64
    assert loaded.n_heads == 8


def test_base_config_validation_rejects_bad_channels():
    import pytest

    with pytest.raises(ValueError):
        BaseConfig(in_channels=0)
    with pytest.raises(ValueError):
        BaseConfig(num_classes=0)


def test_config_update_returns_validated_copy():
    import pytest

    cfg = BaseConfig(in_channels=2, num_classes=3)
    new = cfg.update(num_classes=7)
    assert new.num_classes == 7
    assert cfg.num_classes == 3
    with pytest.raises(AttributeError):
        cfg.update(not_a_field=1)
    with pytest.raises(ValueError):
        cfg.update(in_channels=-1)


def test_config_from_pretrained_accepts_file_path(tmp_path):
    out = BaseConfig(in_channels=4).save_pretrained(tmp_path)
    assert BaseConfig.from_pretrained(out).in_channels == 4


def test_config_json_is_deterministic():
    a = InceptionTimeConfig(depth=3).to_json_string()
    b = InceptionTimeConfig(depth=3).to_json_string()
    assert a == b
