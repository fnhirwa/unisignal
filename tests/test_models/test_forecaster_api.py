"""All forecasters share one config vocabulary: context_length / prediction_length."""

import warnings

import pytest
import torch

from unisignal.models import (
    AutoModel,
    PatchTSTForecaster,
    PatchTSTForecasterConfig,
    create,
    list_models,
)

SMALL = {
    "patch_tst_forecaster": dict(patch_length=8, stride=8, d_model=16, n_heads=2, n_layers=1),
    "tcn_forecaster": dict(hidden_channels=[8, 8]),
    "modern_tcn_forecaster": dict(d_model=8, kernel_size=9),
    "patch_recurrent_forecaster": dict(patch_size=8, d_model=16, n_layers=1),
}


def test_every_forecaster_is_covered():
    assert set(list_models(task="forecasting")) == set(SMALL)


@pytest.mark.parametrize("name", SMALL)
def test_forecasters_accept_the_same_arguments(name):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        model = create(name, in_channels=2, context_length=48, prediction_length=12, **SMALL[name])
    assert model.config.context_length == 48
    assert model(torch.randn(3, 2, 48))["predictions"].shape == (3, 2, 12)
    if model.get_tag("variable_length"):  # e.g. causal TCN: any context works
        assert model(torch.randn(1, 2, 40))["predictions"].shape == (1, 2, 12)
    else:
        with pytest.raises(ValueError, match="context"):
            model(torch.randn(1, 2, 40))


def test_patch_tst_seq_length_alias_is_deprecated():
    with pytest.warns(DeprecationWarning, match="context_length"):
        cfg = PatchTSTForecasterConfig(seq_length=128)
    assert cfg.context_length == cfg.seq_length == 128


def test_patch_tst_conflicting_lengths_raise():
    with pytest.raises(ValueError, match="disagree"):
        PatchTSTForecasterConfig(context_length=96, seq_length=128)


def test_patch_tst_alias_mirrors_context_length():
    cfg = PatchTSTForecasterConfig(context_length=96, patch_length=16, stride=8)
    assert cfg.seq_length == 96
    assert cfg.update(context_length=160).seq_length == 160
    with pytest.warns(DeprecationWarning):
        assert cfg.update(seq_length=64).context_length == 64
    with pytest.raises(ValueError):
        PatchTSTForecasterConfig(context_length=8, patch_length=16)  # validation still applies


def test_configs_saved_by_older_versions_load_silently(tmp_path):
    old = {
        "model_type": "patch_tst_forecaster",
        "in_channels": 1,
        "seq_length": 64,
        "prediction_length": 8,
        "patch_length": 8,
        "stride": 8,
        "d_model": 16,
        "n_heads": 2,
        "n_layers": 1,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        cfg = PatchTSTForecasterConfig.from_dict(old)
    assert cfg.context_length == 64


def test_round_trip_preserves_context_length(tmp_path):
    cfg = PatchTSTForecasterConfig(
        context_length=64,
        prediction_length=8,
        patch_length=8,
        stride=8,
        d_model=16,
        n_heads=2,
        n_layers=1,
    )
    model = PatchTSTForecaster(cfg).eval()
    model.save_pretrained(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        loaded = AutoModel.from_pretrained(tmp_path).eval()
    assert loaded.config.context_length == 64
    x = torch.randn(2, 1, 64)
    assert torch.allclose(model(x)["predictions"], loaded(x)["predictions"])
