"""Checkpoint registry gating and synthetic data generators."""

import hashlib

import pytest
import torch

from unisignal.foundation import (
    GENERATORS,
    LicenseNotAcceptedError,
    PretrainedSpec,
    SyntheticForecastingDataset,
    accept_license,
    interpolate_quantiles,
    load_pretrained,
    pack_series,
    register_pretrained,
    tsmixup,
)
from unisignal.foundation import pretrained as pt
from unisignal.models import TCNForecaster, TCNForecasterConfig


@pytest.fixture
def saved(tmp_path):
    cfg = TCNForecasterConfig(context_length=16, prediction_length=4, hidden_channels=[8])
    model = TCNForecaster(cfg)
    model.save_pretrained(tmp_path, model_card=False)
    yield tmp_path, model
    pt._REGISTRY.clear()
    pt._ACCEPTED.clear()


def test_permissive_checkpoint_loads_and_checksum_verified(saved):
    path, model = saved
    digest = hashlib.sha256((path / "config.json").read_bytes()).hexdigest()
    register_pretrained(
        PretrainedSpec("tiny", str(path), "apache-2.0", sha256={"config.json": digest})
    )
    loaded = load_pretrained("tiny")
    x = torch.randn(2, 1, 16)
    assert torch.allclose(loaded.predict(x), model.predict(x))
    with pytest.raises(ValueError, match="already registered"):
        register_pretrained(PretrainedSpec("tiny", str(path), "mit"))
    register_pretrained(
        PretrainedSpec("bad", str(path), "mit", sha256={"config.json": "0" * 64}), overwrite=True
    )
    with pytest.raises(ValueError, match="checksum"):
        load_pretrained("bad")


def test_restrictive_license_is_gated(saved, monkeypatch):
    path, _ = saved
    register_pretrained(PretrainedSpec("nc", str(path), "cc-by-nc-4.0", license_url="https://x"))
    with pytest.raises(LicenseNotAcceptedError, match="cc-by-nc-4.0"):
        load_pretrained("nc")
    monkeypatch.setenv(pt.ENV_ACCEPT, "other, nc")
    load_pretrained("nc")
    monkeypatch.delenv(pt.ENV_ACCEPT)
    accept_license("nc")
    load_pretrained("nc")
    with pytest.raises(KeyError):
        accept_license("missing")


def test_pack_series_layouts():
    rows, lead = pack_series(torch.randn(2, 3, 10), length=6)
    assert rows.shape == (6, 6) and lead == (2, 3)
    rows, lead = pack_series([torch.ones(3), torch.ones(5)])
    assert lead == (2,) and rows.shape == (2, 5)
    assert torch.isnan(rows[0, :2]).all() and not torch.isnan(rows[1]).any()
    rows, _ = pack_series(torch.ones(4), length=6)
    assert rows.shape == (1, 6) and torch.isnan(rows[0, :2]).all()


def test_interpolate_quantiles():
    q = torch.tensor([[0.0, 1.0, 2.0]])
    out = interpolate_quantiles(q, [0.1, 0.5, 0.9], [0.1, 0.3, 0.5, 0.7])
    assert torch.allclose(out, torch.tensor([[0.0, 0.5, 1.0, 1.5]]))
    with pytest.warns(UserWarning, match="clamped"):
        out = interpolate_quantiles(q, [0.1, 0.5, 0.9], [0.01])
    assert out.item() == 0.0


@pytest.mark.parametrize("kind", sorted(GENERATORS))
def test_generators_are_finite_and_seeded(kind):
    gen = GENERATORS[kind]
    a = gen(300, torch.Generator().manual_seed(3))
    b = gen(300, torch.Generator().manual_seed(3))
    assert a.shape == (300,) and torch.isfinite(a).all()
    assert torch.equal(a, b)
    assert a.std() > 0


def test_tsmixup_is_convex_and_seeded():
    s = [torch.ones(10), 2 * torch.ones(10)]
    out = tsmixup(s, torch.Generator().manual_seed(0))
    assert torch.allclose(out, torch.ones(10))  # both scale to 1
    a = tsmixup([torch.randn(10), torch.randn(10)], torch.Generator().manual_seed(1))
    assert torch.isfinite(a).all()


def test_synthetic_dataset_items():
    ds = SyntheticForecastingDataset(50, 64, 16, missing_prob=0.5, short_context_prob=0.5, seed=1)
    item = ds[7]
    assert item["past"].shape == (1, 64) and item["future"].shape == (1, 16)
    assert torch.equal(torch.nan_to_num(ds[7]["past"]), torch.nan_to_num(item["past"]))
    assert torch.isfinite(item["future"]).all()
    nan_frac = torch.stack([torch.isnan(ds[i]["past"]).float().mean() for i in range(50)])
    assert (nan_frac > 0).any() and (nan_frac < 1).all()
    scales = torch.stack([ds[i]["future"].abs().mean() for i in range(50)])
    assert scales.max() / scales.min() > 100  # wide random scales
    with pytest.raises(IndexError):
        ds[50]
    with pytest.raises(ValueError, match="unknown generators"):
        SyntheticForecastingDataset(1, 8, 2, kinds=["nope"])


def test_kernel_bank_is_deterministic_and_finite():
    from unisignal.foundation import kernel_synth_bank

    a = kernel_synth_bank(6, 120, seed=3, device="cpu", batch_size=4)
    b = kernel_synth_bank(6, 120, seed=3, device="cpu", batch_size=6)
    assert a.shape == (6, 120) and torch.isfinite(a).all()
    assert torch.allclose(a, b)  # independent of batching
    assert not torch.allclose(a, kernel_synth_bank(6, 120, seed=4, device="cpu"))
    if torch.cuda.is_available():  # same draws; fp32 kernels differ slightly across devices
        assert torch.allclose(a, kernel_synth_bank(6, 120, seed=3, device="cuda"), atol=2e-2)


def test_dataset_draws_gp_items_from_bank():
    ds = SyntheticForecastingDataset(40, 32, 8, kinds=["kernel"], mixup_prob=0.0, seed=2)
    assert ds.kernel_bank.shape == (40, 40)
    item = ds[5]
    assert torch.isfinite(item["future"]).all()
    fresh = SyntheticForecastingDataset(40, 32, 8, kinds=["kernel"], kernel_bank_size=None)
    assert fresh.kernel_bank is None and torch.isfinite(fresh[3]["future"]).all()
    no_gp = SyntheticForecastingDataset(40, 32, 8, kinds=["structural"])
    assert no_gp.kernel_bank is None
