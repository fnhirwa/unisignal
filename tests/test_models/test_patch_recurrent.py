"""PatchRecurrentForecaster: TiRex-style quantile forecaster."""

import math

import pytest
import torch

from unisignal.foundation import apply_lora, merge_lora
from unisignal.models import AutoModel, PatchRecurrentForecaster, PatchRecurrentForecasterConfig
from unisignal.nn.recurrent import MIXERS


def _model(**kw):
    torch.manual_seed(0)
    base = dict(context_length=64, prediction_length=20, patch_size=8, d_model=32, n_layers=2)
    base.update(kw)
    return PatchRecurrentForecaster(PatchRecurrentForecasterConfig(**base))


def test_forward_contract():
    m = _model()
    past, future = torch.randn(3, 2, 64), torch.randn(3, 2, 20)
    m.train()
    out = m(past, future)
    assert out["loss"].requires_grad and out["predictions"] is None
    out["loss"].backward()
    assert all(p.grad is not None for p in m.parameters())
    m.eval()
    out = m(past, future)
    assert out["predictions"].shape == (3, 2, 20)
    assert out["quantiles"].shape == (3, 2, 20, 9)
    assert (out["quantiles"].diff(dim=-1) >= 0).all()  # sorted, no crossing
    assert torch.allclose(out["predictions"], out["quantiles"][..., 4])
    assert torch.allclose(m.predict(past), out["predictions"])


def test_scale_and_shift_equivariant():
    m = _model().eval()
    x = torch.randn(4, 1, 64)
    a = m.forecast(x).quantiles
    b = m.forecast(250.0 * x - 1e3).quantiles
    assert torch.allclose(b, 250.0 * a - 1e3, rtol=1e-4, atol=1e-2)


def test_nan_short_and_ragged_contexts():
    m = _model().eval()
    x = torch.randn(2, 64)
    x[0, 10:20] = float("nan")
    x[1, :50] = float("nan")
    out = m.forecast(x)
    assert torch.isfinite(out.quantiles).all()
    ragged = m.forecast([torch.randn(5), torch.randn(300), torch.full((7,), float("nan"))])
    assert ragged.quantiles.shape == (3, 20, 9) and torch.isfinite(ragged.quantiles).all()


def test_left_padding_with_nan_is_the_same_as_a_shorter_context():
    m = _model().eval()
    x = torch.randn(1, 40)
    padded = torch.cat([torch.full((1, 24), float("nan")), x], dim=-1)
    assert torch.allclose(m.forecast(x).quantiles, m.forecast(padded).quantiles, atol=1e-5)


def test_long_horizon_and_custom_levels():
    m = _model().eval()
    out = m.forecast(torch.randn(2, 64), horizon=55, quantile_levels=[0.25, 0.5, 0.75])
    assert out.quantiles.shape == (2, 55, 3)
    assert out.quantile_levels == [0.25, 0.5, 0.75]
    assert torch.allclose(out.median, out.quantiles[..., 1])


def test_autoregressive_inference():
    masked = _model().eval()
    ar = _model(inference="autoregressive").eval()
    x = torch.randn(2, 1, 64)
    q_m, q_a = masked(x)["quantiles"], ar(x)["quantiles"]
    assert q_a.shape == q_m.shape and torch.isfinite(q_a).all()
    # the first patch comes from the same context in both modes
    assert torch.allclose(q_m[..., :8, :], q_a[..., :8, :], atol=1e-5)
    one = _model(prediction_length=8)
    one_ar = _model(prediction_length=8, inference="autoregressive")
    assert torch.allclose(one.eval()(x)["quantiles"], one_ar.eval()(x)["quantiles"])


def test_contiguous_patch_masking():
    m = _model(prediction_length=40, cpm_prob=1.0)  # 5 patches -> spans of 1..4
    inp = torch.zeros(200, 12, 8)
    masked = torch.isnan(m._mask_spans(inp))[..., 0]
    lengths = masked.sum(-1)
    assert lengths.min() >= 1 and lengths.max() <= 4
    for row in masked:  # one contiguous span per row
        idx = row.nonzero().flatten()
        assert (idx.diff() == 1).all()
    assert not torch.isnan(_model(cpm_prob=0.0)._mask_spans(inp)).any()


@pytest.mark.parametrize("mixer", sorted(MIXERS))
def test_every_mixer_backbone(mixer):
    m = _model(mixer=mixer, mixer_kwargs={"mamba2": {"head_dim": 16}, "mlstm": {"n_heads": 2}})
    m.train()
    m(torch.randn(2, 1, 64), torch.randn(2, 1, 20))["loss"].backward()
    assert torch.isfinite(m.eval().forecast(torch.randn(2, 64)).quantiles).all()


def test_hybrid_mixer_and_validation():
    _model(mixer=["mlstm", "slstm"])
    with pytest.raises(ValueError, match="unknown mixer"):
        _model(mixer="gru")
    with pytest.raises(ValueError, match="n_layers"):
        _model(mixer=["slstm"])
    with pytest.raises(ValueError, match="quantiles"):
        _model(quantiles=[0.5, 0.1])
    with pytest.raises(ValueError, match="inference"):
        _model(inference="beam")


def test_save_load_and_embed(tmp_path):
    m = _model().eval()
    m.save_pretrained(tmp_path, model_card=False)
    loaded = AutoModel.from_pretrained(tmp_path).eval()
    x = torch.randn(2, 64)
    assert torch.allclose(m.forecast(x).quantiles, loaded.forecast(x).quantiles)
    emb = loaded.embed(torch.randn(3, 2, 64))
    assert emb.shape == (3, 2, 8, 32)


def test_lora_adapts_backbone_and_merges():
    m = _model().eval()
    x = torch.randn(2, 64)
    ref = m.forecast(x).quantiles
    names = apply_lora(m, targets=["backbone.*"], rank=4, trainable=["head"])
    assert names and all(n.startswith("backbone.") for n in names)
    assert torch.allclose(m.forecast(x).quantiles, ref, atol=1e-6)
    m.train()
    m(torch.randn(2, 1, 64), torch.randn(2, 1, 20))["loss"].backward()
    frozen = m.patch_embed.fc1.weight
    assert frozen.grad is None and not frozen.requires_grad
    merged = merge_lora(m).eval()
    assert torch.allclose(merged.forecast(x).quantiles, ref, atol=1e-6)


def test_learns_noisy_sine_with_trainer(tmp_path):
    pytest.importorskip("accelerate")
    from unisignal.data import WindowedForecastingDataset
    from unisignal.evaluation import build_compute_metrics
    from unisignal.training import SignalTrainer, TrainingArguments

    torch.manual_seed(0)
    t = torch.arange(3000, dtype=torch.float32)
    series = (torch.sin(2 * math.pi * t / 32) + 0.1 * torch.randn(3000))[None]
    ds = WindowedForecastingDataset(series, context_length=64, prediction_length=16, stride=4)
    model = _model(prediction_length=16, d_model=32)
    args = TrainingArguments(
        output_dir=str(tmp_path),
        num_epochs=6,
        learning_rate=3e-3,
        per_device_train_batch_size=32,
        report_to="none",
        metric_for_best_model="wql",
    )
    trainer = SignalTrainer(
        model, args, ds, ds, compute_metrics=build_compute_metrics("forecasting")
    )
    before = trainer.evaluate()
    trainer.train()
    after = trainer.evaluate()
    assert after["wql"] < 0.5 * before["wql"]
    assert after["mse"] < 0.3 * series.var()  # well below the climatological forecast
    assert 0.6 < after["coverage"] <= 1.0  # nominal 0.8
