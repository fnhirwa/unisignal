"""Pinball loss, quantile metrics and their trainer wiring."""

from dataclasses import dataclass, field

import pytest
import torch
import torch.nn as nn

from unisignal.evaluation import build_compute_metrics
from unisignal.evaluation.compute import EvalPrediction
from unisignal.evaluation.metrics import crps_quantile, interval_coverage, weighted_quantile_loss
from unisignal.nn.losses import pinball, quantile_loss

LEVELS = [0.1, 0.5, 0.9]


def test_pinball_values():
    pred = torch.tensor([[0.0, 1.0, 2.0]])
    target = torch.tensor([1.0])
    # under-prediction costs q, over-prediction costs 1 - q
    assert torch.allclose(pinball(pred, target, LEVELS), torch.tensor([[0.1, 0.0, 0.1]]))
    with pytest.raises(ValueError, match="quantile levels"):
        pinball(pred, target, [0.5])


def test_quantile_loss_minimised_by_true_quantiles():
    torch.manual_seed(0)
    y = torch.randn(20000)
    true_q = torch.tensor([-1.2816, 0.0, 1.2816])
    good = quantile_loss(true_q.expand(len(y), 3), y, LEVELS)
    for shift in (-0.3, 0.3):
        assert quantile_loss((true_q + shift).expand(len(y), 3), y, LEVELS) > good


def test_quantile_loss_ignores_nan_targets_and_keeps_gradient():
    pred = torch.zeros(4, 3, requires_grad=True)
    y = torch.tensor([1.0, float("nan"), -1.0, float("nan")])
    loss = quantile_loss(pred, y, LEVELS)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(pred.grad).all()
    assert pred.grad[1].abs().sum() == 0
    assert quantile_loss(pred, torch.full((4,), float("nan")), LEVELS) == 0


def test_quantile_metrics_perfect_and_coverage():
    y = torch.randn(8, 2, 12)
    perfect = y.unsqueeze(-1).expand(*y.shape, 3)
    assert weighted_quantile_loss(perfect, y, LEVELS) == 0
    assert crps_quantile(perfect, y, LEVELS) == 0
    wide = torch.stack([y - 1, y, y + 1], -1)
    assert interval_coverage(wide, y, LEVELS) == 1.0
    assert interval_coverage(wide + 5, y, LEVELS) == 0.0
    # wql is scale-free, crps is not
    assert weighted_quantile_loss(wide * 10, y * 10, LEVELS) == pytest.approx(
        weighted_quantile_loss(wide, y, LEVELS), rel=1e-5
    )


def test_compute_metrics_uses_scores_and_levels():
    y = torch.randn(4, 1, 6)
    q = torch.stack([y - 1, y, y + 1], -1)
    compute = build_compute_metrics("forecasting")
    m = compute(EvalPrediction(y, y, scores=q, extras={"quantile_levels": torch.tensor(LEVELS)}))
    assert m["mse"] == 0 and m["coverage"] == 1.0 and m["wql"] > 0
    # point forecasters: quantile metrics are skipped, not NaN
    m = compute(EvalPrediction(y, y))
    assert set(m) == {"mse", "mae", "rmse"}


@dataclass
class _Cfg:
    quantiles: list = field(default_factory=lambda: list(LEVELS))


class _QuantileModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = _Cfg()
        self.head = nn.Linear(16, 4 * 3)

    def forward(self, past, future=None, **_):
        q = self.head(past.flatten(1)).view(-1, 1, 4, 3)
        loss = quantile_loss(q, future, LEVELS) if future is not None else None
        return {"loss": loss, "predictions": q[..., 1], "quantiles": q}


def test_trainer_gathers_quantiles(tmp_path):
    pytest.importorskip("accelerate")
    from unisignal.data import WindowedForecastingDataset
    from unisignal.training import SignalTrainer, TrainingArguments

    series = torch.sin(torch.arange(400, dtype=torch.float32) / 5)[None]
    ds = WindowedForecastingDataset(series, context_length=16, prediction_length=4, stride=4)
    args = TrainingArguments(
        output_dir=str(tmp_path), num_epochs=1, report_to="none", metric_for_best_model="wql"
    )
    assert args.greater_is_better is False
    trainer = SignalTrainer(
        _QuantileModel(),
        args,
        ds,
        ds,
        compute_metrics=build_compute_metrics("forecasting"),
        task="forecasting",
    )
    m = trainer.evaluate()
    assert {"wql", "crps", "coverage", "mse"} <= set(m)
    out = trainer.predict(ds)
    assert out.scores.shape == (len(ds), 1, 4, 3)
