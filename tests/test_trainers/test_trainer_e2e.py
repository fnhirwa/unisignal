"""End-to-end tests for SignalTrainer across tasks and features."""

import json
import math

import pytest
import torch
import torch.nn as nn

pytest.importorskip("accelerate")

from signalkit.base import BaseSignalDenoiser, BaseSignalDetector, BaseSignalSeparator  # noqa: E402
from signalkit.core.config import BaseConfig, ClassificationConfig  # noqa: E402
from signalkit.data import (  # noqa: E402
    SyntheticSignalDataset,
    TensorSignalDataset,
    WindowedForecastingDataset,
)
from signalkit.evaluation import build_compute_metrics  # noqa: E402
from signalkit.models import ResNet1D, ResNet1DConfig, TCNForecaster, TCNForecasterConfig  # noqa: E402
from signalkit.training import (  # noqa: E402
    EarlyStoppingCallback,
    GradientMonitorCallback,
    MetricLoggingCallback,
    SignalTrainer,
    TrainerCallback,
    TrainingArguments,
    get_parameter_groups,
)
from signalkit.training.trainer import _schedule_lambda  # noqa: E402
from signalkit.transforms import Normalize, TransformPipeline  # noqa: E402


def _args(tmp_path, **kw):
    base = dict(
        output_dir=str(tmp_path / "out"),
        num_epochs=1,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        eval_strategy="no",
        save_strategy="no",
        logging_steps=1000,
        learning_rate=3e-3,
        warmup_ratio=0.0,
        use_cpu=True,
    )
    base.update(kw)
    return TrainingArguments(**base)


def _model(num_classes=4):
    return ResNet1D(
        ResNet1DConfig(in_channels=1, num_classes=num_classes, base_filters=16, num_blocks=1)
    )


@pytest.fixture
def synth():
    train = SyntheticSignalDataset(num_samples=128, num_classes=4, length=128, sample_rate=64)
    test = SyntheticSignalDataset(num_samples=64, num_classes=4, length=128, sample_rate=64, seed=9)
    return train, test


def test_model_learns_synthetic_task(tmp_path, synth):
    train, test = synth
    args = _args(tmp_path, num_epochs=8, eval_strategy="epoch")
    trainer = SignalTrainer(
        _model(), args, train, test, compute_metrics=build_compute_metrics("classification")
    )
    state = trainer.train()
    metrics = trainer.evaluate()
    assert metrics["accuracy"] > 0.9
    assert {"eval_loss", "f1_macro", "auroc", "balanced_accuracy"} <= set(metrics)
    assert state.best_metric is not None
    assert state.global_step == 8 * (128 // 16)


def test_early_stopping_halts_training(tmp_path, synth):
    train, test = synth
    args = _args(
        tmp_path,
        num_epochs=20,
        eval_strategy="epoch",
        learning_rate=0.0,
        metric_for_best_model="eval_loss",
    )
    es = EarlyStoppingCallback(patience=2, metric_name="eval_loss", greater_is_better=False)
    state = SignalTrainer(_model(), args, train, test, callbacks=[es]).train()
    assert es.stopped
    assert state.epoch <= 4


def test_gradient_accumulation_and_max_steps(tmp_path, synth):
    train, _ = synth
    args = _args(tmp_path, num_epochs=2, gradient_accumulation_steps=3)
    state = SignalTrainer(_model(), args, train).train()
    assert state.global_step == 2 * math.ceil(8 / 3)
    args = _args(tmp_path, num_epochs=100, max_steps=5)
    assert SignalTrainer(_model(), args, train).train().global_step == 5


def test_checkpoint_rotation_best_and_resume(tmp_path, synth):
    train, test = synth
    args = _args(
        tmp_path,
        num_epochs=3,
        eval_strategy="epoch",
        save_strategy="steps",
        save_steps=4,
        save_total_limit=2,
    )
    pre = TransformPipeline([Normalize()])
    trainer = SignalTrainer(
        _model(), args, train, test, compute_metrics=build_compute_metrics(), preprocessor=pre
    )
    trainer.train()
    out = tmp_path / "out"
    ckpts = sorted(p.name for p in out.glob("checkpoint-*"))
    assert ckpts == ["checkpoint-20", "checkpoint-24"]
    best = out / "best"
    assert (best / "model.safetensors").exists() and (best / "preprocessor.json").exists()
    assert (out / "checkpoint-24" / "optimizer.pt").exists()
    saved = json.loads((out / "checkpoint-24" / "trainer_state.json").read_text())
    assert saved["global_step"] == 24

    # Resume from step 20 and continue to the end (24 steps)
    args2 = _args(tmp_path, num_epochs=3, save_strategy="no")
    resumed = SignalTrainer(_model(), args2, train)
    state = resumed.train(resume_from_checkpoint=str(out / "checkpoint-20"))
    assert state.global_step == 24
    resumed_latest = SignalTrainer(_model(), args2, train)
    assert resumed_latest.train(resume_from_checkpoint=True).global_step == 24
    with pytest.raises(FileNotFoundError):
        SignalTrainer(_model(), _args(tmp_path / "x"), train).train(resume_from_checkpoint=True)


def test_load_best_model_in_memory(tmp_path, synth):
    train, test = synth
    seen = []

    class Spy(TrainerCallback):
        def on_evaluate(self, args, state, control=None, metrics=None, **kw):
            seen.append(metrics["accuracy"])

    args = _args(tmp_path, num_epochs=4, eval_strategy="epoch", learning_rate=1e-2)
    trainer = SignalTrainer(
        _model(), args, train, test, compute_metrics=build_compute_metrics(), callbacks=[Spy()]
    )
    trainer.train()
    final = trainer.evaluate()["accuracy"]
    assert final == pytest.approx(max(seen))


def test_forecasting_task(tmp_path):
    t = torch.arange(2000, dtype=torch.float32)
    series = torch.stack([torch.sin(t / 10), torch.cos(t / 15)])
    ds = WindowedForecastingDataset(series, context_length=64, prediction_length=8, stride=8)
    cfg = TCNForecasterConfig(
        in_channels=2,
        context_length=64,
        prediction_length=8,
        hidden_channels=[16, 16],
        kernel_size=3,
        dropout=0.0,
    )
    args = _args(tmp_path, num_epochs=15, eval_strategy="epoch", metric_for_best_model="mse")
    trainer = SignalTrainer(
        TCNForecaster(cfg), args, ds, ds, compute_metrics=build_compute_metrics("forecasting")
    )
    assert trainer.task == "forecasting"
    assert args.greater_is_better is False  # inferred for error metrics
    before = trainer.evaluate()["mse"]
    trainer.train()
    m = trainer.evaluate()
    assert m["mse"] < 0.2 * before
    out = trainer.predict(ds)
    assert out.predictions.shape == (len(ds), 2, 8)
    assert "test_mse" in out.metrics


class _Sep(BaseSignalSeparator):
    def __init__(self):
        super().__init__(BaseConfig())
        self.net = nn.Conv1d(1, 2, 9, padding=4)

    def _separate(self, mixture):
        return self.net(mixture)


class _Den(BaseSignalDenoiser):
    def __init__(self):
        super().__init__(BaseConfig())
        self.net = nn.Conv1d(1, 1, 9, padding=4)

    def _denoise(self, noisy):
        return self.net(noisy)


def test_separation_and_denoising_tasks(tmp_path):
    n, t = 32, 256
    src = torch.randn(n, 2, t)

    class SepDS(torch.utils.data.Dataset):
        def __len__(self):
            return n

        def __getitem__(self, i):
            return {"mixture": src[i].sum(0, keepdim=True), "sources": src[i]}

    tr = SignalTrainer(
        _Sep(),
        _args(tmp_path, num_epochs=1),
        SepDS(),
        SepDS(),
        compute_metrics=build_compute_metrics("separation"),
    )
    tr.train()
    assert "si_snr" in tr.evaluate()

    class DenDS(torch.utils.data.Dataset):
        def __len__(self):
            return n

        def __getitem__(self, i):
            return {"noisy": src[i, :1] + 0.1, "clean": src[i, :1]}

    tr = SignalTrainer(
        _Den(),
        _args(tmp_path, num_epochs=1),
        DenDS(),
        DenDS(),
        compute_metrics=build_compute_metrics("denoising"),
    )
    tr.train()
    assert {"snr", "si_snr", "eval_loss"} <= set(tr.evaluate())


def test_detection_eval(tmp_path):
    class Det(BaseSignalDetector):
        def __init__(self):
            super().__init__(BaseConfig())
            self.w = nn.Parameter(torch.ones(()))

        def forward(self, signal, targets=None, **kw):
            dets = [
                {
                    "boxes": torch.tensor([[0.0, 10.0]]),
                    "scores": torch.tensor([0.9]),
                    "labels": torch.tensor([0]),
                }
                for _ in range(signal.shape[0])
            ]
            loss = (self.w - 1).pow(2) if targets is not None else None
            return {"loss": loss, "detections": dets}

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return 4

        def __getitem__(self, i):
            return {
                "signal": torch.zeros(1, 32),
                "targets": {"boxes": torch.tensor([[0.0, 10.0]]), "labels": torch.tensor([0])},
            }

    from signalkit.evaluation import mean_average_precision_1d

    tr = SignalTrainer(
        Det(),
        _args(tmp_path),
        None,
        DS(),
        compute_metrics=lambda p: {"map": mean_average_precision_1d(p.predictions, p.label_ids)},
    )
    assert tr.task == "detection"
    assert tr.evaluate()["map"] == pytest.approx(1.0)


def test_multi_label_training(tmp_path):
    x = torch.randn(96, 1, 64)
    y = torch.stack([(x.mean(-1) > 0).float().squeeze(1), (x.std(-1) > 1).float().squeeze(1)], 1)
    ds = TensorSignalDataset(x, y)
    model = ResNet1D(
        ResNet1DConfig(num_classes=2, problem_type="multi_label", base_filters=8, num_blocks=1)
    )
    tr = SignalTrainer(
        model,
        _args(tmp_path, num_epochs=3, metric_for_best_model="auroc"),
        ds,
        ds,
        compute_metrics=build_compute_metrics("multi_label"),
    )
    tr.train()
    m = tr.evaluate()
    assert {"auroc", "average_precision", "multilabel_f1"} <= set(m)
    out = tr.predict(ds)
    assert out.predictions.shape == (96, 2) and out.scores.shape == (96, 2)


def test_scheduler_shapes():
    args = TrainingArguments(lr_scheduler_type="cosine")
    f = _schedule_lambda(args, total=100, warmup=10, steps_per_epoch=10)
    assert f(0) == 0 and f(5) == 0.5 and f(10) == 1.0
    assert f(55) == pytest.approx(0.5) and f(100) == 0.0
    lin = _schedule_lambda(TrainingArguments(lr_scheduler_type="linear"), 100, 0, 10)
    assert lin(50) == pytest.approx(0.5)
    step = _schedule_lambda(
        TrainingArguments(lr_scheduler_type="step", step_size_epochs=2, gamma=0.5), 100, 0, 10
    )
    assert step(19) == 1.0 and step(20) == 0.5 and step(45) == 0.25
    rst = _schedule_lambda(
        TrainingArguments(lr_scheduler_type="cosine_with_restarts", num_cycles=2), 100, 0, 10
    )
    assert rst(0) == pytest.approx(1.0) and rst(50) == pytest.approx(1.0)
    const = _schedule_lambda(TrainingArguments(lr_scheduler_type="constant"), 100, 4, 10)
    assert const(2) == 0.5 and const(50) == 1.0


def test_parameter_groups_exclude_norm_and_bias():
    m = _model()
    groups = get_parameter_groups(m, 0.1)
    decayed = {id(p) for p in groups[0]["params"]}
    for name, p in m.named_parameters():
        assert (id(p) in decayed) == (p.ndim > 1), name


@pytest.mark.parametrize("opt", ["adam", "sgd"])
def test_other_optimizers(tmp_path, synth, opt):
    train, _ = synth
    tr = SignalTrainer(_model(), _args(tmp_path, optimizer=opt), train)
    assert type(tr.create_optimizer()).__name__.lower().startswith(opt)


def test_callbacks_logging_and_grad_monitor(tmp_path, synth):
    train, test = synth
    gm = GradientMonitorCallback(every_n_steps=1, explode_threshold=1e-9)
    args = _args(tmp_path, num_epochs=1, eval_strategy="epoch", logging_steps=2)
    tr = SignalTrainer(
        _model(),
        args,
        train,
        test,
        callbacks=[MetricLoggingCallback(), gm],
        compute_metrics=build_compute_metrics(),
    )
    tr.train()
    lines = (tmp_path / "out" / "metrics.jsonl").read_text().strip().splitlines()
    assert any("loss" in json.loads(ln) for ln in lines)
    assert any("eval" in json.loads(ln) for ln in lines)
    assert len(gm.history) == 8 and all(h > 0 for h in gm.history)
    assert gm.events and gm.events[0][1] == "exploding"


def test_nonfinite_loss_skipped(tmp_path):
    class Bad(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 2)
            self.calls = 0

        def forward(self, signal, labels=None):
            self.calls += 1
            logits = self.lin(signal.mean(1))
            loss = nn.functional.cross_entropy(logits, labels)
            if self.calls % 2:
                loss = loss * float("nan")
            return {"loss": loss, "logits": logits}

    ds = TensorSignalDataset(torch.randn(32, 1, 4), torch.randint(0, 2, (32,)))
    model = Bad()
    SignalTrainer(model, _args(tmp_path, per_device_train_batch_size=8), ds).train()
    assert torch.isfinite(model.lin.weight).all()


def test_batch_transforms_applied(tmp_path, synth):
    train, _ = synth
    seen = []

    def aug(x):
        seen.append(x.shape)
        return x * 1.0

    SignalTrainer(_model(), _args(tmp_path, max_steps=2), train, batch_transforms=aug).train()
    assert len(seen) == 2


def test_raw_module_and_missing_target_errors(tmp_path):
    class Raw(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(8, 3)

        def forward(self, signal, labels=None):
            logits = self.lin(signal.flatten(1))
            loss = nn.functional.cross_entropy(logits, labels) if labels is not None else None
            return {"loss": loss, "logits": logits}

    ds = TensorSignalDataset(torch.randn(16, 1, 8), torch.randint(0, 3, (16,)))
    tr = SignalTrainer(Raw(), _args(tmp_path), ds, ds, compute_metrics=build_compute_metrics())
    tr.train()
    assert "accuracy" in tr.evaluate()
    unlabeled = TensorSignalDataset(torch.randn(4, 1, 8))
    with pytest.raises(ValueError, match="loss=None"):
        SignalTrainer(Raw(), _args(tmp_path), unlabeled).train()
    with pytest.raises(ValueError):
        SignalTrainer(Raw(), _args(tmp_path), ds, task="segmentation")
    with pytest.raises(ValueError):
        SignalTrainer(Raw(), _args(tmp_path)).train()


def test_greater_is_better_inference():
    from signalkit.training.args import infer_greater_is_better

    for name in ["eval_loss", "mse", "eval_rmse", "smape", "hamming_loss"]:
        assert infer_greater_is_better(name) is False
    for name in ["accuracy", "auroc", "f1_macro", "si_snr"]:
        assert infer_greater_is_better(name) is True
    assert TrainingArguments(metric_for_best_model="mae", greater_is_better=True).greater_is_better


def test_training_arguments_validation_and_json(tmp_path):
    args = TrainingArguments(metric_for_best_model="eval_loss", hub_token="secret")
    assert args.greater_is_better is False
    args.to_json(tmp_path / "a.json")
    assert "secret" not in (tmp_path / "a.json").read_text()
    assert TrainingArguments.from_json(tmp_path / "a.json").metric_for_best_model == "eval_loss"
    for bad in [
        {"lr_scheduler_type": "poly"},
        {"eval_strategy": "never"},
        {"mixed_precision": "fp8"},
        {"report_to": "mlflow"},
        {"optimizer": "lion"},
        {"gradient_accumulation_steps": 0},
        {"warmup_ratio": 1.5},
        {"push_to_hub": True},
    ]:
        with pytest.raises(ValueError):
            TrainingArguments(**bad)


def test_save_model_final(tmp_path, synth):
    train, _ = synth
    tr = SignalTrainer(_model(), _args(tmp_path, max_steps=1), train)
    tr.train()
    out = tr.save_model()
    assert (out / "config.json").exists()
    from signalkit.models import AutoModel

    assert isinstance(AutoModel.from_pretrained(out), ResNet1D)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("precision", ["fp16", "bf16"])
def test_cuda_mixed_precision(tmp_path, synth, precision):
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        pytest.skip("bf16 unsupported")
    train, test = synth
    args = _args(
        tmp_path, use_cpu=False, mixed_precision=precision, num_epochs=4, eval_strategy="epoch"
    )
    tr = SignalTrainer(_model(), args, train, test, compute_metrics=build_compute_metrics())
    tr.train()
    assert tr.evaluate()["accuracy"] > 0.7
    assert next(tr._unwrapped().parameters()).is_cuda


def test_classification_config_used_by_default():
    assert ResNet1D.config_class.__mro__[1] is ClassificationConfig
