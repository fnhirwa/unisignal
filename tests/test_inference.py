"""Tests for the high-level inference pipeline."""

import numpy as np
import pytest
import torch

import unisignal
from unisignal.base.classification import BaseSignalClassifier
from unisignal.core.config import ClassificationConfig
from unisignal.inference import SignalPipeline
from unisignal.models import (
    ResNet1D,
    ResNet1DConfig,
    TCNForecaster,
    TCNForecasterConfig,
)
from unisignal.models.audio.conv_tasnet import ConvTasNet, ConvTasNetConfig
from unisignal.transforms import Normalize, TransformPipeline


class NoMaskClassifier(BaseSignalClassifier):
    """Mean-pooled conv classifier that cannot mask padding."""

    def __init__(self, config):
        super().__init__(config)
        self.conv = torch.nn.Conv1d(1, 8, 5, padding=2)
        self.fc = torch.nn.Linear(8, config.num_classes)

    def _forward_features(self, signal):
        return self.fc(torch.relu(self.conv(signal)).mean(-1))


def no_mask_model():
    torch.manual_seed(0)
    return NoMaskClassifier(ClassificationConfig(num_classes=4)).eval()


def small_resnet(**kw):
    cfg = ResNet1DConfig(in_channels=1, num_classes=3, base_filters=8, num_blocks=2, **kw)
    torch.manual_seed(0)
    return ResNet1D(cfg).eval()


def test_single_input_returns_ranked_labels():
    model = small_resnet(label_names=["a", "b", "c"])
    pipe = unisignal.pipeline(model, device="cpu")
    out = pipe(torch.randn(200))
    assert [r["label"] for r in out] != [] and {r["label"] for r in out} == {"a", "b", "c"}
    scores = [r["score"] for r in out]
    assert scores == sorted(scores, reverse=True)
    assert abs(sum(scores) - 1.0) < 1e-5
    assert len(pipe(torch.randn(200), top_k=1)) == 1


def test_batch_results_keep_input_order_and_match_single_calls():
    # without mask support equal-shape inputs are batched and different
    # lengths run separately, so batching never changes results
    pipe = SignalPipeline(no_mask_model(), device="cpu", batch_size=2)
    xs = [torch.randn(1, n) for n in (100, 64, 100, 80, 100)]
    batched = pipe(xs)
    for x, res in zip(xs, batched):
        single = pipe(x)
        assert [r["label"] for r in res] == [r["label"] for r in single]
        assert np.allclose([r["score"] for r in res], [r["score"] for r in single], atol=1e-5)


def test_batches_group_equal_shapes_without_mask_support():
    pipe = SignalPipeline(no_mask_model(), device="cpu", batch_size=8)
    xs = [torch.randn(1, n) for n in (5, 7, 5, 7, 9)]
    batches = pipe._batches(xs)
    assert sorted(map(len, batches)) == [1, 2, 2]
    for b in batches:
        assert len({xs[i].shape for i in b}) == 1


def test_mask_aware_models_get_padded_batches():
    model = small_resnet()
    pipe = SignalPipeline(model, device="cpu", batch_size=8)
    xs = [torch.randn(1, n) for n in (50, 70, 90)]
    assert pipe._batches(xs) == [[0, 1, 2]]
    calls = []
    orig = model.forward

    def spy(signal, **kw):
        calls.append(kw.get("attention_mask"))
        return orig(signal, **kw)

    model.forward = spy
    pipe(xs)
    assert len(calls) == 1 and calls[0] is not None
    assert calls[0].sum(1).tolist() == [50, 70, 90]


def test_from_pretrained_applies_saved_preprocessor(tmp_path):
    model = small_resnet()
    model.save_pretrained(tmp_path)
    TransformPipeline([Normalize("zscore")]).save(tmp_path)
    pipe = unisignal.pipeline(str(tmp_path), device="cpu")
    assert pipe.preprocessor is not None
    x = 5.0 + 3.0 * torch.randn(1, 128)
    expected = model.predict_proba(Normalize("zscore")(x).unsqueeze(0))[0]
    got = {r["label"]: r["score"] for r in pipe(x)}
    assert np.allclose([got[i] for i in range(3)], expected.numpy(), atol=1e-5)
    # the saved preprocessor can be disabled
    raw = SignalPipeline.from_pretrained(tmp_path, preprocessor=False, device="cpu")
    assert raw.preprocessor is None


def test_numpy_and_wav_inputs(tmp_path):
    from unisignal.data.io import save_audio

    model = small_resnet()
    pipe = SignalPipeline(model, device="cpu")
    wav = torch.rand(1, 400) * 0.5
    path = tmp_path / "clip.wav"
    save_audio(path, wav, 8000)
    out_path, out_np = pipe([str(path), wav.numpy()])
    assert len(out_path) == len(out_np) == 3
    with pytest.raises(TypeError):
        pipe([{"not": "a signal"}])


def test_sample_rate_reaches_transforms():
    seen = {}

    def spy(data):
        seen["sr"] = data.metadata.sample_rate
        return data

    pipe = SignalPipeline(small_resnet(), preprocessor=spy, device="cpu", sample_rate=250)
    pipe(torch.randn(1, 100))
    assert seen["sr"] == 250


def test_multilabel_threshold_and_top_k():
    model = small_resnet(problem_type="multi_label")
    with torch.no_grad():
        model.classifier.weight.zero_()
        model.classifier.bias.copy_(torch.tensor([3.0, -3.0, 0.5]))
    pipe = SignalPipeline(model, device="cpu")
    out = pipe(torch.randn(1, 64))
    assert [r["label"] for r in out] == [0, 2]
    assert len(pipe(torch.randn(1, 64), top_k=3)) == 3
    assert pipe(torch.randn(1, 64), threshold=0.99) == []


def test_forecasting_pipeline():
    cfg = TCNForecasterConfig(
        in_channels=2, context_length=64, prediction_length=12, hidden_channels=[8, 8]
    )
    pipe = SignalPipeline(TCNForecaster(cfg), device="cpu")
    out = pipe([torch.randn(2, 64), torch.randn(2, 64)])
    assert [o.shape for o in out] == [(2, 12), (2, 12)]


def test_separation_outputs_are_trimmed_to_input_length():
    cfg = ConvTasNetConfig(
        num_filters=16, bottleneck=8, hidden=16, skip=8, num_blocks=2, num_repeats=1
    )
    pipe = SignalPipeline(ConvTasNet(cfg), device="cpu")
    out = pipe([torch.randn(1, 300), torch.randn(1, 451)])
    assert out[0].shape == (2, 300) and out[1].shape == (2, 451)


def test_pipeline_validation():
    with pytest.raises(ValueError):
        SignalPipeline(small_resnet(), batch_size=0, device="cpu")
    with pytest.raises(ValueError, match="task"):
        SignalPipeline(torch.nn.Linear(2, 2), device="cpu")
    with pytest.raises(ValueError, match="label_names"):
        ClassificationConfig(num_classes=3, label_names=["a", "b"])
    assert SignalPipeline(small_resnet(), device=-1).device.type == "cpu"
    assert SignalPipeline(small_resnet(), device="cpu")([]) == []
    assert "ResNet1D" in repr(SignalPipeline(small_resnet(), device="cpu"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_half_precision():
    pipe = SignalPipeline(small_resnet(), device="cuda", dtype=torch.float16)
    out = pipe([torch.randn(1, 100), torch.randn(1, 120)])
    assert all(abs(sum(r["score"] for r in o) - 1.0) < 1e-2 for o in out)
