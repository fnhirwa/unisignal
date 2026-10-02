"""Tests for pipeline composition and serialization."""

import pytest
import torch

from signalkit.core.signal import SignalData, SignalMetadata
from signalkit.transforms import (
    AddGaussianNoise,
    BandpassFilter,
    Compose,
    Lambda,
    MelSpectrogram,
    Normalize,
    OneOf,
    PadOrTrim,
    RandomApply,
    Resample,
    TransformPipeline,
    transform_from_dict,
)


def test_pipeline_save_load_round_trip(tmp_path):
    pipe = TransformPipeline(
        [
            Resample(8000, source_sr=16000),
            BandpassFilter(50.0, 3000.0, sample_rate=8000),
            Normalize("zscore"),
            PadOrTrim(8000),
            RandomApply([AddGaussianNoise((10, 20))], p=0.0),
            OneOf([Normalize("peak"), Normalize("rms")], weights=[1.0, 0.0]),
        ]
    )
    path = pipe.save(tmp_path)
    assert path.name == "preprocessor.json"
    loaded = TransformPipeline.load(tmp_path)
    x = torch.randn(1, 16000)
    assert torch.allclose(pipe(x), loaded(x), atol=1e-6)
    assert loaded.describe().count("\n") == len(pipe) + 1
    assert isinstance(loaded[0], Resample)


def test_pipeline_save_to_json_path(tmp_path):
    p = TransformPipeline([Normalize()]).save(tmp_path / "pre.json")
    assert TransformPipeline.load(p)[0].method == "zscore"


def test_nested_pipeline_and_compose_alias():
    inner = Compose([Normalize("peak")])
    outer = TransformPipeline([inner, PadOrTrim(10)])
    rebuilt = transform_from_dict(outer.to_dict())
    assert isinstance(rebuilt[0], TransformPipeline)


def test_lambda_not_serializable_inside_random_apply():
    with pytest.raises(TypeError):
        RandomApply([lambda x: x]).to_dict()
    # Lambda serializes but loses the function; that is documented.
    assert Lambda(lambda x: x).to_dict()["name"] == "lambda"


def test_random_apply_probabilities():
    x = torch.ones(1, 10)
    double = Lambda(lambda t: t * 2)
    assert torch.equal(RandomApply([double], p=1.0)(x), x * 2)
    assert torch.equal(RandomApply([double], p=0.0)(x), x)


def test_one_of_weights_and_validation():
    x = torch.ones(1, 4)
    a, b = Lambda(lambda t: t + 1), Lambda(lambda t: t - 1)
    assert torch.equal(OneOf([a, b], weights=[0.0, 1.0])(x), x - 1)
    counts = sum(OneOf([a, b])(x)[0, 0].item() > 1 for _ in range(200))
    assert 60 < counts < 140
    with pytest.raises(ValueError):
        OneOf([])
    with pytest.raises(ValueError):
        OneOf([a, b], weights=[1.0])


def test_pipeline_on_signaldata_threads_metadata():
    sd = SignalData(torch.randn(1, 32000), SignalMetadata(sample_rate=32000))
    pipe = TransformPipeline([Resample(16000), MelSpectrogram(n_fft=512, n_mels=40)])
    out = pipe(sd)
    assert out.metadata.sample_rate == 16000
    assert out.tensor.shape[-2] == 40


@pytest.mark.parametrize("domain", ["audio", "rf", "biomedical", "general"])
def test_default_for_domains_serializable(domain):
    pipe = TransformPipeline.default_for(domain)
    rebuilt = TransformPipeline.from_dict(pipe.to_dict())
    assert len(rebuilt) == len(pipe)
