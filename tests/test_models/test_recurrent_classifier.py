"""RecurrentClassifier: exact chunked streaming and masking."""

import pytest
import torch

from unisignal.models import RecurrentClassifier, RecurrentClassifierConfig, create
from unisignal.nn.recurrent import MIXERS


def _model(**kw):
    torch.manual_seed(0)
    base = dict(in_channels=2, num_classes=3, frame_size=8, d_model=16, n_layers=2, dropout=0.0)
    base.update(kw)
    return RecurrentClassifier(RecurrentClassifierConfig(**base)).eval()


@pytest.mark.parametrize("pooling", ["last", "mean"])
@pytest.mark.parametrize("mixer", sorted(MIXERS))
def test_stream_in_arbitrary_chunks_matches_full_pass(pooling, mixer):
    m = _model(
        pooling=pooling, mixer=mixer, mixer_kwargs={"head_dim": 8} if mixer == "mamba2" else {}
    )
    x = torch.randn(2, 2, 96)
    full = m(x)["logits"]
    state, logits = None, None
    for a, b in [(0, 3), (3, 20), (20, 21), (21, 64), (64, 96)]:
        out, state = m.stream(x[..., a:b], state)
        logits = out if out is not None else logits
    assert torch.allclose(logits, full, atol=1e-5)


def test_stream_returns_none_before_first_frame():
    m = _model()
    out, state = m.stream(torch.randn(1, 2, 5))
    assert out is None and state["buffer"].shape[-1] == 5
    out, state = m.stream(torch.randn(1, 2, 5), state)
    assert out.shape == (1, 3) and state["buffer"].shape[-1] == 2


@pytest.mark.parametrize("pooling", ["last", "mean"])
def test_padded_batch_matches_unpadded(pooling):
    m = _model(pooling=pooling)
    short = torch.randn(1, 2, 40)
    padded = torch.cat([short, torch.randn(1, 2, 24)], dim=-1)
    mask = torch.zeros(1, 64, dtype=torch.bool)
    mask[:, :40] = True
    assert torch.allclose(m(padded, attention_mask=mask)["logits"], m(short)["logits"], atol=1e-5)


def test_any_length_and_registry():
    m = create("recurrent_classifier", in_channels=1, num_classes=4, frame_size=8, d_model=16)
    assert m(torch.randn(3, 1, 37))["logits"].shape == (3, 4)
    with pytest.raises(ValueError, match="pooling"):
        RecurrentClassifierConfig(pooling="max")
    with pytest.raises(ValueError, match="unknown mixer"):
        RecurrentClassifierConfig(mixer="transformer")


def test_learns_frequency_classes(tmp_path):
    pytest.importorskip("accelerate")
    from unisignal.data import SyntheticSignalDataset
    from unisignal.training import SignalTrainer, TrainingArguments

    ds = SyntheticSignalDataset(num_samples=384, num_classes=3, length=128, seed=0)
    m = _model(in_channels=1, frame_size=16, d_model=32).train()
    args = TrainingArguments(
        output_dir=str(tmp_path), num_epochs=8, learning_rate=3e-3, report_to="none"
    )
    trainer = SignalTrainer(m, args, ds, ds)
    trainer.train()
    preds = trainer.predict(ds)
    assert (preds.predictions == preds.label_ids).float().mean() > 0.9
