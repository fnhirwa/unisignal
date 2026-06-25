"""Tests verifying all general models satisfy the BaseSignalClassifier contract."""

import pytest
import torch

from .general_helpers import MODEL_FACTORIES, make_model_and_input


@pytest.mark.parametrize("model_name", MODEL_FACTORIES.keys())
def test_contract_forward_returns_logits(model_name):
    model, x, config = make_model_and_input(model_name)
    out = model(x)
    assert "logits" in out
    assert out["logits"].shape == (4, config.num_classes)


@pytest.mark.parametrize("model_name", MODEL_FACTORIES.keys())
def test_contract_forward_no_loss_without_labels(model_name):
    model, x, _ = make_model_and_input(model_name)
    out = model(x)
    assert out["loss"] is None


@pytest.mark.parametrize("model_name", MODEL_FACTORIES.keys())
def test_contract_forward_computes_loss_with_labels(model_name):
    model, x, config = make_model_and_input(model_name)
    labels = torch.randint(0, config.num_classes, (4,))
    out = model(x, labels=labels)
    assert out["loss"] is not None
    assert out["loss"].ndim == 0
    assert out["loss"].item() > 0


@pytest.mark.parametrize("model_name", MODEL_FACTORIES.keys())
def test_contract_gradients_flow(model_name):
    model, x, config = make_model_and_input(model_name)
    labels = torch.randint(0, config.num_classes, (4,))
    out = model(x, labels=labels)
    out["loss"].backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert has_grad


@pytest.mark.parametrize("model_name", MODEL_FACTORIES.keys())
def test_contract_predict_returns_class_indices(model_name):
    model, x, config = make_model_and_input(model_name)
    preds = model.predict(x)
    assert preds.shape == (4,)
    assert preds.dtype == torch.int64
    assert (preds >= 0).all() and (preds < config.num_classes).all()


@pytest.mark.parametrize("model_name", MODEL_FACTORIES.keys())
def test_contract_predict_proba_returns_probabilities(model_name):
    model, x, config = make_model_and_input(model_name)
    probs = model.predict_proba(x)
    assert probs.shape == (4, config.num_classes)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(4), atol=1e-5)
    assert (probs >= 0).all()
