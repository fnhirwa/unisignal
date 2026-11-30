"""Metrics checked against scikit-learn and hand-computed references."""

import math

import numpy as np
import pytest
import torch

from unisignal.evaluation import (
    EvalPrediction,
    accuracy,
    accuracy_by_group,
    auroc,
    average_precision,
    balanced_accuracy,
    build_compute_metrics,
    confusion_matrix,
    f1_weighted,
    hamming_loss,
    mase,
    mean_average_precision_1d,
    multilabel_f1,
    precision_recall_f1,
    rmse,
    sdr,
    si_snr_improvement,
    smape,
    snr_improvement,
    top_k_accuracy,
)

sk = pytest.importorskip("sklearn.metrics")


@pytest.fixture
def mc():
    g = torch.Generator().manual_seed(0)
    refs = torch.randint(0, 5, (300,), generator=g)
    scores = torch.randn(300, 5, generator=g) + 1.5 * torch.nn.functional.one_hot(refs, 5)
    return scores, refs


def test_confusion_matrix_matches_sklearn(mc):
    scores, refs = mc
    preds = scores.argmax(-1)
    assert np.array_equal(confusion_matrix(preds, refs).numpy(), sk.confusion_matrix(refs, preds))


@pytest.mark.parametrize("average", ["macro", "micro", "weighted"])
def test_prf_matches_sklearn(mc, average):
    scores, refs = mc
    preds = scores.argmax(-1)
    p, r, f = precision_recall_f1(preds, refs, average)
    assert p == pytest.approx(sk.precision_score(refs, preds, average=average), abs=1e-6)
    assert r == pytest.approx(sk.recall_score(refs, preds, average=average), abs=1e-6)
    assert f == pytest.approx(sk.f1_score(refs, preds, average=average), abs=1e-6)
    pc, rc, fc = precision_recall_f1(preds, refs, None)
    assert fc.shape == (5,)
    with pytest.raises(ValueError):
        precision_recall_f1(preds, refs, "samples")


def test_accuracy_accepts_logits_and_f1_weighted(mc):
    scores, refs = mc
    assert accuracy(scores, refs) == pytest.approx(sk.accuracy_score(refs, scores.argmax(-1)))
    assert f1_weighted(scores.argmax(-1), refs) == pytest.approx(
        sk.f1_score(refs, scores.argmax(-1), average="weighted"), abs=1e-6
    )


def test_balanced_accuracy_matches_sklearn(mc):
    scores, refs = mc
    preds = scores.argmax(-1)
    assert balanced_accuracy(preds, refs) == pytest.approx(
        sk.balanced_accuracy_score(refs, preds), abs=1e-6
    )


def test_auroc_multiclass_and_binary_match_sklearn(mc):
    scores, refs = mc
    probs = scores.softmax(-1)
    assert auroc(probs, refs) == pytest.approx(
        sk.roc_auc_score(refs, probs, multi_class="ovr", average="macro"), abs=1e-6
    )
    y = (refs == 2).long()
    s = probs[:, 2]
    assert auroc(s, y) == pytest.approx(sk.roc_auc_score(y, s), abs=1e-6)


def test_auroc_ties_and_degenerate():
    s = torch.tensor([0.5, 0.5, 0.5, 0.9])
    y = torch.tensor([0, 1, 0, 1])
    assert auroc(s, y) == pytest.approx(sk.roc_auc_score(y, s))
    assert math.isnan(auroc(torch.rand(5), torch.ones(5)))


def test_auroc_multilabel_weighted():
    g = torch.Generator().manual_seed(1)
    y = (torch.rand(200, 4, generator=g) > 0.7).long()
    s = torch.rand(200, 4, generator=g) + y * 0.5
    assert auroc(s, y) == pytest.approx(sk.roc_auc_score(y, s, average="macro"), abs=1e-6)
    assert auroc(s, y, average="weighted") == pytest.approx(
        sk.roc_auc_score(y, s, average="weighted"), abs=1e-6
    )


def test_average_precision_matches_sklearn():
    g = torch.Generator().manual_seed(2)
    y = (torch.rand(150, 3, generator=g) > 0.6).long()
    s = torch.rand(150, 3, generator=g) + 0.3 * y
    assert average_precision(s, y) == pytest.approx(
        sk.average_precision_score(y, s, average="macro"), abs=1e-6
    )
    yb, sb = y[:, 0], s[:, 0]
    assert average_precision(sb, yb) == pytest.approx(sk.average_precision_score(yb, sb), abs=1e-6)


def test_multilabel_f1_and_hamming():
    y = torch.tensor([[1, 0, 1], [0, 1, 0], [1, 1, 0]])
    p = torch.tensor([[1, 0, 0], [0, 1, 1], [1, 1, 0]])
    assert multilabel_f1(p, y) == pytest.approx(sk.f1_score(y, p, average="macro"))
    assert multilabel_f1(p, y, "micro") == pytest.approx(sk.f1_score(y, p, average="micro"))
    assert hamming_loss(p, y) == pytest.approx(sk.hamming_loss(y, p))


def test_top_k_and_group_accuracy():
    scores = torch.tensor([[0.1, 0.5, 0.4], [0.8, 0.15, 0.05]])
    refs = torch.tensor([2, 2])
    assert top_k_accuracy(scores, refs, k=1) == 0.0
    assert top_k_accuracy(scores, refs, k=2) == 0.5
    assert top_k_accuracy(scores, refs, k=10) == 1.0
    out = accuracy_by_group(
        torch.tensor([0, 1, 1, 1]), torch.tensor([0, 1, 0, 0]), torch.tensor([-10, -10, 10, 10])
    )
    assert out == {-10: 1.0, 10: 0.0}


def test_regression_metrics():
    p, r = torch.tensor([1.0, 2.0, 4.0]), torch.tensor([1.0, 2.0, 2.0])
    assert rmse(p, r) == pytest.approx(math.sqrt(4 / 3))
    assert smape(r, r) == 0.0
    insample = torch.arange(10.0).view(1, 10)  # naive MAE = 1
    assert mase(torch.full((1, 3), 12.0), torch.tensor([[10.0, 11.0, 12.0]]), insample) == (
        pytest.approx(1.0)
    )
    with pytest.raises(ValueError):
        mase(p, r, torch.ones(1), seasonality=1)


def test_separation_metrics():
    ref = torch.randn(2, 2, 4000)
    mix = ref.sum(1)
    est = ref + 0.05 * torch.randn_like(ref)
    assert si_snr_improvement(est, ref, mix) > 15
    assert sdr(ref, ref) > 60
    noisy = ref[:, 0] + 0.5 * torch.randn(2, 4000)
    assert snr_improvement(ref[:, 0] + 0.05 * torch.randn(2, 4000), ref[:, 0], noisy) > 10


def test_map_1d():
    targets = [{"boxes": torch.tensor([[0, 10], [20, 30]]), "labels": torch.tensor([0, 1])}]
    perfect = [
        {
            "boxes": torch.tensor([[0, 10], [20, 30]]),
            "scores": torch.tensor([0.9, 0.8]),
            "labels": torch.tensor([0, 1]),
        }
    ]
    assert mean_average_precision_1d(perfect, targets) == pytest.approx(1.0)
    # duplicate detection of same GT: second is a false positive, AP still 1 (ranked lower)
    dup = [
        {
            "boxes": torch.tensor([[0, 10], [1, 10], [20, 30]]),
            "scores": torch.tensor([0.9, 0.5, 0.8]),
            "labels": torch.tensor([0, 0, 1]),
        }
    ]
    assert mean_average_precision_1d(dup, targets) == pytest.approx(1.0)
    miss = [
        {
            "boxes": torch.tensor([[50, 60]]),
            "scores": torch.tensor([0.9]),
            "labels": torch.tensor([0]),
        }
    ]
    assert mean_average_precision_1d(miss, targets) == 0.0
    assert mean_average_precision_1d(perfect, targets, iou_thresholds=(0.5, 0.75)) == pytest.approx(
        1.0
    )


def test_build_compute_metrics(mc):
    scores, refs = mc
    fn = build_compute_metrics("classification")
    out = fn(EvalPrediction(scores.argmax(-1), refs, scores.softmax(-1)))
    assert set(out) == {"accuracy", "f1_macro", "balanced_accuracy", "auroc"}
    out = fn(EvalPrediction(scores.argmax(-1), refs))  # no scores -> auroc skipped
    assert "auroc" not in out
    single = build_compute_metrics(metrics=["auroc"])
    res = single(EvalPrediction(torch.zeros(3), torch.zeros(3), torch.rand(3, 2)))
    assert math.isnan(res["auroc"])
    with pytest.raises(KeyError):
        build_compute_metrics(metrics=["nope"])
