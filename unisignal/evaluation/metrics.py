"""Evaluation metrics for signal processing tasks.

All metrics take tensors (CPU or GPU) and return Python floats (or tensors
for per-class outputs). Classification metrics are computed from a single
``bincount``-based confusion matrix; AUROC uses a rank (Mann-Whitney)
formulation with proper tie handling, vectorized over classes.

Metrics are registered via ``@register_metric`` for discovery and for
`build_compute_metrics`.
"""

from __future__ import annotations

from typing import Optional

import torch

from unisignal.core.registry import register_metric
from unisignal.nn.losses import pinball

EPS = 1e-12

# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def _as_labels(x: torch.Tensor) -> torch.Tensor:
    """Accept class indices (N,) or scores/logits (N, C)."""
    x = torch.as_tensor(x)
    return x.argmax(dim=-1) if x.dim() > 1 else x.long()


def confusion_matrix(
    predictions: torch.Tensor, references: torch.Tensor, num_classes: Optional[int] = None
) -> torch.Tensor:
    """(num_classes, num_classes) counts; rows = true class, cols = predicted."""
    p, r = _as_labels(predictions).flatten(), _as_labels(references).flatten()
    if num_classes is None:
        num_classes = int(torch.maximum(p.max(), r.max()).item()) + 1 if p.numel() else 0
    idx = r * num_classes + p
    return torch.bincount(idx, minlength=num_classes * num_classes).view(num_classes, num_classes)


@register_metric(name="accuracy", domains=["all"], tasks=["classification"])
def accuracy(predictions: torch.Tensor, references: torch.Tensor) -> float:
    """Fraction of exact matches (indices or logits accepted)."""
    p, r = _as_labels(predictions), _as_labels(references)
    return (p == r).float().mean().item()


@register_metric(name="top5_accuracy", domains=["all"], tasks=["classification"], needs_scores=True)
def top_k_accuracy(scores: torch.Tensor, references: torch.Tensor, k: int = 5) -> float:
    k = min(k, scores.shape[-1])
    topk = scores.topk(k, dim=-1).indices
    return (topk == references.long().unsqueeze(-1)).any(-1).float().mean().item()


def _prf(cm: torch.Tensor):
    tp = cm.diag().double()
    fp = cm.sum(0).double() - tp
    fn = cm.sum(1).double() - tp
    precision = tp / (tp + fp).clamp_min(EPS)
    recall = tp / (tp + fn).clamp_min(EPS)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(EPS)
    present = (cm.sum(0) + cm.sum(1)) > 0  # labels in preds or refs (sklearn semantics)
    support = cm.sum(1).double()
    return precision, recall, f1, present, support, tp


def precision_recall_f1(
    predictions: torch.Tensor,
    references: torch.Tensor,
    average: Optional[str] = "macro",
    num_classes: Optional[int] = None,
):
    """Precision, recall and F1.

    ``average``: "macro" (unweighted over present labels), "weighted"
    (by support), "micro" (global counts) or ``None`` (per-class tensors).
    """
    cm = confusion_matrix(predictions, references, num_classes)
    precision, recall, f1, present, support, tp = _prf(cm)
    if average is None:
        return precision.float(), recall.float(), f1.float()
    if average == "micro":
        acc = (tp.sum() / cm.sum().clamp_min(1)).item()
        return acc, acc, acc
    if average == "macro":
        m = present
        return tuple(v[m].mean().item() if m.any() else 0.0 for v in (precision, recall, f1))
    if average == "weighted":
        w = support / support.sum().clamp_min(EPS)
        return tuple((v * w).sum().item() for v in (precision, recall, f1))
    raise ValueError("average must be 'macro', 'micro', 'weighted' or None")


@register_metric(name="f1_macro", domains=["all"], tasks=["classification"])
def f1_macro(predictions: torch.Tensor, references: torch.Tensor) -> float:
    """Macro-averaged F1 over labels present in predictions or references."""
    return precision_recall_f1(predictions, references, "macro")[2]


@register_metric(name="f1_weighted", domains=["all"], tasks=["classification"])
def f1_weighted(predictions: torch.Tensor, references: torch.Tensor) -> float:
    return precision_recall_f1(predictions, references, "weighted")[2]


@register_metric(name="balanced_accuracy", domains=["all"], tasks=["classification"])
def balanced_accuracy(predictions: torch.Tensor, references: torch.Tensor) -> float:
    """Mean per-class recall over classes present in the references."""
    cm = confusion_matrix(predictions, references)
    support = cm.sum(1)
    m = support > 0
    return (cm.diag()[m].double() / support[m].double()).mean().item()


def _rank_auc(scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Column-wise ROC AUC via average ranks (ties get mid-ranks).

    Args:
        scores, targets: (N, K); targets binary. Returns (K,) with NaN for
        columns lacking positives or negatives.
    """
    scores = scores.double()
    n = scores.shape[0]
    order = scores.argsort(dim=0)
    sorted_scores = scores.gather(0, order)
    # Mid-ranks for ties: for each run of equal values, average of positions.
    pos = torch.arange(1, n + 1, dtype=torch.float64, device=scores.device).unsqueeze(1)
    pos = pos.expand_as(sorted_scores)
    new_group = torch.ones_like(sorted_scores, dtype=torch.bool)
    new_group[1:] = sorted_scores[1:] != sorted_scores[:-1]
    group_id = new_group.long().cumsum(0) - 1  # (N, K)
    k = scores.shape[1]
    offsets = torch.arange(k, device=scores.device) * n
    flat_gid = (group_id + offsets).flatten()
    sums = torch.zeros(n * k, dtype=torch.float64, device=scores.device).index_add_(
        0, flat_gid, pos.flatten()
    )
    counts = torch.zeros(n * k, dtype=torch.float64, device=scores.device).index_add_(
        0, flat_gid, torch.ones_like(pos.flatten())
    )
    mid = (sums / counts.clamp_min(1))[flat_gid].view(n, k)
    ranks = torch.empty_like(mid).scatter_(0, order, mid)
    t = targets.double()
    n_pos = t.sum(0)
    n_neg = n - n_pos
    auc = ((ranks * t).sum(0) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    auc[(n_pos == 0) | (n_neg == 0)] = float("nan")
    return auc


@register_metric(name="auroc", domains=["all"], tasks=["classification"], needs_scores=True)
def auroc(scores: torch.Tensor, references: torch.Tensor, average: str = "macro") -> float:
    """ROC AUC for binary, multi-class (one-vs-rest) and multi-label inputs.

    Args:
        scores: (N,) binary scores, or (N, C) probabilities/logits.
        references: (N,) labels, or (N, C) multi-hot targets.
        average: "macro" (mean over classes with both outcomes) or "weighted".
    """
    scores = torch.as_tensor(scores)
    references = torch.as_tensor(references)
    if scores.dim() == 1:
        return _rank_auc(scores[:, None], references.view(-1, 1)).item()
    if references.dim() == 1:
        targets = torch.nn.functional.one_hot(references.long(), scores.shape[1])
    else:
        targets = references
    auc = _rank_auc(scores, targets)
    valid = ~torch.isnan(auc)
    if not valid.any():
        return float("nan")
    if average == "weighted":
        w = targets.double().sum(0)[valid]
        return (auc[valid] * w / w.sum()).sum().item()
    return auc[valid].mean().item()


def _average_precision_cols(scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    order = scores.argsort(dim=0, descending=True)
    t = targets.double().gather(0, order)
    tp = t.cumsum(0)
    ranks = torch.arange(1, t.shape[0] + 1, device=t.device, dtype=torch.float64).unsqueeze(1)
    precision = tp / ranks
    n_pos = t.sum(0)
    ap = (precision * t).sum(0) / n_pos.clamp_min(1)
    ap[n_pos == 0] = float("nan")
    return ap


@register_metric(name="average_precision", domains=["all"], tasks=["classification"],
                 needs_scores=True)  # fmt: skip
def average_precision(scores: torch.Tensor, references: torch.Tensor) -> float:
    """Macro average precision (area under PR curve, step interpolation)."""
    scores = torch.as_tensor(scores)
    if scores.dim() == 1:
        scores = scores[:, None]
        targets = torch.as_tensor(references).view(-1, 1)
    elif torch.as_tensor(references).dim() == 1:
        targets = torch.nn.functional.one_hot(torch.as_tensor(references).long(), scores.shape[1])
    else:
        targets = torch.as_tensor(references)
    ap = _average_precision_cols(scores, targets)
    return ap[~torch.isnan(ap)].mean().item() if (~torch.isnan(ap)).any() else float("nan")


@register_metric(name="multilabel_f1", domains=["all"], tasks=["classification"])
def multilabel_f1(
    predictions: torch.Tensor, references: torch.Tensor, average: str = "macro"
) -> float:
    """F1 for multi-hot predictions (N, C) vs targets (N, C)."""
    p, r = predictions.bool(), references.bool()
    tp = (p & r).sum(0).double()
    fp = (p & ~r).sum(0).double()
    fn = (~p & r).sum(0).double()
    if average == "micro":
        tp, fp, fn = tp.sum(), fp.sum(), fn.sum()
        return (2 * tp / (2 * tp + fp + fn).clamp_min(EPS)).item()
    f1 = 2 * tp / (2 * tp + fp + fn).clamp_min(EPS)
    return f1.mean().item()


@register_metric(name="hamming_loss", domains=["all"], tasks=["classification"])
def hamming_loss(predictions: torch.Tensor, references: torch.Tensor) -> float:
    return (predictions.bool() != references.bool()).float().mean().item()


def accuracy_by_group(
    predictions: torch.Tensor, references: torch.Tensor, groups: torch.Tensor
) -> dict[int, float]:
    """Accuracy per group value (e.g. per SNR for RF modulation recognition)."""
    p, r, g = _as_labels(predictions), _as_labels(references), torch.as_tensor(groups)
    correct = (p == r).double()
    uniq, inv = torch.unique(g, return_inverse=True)
    hits = torch.zeros(len(uniq), dtype=torch.float64).index_add_(0, inv, correct)
    count = torch.bincount(inv, minlength=len(uniq)).double()
    return {int(u): (h / c).item() for u, h, c in zip(uniq.tolist(), hits, count)}


# ---------------------------------------------------------------------------
# Regression / forecasting
# ---------------------------------------------------------------------------


@register_metric(name="mse", domains=["all"], tasks=["forecasting", "denoising"])
def mse(predictions: torch.Tensor, references: torch.Tensor) -> float:
    """Mean squared error."""
    return (predictions - references).pow(2).mean().item()


@register_metric(name="rmse", domains=["all"], tasks=["forecasting", "denoising"])
def rmse(predictions: torch.Tensor, references: torch.Tensor) -> float:
    return (predictions - references).pow(2).mean().sqrt().item()


@register_metric(name="mae", domains=["all"], tasks=["forecasting", "denoising"])
def mae(predictions: torch.Tensor, references: torch.Tensor) -> float:
    """Mean absolute error."""
    return (predictions - references).abs().mean().item()


@register_metric(name="smape", domains=["all"], tasks=["forecasting"])
def smape(predictions: torch.Tensor, references: torch.Tensor) -> float:
    """Symmetric MAPE in percent (0..200)."""
    denom = (predictions.abs() + references.abs()).clamp_min(EPS)
    return (200.0 * (predictions - references).abs() / denom).mean().item()


@register_metric(name="mase", domains=["all"], tasks=["forecasting"])
def mase(
    predictions: torch.Tensor,
    references: torch.Tensor,
    insample: torch.Tensor,
    seasonality: int = 1,
) -> float:
    """Mean absolute scaled error (Hyndman & Koehler, 2006).

    Scales the forecast MAE by the in-sample MAE of the seasonal naive
    forecast, per series. Shapes: predictions/references (..., H),
    insample (..., T) with T > seasonality.
    """
    if insample.shape[-1] <= seasonality:
        raise ValueError("insample must be longer than seasonality")
    naive = (insample[..., seasonality:] - insample[..., :-seasonality]).abs().mean(-1)
    err = (predictions - references).abs().mean(-1)
    return (err / naive.clamp_min(EPS)).mean().item()


# ---------------------------------------------------------------------------
# Probabilistic forecasting (quantile predictions with shape (..., Q))
# ---------------------------------------------------------------------------


@register_metric(name="wql", domains=["all"], tasks=["forecasting"],
                 needs_scores=True, needs_quantile_levels=True)  # fmt: skip
def weighted_quantile_loss(
    quantile_preds: torch.Tensor, references: torch.Tensor, quantile_levels
) -> float:
    """Weighted quantile loss (GluonTS ``mean_wQuantileLoss``, used by Chronos/TiRex).

    ``mean_q [ 2 sum |pinball_q| / sum |y| ]``: scale-free, 0 is perfect.
    """
    pin = pinball(quantile_preds.float(), references.float(), quantile_levels)
    per_q = 2 * pin.reshape(-1, pin.shape[-1]).sum(0) / references.abs().sum().clamp_min(EPS)
    return per_q.mean().item()


@register_metric(name="crps", domains=["all"], tasks=["forecasting"],
                 needs_scores=True, needs_quantile_levels=True)  # fmt: skip
def crps_quantile(quantile_preds: torch.Tensor, references: torch.Tensor, quantile_levels) -> float:
    """CRPS approximated from quantiles: ``mean_q 2 pinball_q`` (in data units)."""
    return (2 * pinball(quantile_preds.float(), references.float(), quantile_levels)).mean().item()


@register_metric(name="coverage", domains=["all"], tasks=["forecasting"],
                 needs_scores=True, needs_quantile_levels=True)  # fmt: skip
def interval_coverage(
    quantile_preds: torch.Tensor, references: torch.Tensor, quantile_levels
) -> float:
    """Fraction of targets inside ``[lowest, highest]`` predicted quantile.

    Compare with the nominal ``max(levels) - min(levels)`` (0.8 for 0.1..0.9).
    """
    lo, hi = quantile_preds[..., 0], quantile_preds[..., -1]
    return ((references >= lo) & (references <= hi)).float().mean().item()


# ---------------------------------------------------------------------------
# Separation / enhancement
# ---------------------------------------------------------------------------


def _si_snr_values(estimates: torch.Tensor, references: torch.Tensor) -> torch.Tensor:
    estimates = estimates - estimates.mean(dim=-1, keepdim=True)
    references = references - references.mean(dim=-1, keepdim=True)
    dot = (estimates * references).sum(dim=-1, keepdim=True)
    s_target = dot * references / (references.pow(2).sum(dim=-1, keepdim=True) + 1e-8)
    e_noise = estimates - s_target
    return 10 * torch.log10(s_target.pow(2).sum(-1) / (e_noise.pow(2).sum(-1) + 1e-8) + 1e-8)


@register_metric(name="si_snr", domains=["audio"], tasks=["separation", "denoising"])
def si_snr(estimates: torch.Tensor, references: torch.Tensor) -> float:
    """Scale-invariant SNR in dB (higher is better)."""
    return _si_snr_values(estimates, references).mean().item()


@register_metric(name="si_snr_improvement", domains=["audio"], tasks=["separation"])
def si_snr_improvement(
    estimates: torch.Tensor, references: torch.Tensor, mixture: torch.Tensor
) -> float:
    """SI-SNRi: SI-SNR of estimates minus SI-SNR of the unprocessed mixture.

    ``mixture`` is (batch, T) or (batch, 1, T) and is broadcast over sources.
    """
    if mixture.dim() == references.dim() - 1:
        mixture = mixture.unsqueeze(1)
    base = _si_snr_values(mixture.expand_as(references), references)
    return (_si_snr_values(estimates, references) - base).mean().item()


@register_metric(name="sdr", domains=["audio"], tasks=["separation", "denoising"])
def sdr(estimates: torch.Tensor, references: torch.Tensor) -> float:
    """Plain signal-to-distortion ratio (no scale invariance), dB."""
    num = references.pow(2).sum(-1)
    den = (references - estimates).pow(2).sum(-1).clamp_min(1e-8)
    return (10 * torch.log10(num / den + 1e-8)).mean().item()


@register_metric(name="snr", domains=["all"], tasks=["denoising"])
def snr(enhanced: torch.Tensor, clean: torch.Tensor) -> float:
    """Output SNR in dB of ``enhanced`` against ``clean``."""
    noise = enhanced - clean
    signal_power = clean.pow(2).sum(dim=-1)
    noise_power = noise.pow(2).sum(dim=-1) + 1e-8
    return (10 * torch.log10(signal_power / noise_power)).mean().item()


@register_metric(name="snr_improvement", domains=["all"], tasks=["denoising"])
def snr_improvement(enhanced: torch.Tensor, clean: torch.Tensor, noisy: torch.Tensor) -> float:
    """SNR(enhanced) - SNR(noisy), in dB."""
    return snr(enhanced, clean) - snr(noisy, clean)


@register_metric(name="pesq", domains=["audio"], tasks=["denoising"])
def pesq_score(
    enhanced: torch.Tensor, clean: torch.Tensor, sample_rate: int = 16000, mode: str = "wb"
) -> float:
    """Mean PESQ over the batch (requires the optional ``pesq`` package)."""
    from unisignal.core.imports import is_module_available

    if not is_module_available("pesq"):
        raise ImportError("pesq_score requires `pip install pesq`")
    from pesq import pesq

    e = enhanced.detach().reshape(-1, enhanced.shape[-1]).cpu().numpy()
    c = clean.detach().reshape(-1, clean.shape[-1]).cpu().numpy()
    return float(sum(pesq(sample_rate, ci, ei, mode) for ci, ei in zip(c, e)) / len(c))


@register_metric(name="stoi", domains=["audio"], tasks=["denoising"])
def stoi_score(
    enhanced: torch.Tensor, clean: torch.Tensor, sample_rate: int = 16000, extended: bool = False
) -> float:
    """Mean (E)STOI over the batch (requires the optional ``pystoi`` package)."""
    from unisignal.core.imports import is_module_available

    if not is_module_available("pystoi"):
        raise ImportError("stoi_score requires `pip install pystoi`")
    from pystoi import stoi

    e = enhanced.detach().reshape(-1, enhanced.shape[-1]).cpu().numpy()
    c = clean.detach().reshape(-1, clean.shape[-1]).cpu().numpy()
    return float(sum(stoi(ci, ei, sample_rate, extended) for ci, ei in zip(c, e)) / len(c))


# ---------------------------------------------------------------------------
# Detection (1D intervals)
# ---------------------------------------------------------------------------


def _ap_from_matches(scores: torch.Tensor, tp: torch.Tensor, n_gt: int) -> float:
    if n_gt == 0:
        return float("nan")
    if scores.numel() == 0:
        return 0.0
    order = scores.argsort(descending=True)
    tp = tp[order].double()
    ctp = tp.cumsum(0)
    precision = ctp / torch.arange(1, len(tp) + 1, dtype=torch.float64)
    recall = ctp / n_gt
    # All-point interpolation: precision envelope, integrate over recall steps.
    envelope = precision.flip(0).cummax(0).values.flip(0)
    prev = torch.cat([torch.zeros(1, dtype=torch.float64), recall[:-1]])
    return ((recall - prev) * envelope).sum().item()


@register_metric(name="map_1d", domains=["all"], tasks=["detection"])
def mean_average_precision_1d(
    detections: list[dict[str, torch.Tensor]],
    targets: list[dict[str, torch.Tensor]],
    iou_thresholds: tuple[float, ...] = (0.5,),
) -> float:
    """mAP for 1D interval detection, averaged over classes and IoU thresholds.

    Each detection dict has "boxes" (N, 2), "scores" (N,), "labels" (N,);
    each target dict has "boxes" (M, 2) and "labels" (M,). Matching is
    greedy by score, one detection per ground truth (COCO/VOC style).
    """
    from unisignal.base.detection import box_iou_1d

    classes = set()
    for t in targets:
        classes.update(t["labels"].tolist())
    aps = []
    for thr in iou_thresholds:
        for c in sorted(classes):
            all_scores, all_tp, n_gt = [], [], 0
            for det, tgt in zip(detections, targets):
                dm = det["labels"] == c
                gm = tgt["labels"] == c
                d_boxes, d_scores = det["boxes"][dm], det["scores"][dm]
                g_boxes = tgt["boxes"][gm]
                n_gt += len(g_boxes)
                tp = torch.zeros(len(d_boxes))
                if len(d_boxes) and len(g_boxes):
                    iou = box_iou_1d(d_boxes, g_boxes)
                    taken = torch.zeros(len(g_boxes), dtype=torch.bool)
                    for i in d_scores.argsort(descending=True).tolist():
                        cand = iou[i].clone()
                        cand[taken] = -1
                        j = int(cand.argmax())
                        if cand[j] >= thr:
                            taken[j] = True
                            tp[i] = 1
                all_scores.append(d_scores.float())
                all_tp.append(tp)
            ap = _ap_from_matches(torch.cat(all_scores), torch.cat(all_tp), n_gt)
            if ap == ap:  # not NaN
                aps.append(ap)
    return float(sum(aps) / len(aps)) if aps else 0.0
