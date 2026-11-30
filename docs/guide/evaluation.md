# Evaluation

Metrics are plain functions over tensors, registered by name. Classification
metrics take class predictions or scores and are tested against
scikit-learn for parity:

```python
import torch
from unisignal.evaluation import accuracy, auroc, balanced_accuracy, f1_macro

y_true = torch.tensor([0, 1, 2, 2, 1, 0])
y_pred = torch.tensor([0, 2, 2, 2, 1, 0])
scores = torch.softmax(torch.randn(6, 3), dim=-1)
print(accuracy(y_pred, y_true), f1_macro(y_pred, y_true), balanced_accuracy(y_pred, y_true))
print(auroc(scores, y_true))
```

| Task | Metrics |
|---|---|
| classification | `accuracy`, `top_k_accuracy`, `precision_recall_f1`, `f1_macro`, `f1_weighted`, `balanced_accuracy`, `auroc`, `average_precision`, `confusion_matrix`, `accuracy_by_group` |
| multi-label | `multilabel_f1`, `hamming_loss`, `auroc`, `average_precision` |
| forecasting / regression | `mse`, `rmse`, `mae`, `smape`, `mase` |
| separation / denoising | `si_snr`, `si_snr_improvement`, `sdr`, `snr`, `snr_improvement`, `pesq_score`\*, `stoi_score`\* |
| detection | `mean_average_precision_1d` |

\* `pesq_score` needs the `pesq` package and `stoi_score` needs `pystoi`.

## With the trainer

[`build_compute_metrics`][unisignal.evaluation.compute.build_compute_metrics]
turns metric names into a `compute_metrics` function. The trainer calls it
with an [`EvalPrediction`][unisignal.evaluation.compute.EvalPrediction].
Metrics that need probabilities (AUROC, AP) receive `scores`; the others
receive `predictions`.

```python
from unisignal.evaluation import DEFAULT_METRICS, build_compute_metrics

print(DEFAULT_METRICS["classification"])
compute = build_compute_metrics("classification", metrics=["accuracy", "f1_macro"])
```

You can also write your own function:

```python
from unisignal.evaluation import accuracy, accuracy_by_group

def compute_metrics(p):
    out = {"accuracy": accuracy(p.predictions, p.label_ids)}
    if "snr" in p.extras:   # e.g. RadioML: accuracy per SNR
        out.update({f"acc@{k}dB": v for k, v in accuracy_by_group(p.predictions, p.label_ids, p.extras["snr"]).items()})
    return out
```
