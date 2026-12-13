"""Pretrain a TiRex-style forecasting foundation model on synthetic data.

Trains `PatchRecurrentForecaster` on `SyntheticForecastingDataset`
(GP kernels, structural series and signal-like oscillations with TSMixup,
random scales, missing values and short contexts), then reports zero-shot
quality on held-out synthetic series against the naive forecast.

    # ~minutes on a laptop GPU; scale --steps / --d-model / --n-layers up for real use
    python examples/pretrain_forecaster.py --steps 3000 --output-dir checkpoints/prf-small

    # smoke test (CPU, seconds)
    python examples/pretrain_forecaster.py --steps 20 --d-model 32 --n-layers 1 --batch-size 16

The saved directory loads with ``AutoModel.from_pretrained`` and can be
pushed with ``model.push_to_hub`` and registered via
``unisignal.foundation.register_pretrained``.
"""

import argparse
import json
import logging

import torch

from unisignal.evaluation import build_compute_metrics
from unisignal.evaluation.metrics import weighted_quantile_loss
from unisignal.foundation import SyntheticForecastingDataset
from unisignal.models import PatchRecurrentForecaster, PatchRecurrentForecasterConfig
from unisignal.nn.recurrent import MIXERS
from unisignal.training import SignalTrainer, TrainingArguments


def naive_wql(dataset) -> float:
    """WQL of repeating the last observed value (all quantiles equal)."""
    preds, refs = [], []
    for item in dataset:
        past, future = item["past"], item["future"]
        last = past[..., ~torch.isnan(past[0])][..., -1:]
        preds.append(last.expand_as(future))
        refs.append(future)
    pred, ref = torch.stack(preds), torch.stack(refs)
    return weighted_quantile_loss(pred.unsqueeze(-1), ref, [0.5])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--context-length", type=int, default=512)
    p.add_argument("--prediction-length", type=int, default=64)
    p.add_argument("--patch-size", type=int, default=32)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--mixer", default="slstm", choices=sorted(MIXERS))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--eval-samples", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default="checkpoints/patch-recurrent")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    config = PatchRecurrentForecasterConfig(
        context_length=args.context_length,
        prediction_length=args.prediction_length,
        patch_size=args.patch_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        mixer=args.mixer,
    )
    model = PatchRecurrentForecaster(config)
    print(f"parameters: {model.num_parameters() / 1e6:.2f}M")

    lengths = dict(context_length=args.context_length, prediction_length=args.prediction_length)
    train_ds = SyntheticForecastingDataset(args.steps * args.batch_size, seed=args.seed, **lengths)
    eval_ds = SyntheticForecastingDataset(
        args.eval_samples,
        seed=args.seed + 10_000,
        missing_prob=0.0,
        short_context_prob=0.0,
        **lengths,
    )
    use_cuda = torch.cuda.is_available()
    bf16 = use_cuda and torch.cuda.is_bf16_supported()
    eval_every = max(1, args.steps // 6)
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        max_steps=args.steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=256,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        mixed_precision="bf16" if bf16 else None,
        dataloader_num_workers=args.workers,
        dataloader_persistent_workers=args.workers > 0,
        eval_strategy="steps",
        eval_steps=eval_every,
        save_strategy="steps",
        save_steps=eval_every,
        save_total_limit=2,
        metric_for_best_model="wql",
        logging_steps=max(1, args.steps // 30),
        disable_tqdm=False,
        seed=args.seed,
    )
    trainer = SignalTrainer(
        model,
        training_args,
        train_ds,
        eval_ds,
        compute_metrics=build_compute_metrics("forecasting"),
    )
    trainer.train()
    metrics = trainer.evaluate()
    metrics["naive_wql"] = naive_wql(eval_ds)
    final_dir = trainer.save_model()
    print(json.dumps({k: round(v, 4) for k, v in metrics.items()}, indent=2))
    print(f"saved to {final_dir}")


if __name__ == "__main__":
    main()
