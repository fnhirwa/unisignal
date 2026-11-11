"""Train a classifier end to end and serve it with `signalkit.pipeline`.

Runs on CPU in about a minute with synthetic data; swap in a real dataset
(e.g. `UCRDataset`, `PTBXLDataset`, `ESC50Dataset`) for real work.

    python examples/train_classifier.py --model inception_time --epochs 5
"""

import argparse

import torch

import signalkit
from signalkit.data import SyntheticSignalDataset
from signalkit.evaluation import build_compute_metrics
from signalkit.models import create, list_models
from signalkit.training import EarlyStoppingCallback, SignalTrainer, TrainingArguments
from signalkit.transforms import AddGaussianNoise, Normalize, TransformPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", default="inception_time", choices=list_models(task="classification")
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--output-dir", default="./results/example")
    args = parser.parse_args()

    # Preprocessing is saved with the model so inference matches training.
    preprocess = TransformPipeline([Normalize("zscore")])
    augment = TransformPipeline(
        [AddGaussianNoise(snr_range=(10.0, 30.0), p=0.5), Normalize("zscore")]
    )

    common = dict(num_classes=4, num_channels=2, length=256, noise_std=0.5)
    train_ds = SyntheticSignalDataset(num_samples=512, seed=0, transform=augment, **common)
    eval_ds = SyntheticSignalDataset(num_samples=128, seed=1, transform=preprocess, **common)

    kwargs = dict(num_classes=4, label_names=["slow", "medium", "fast", "faster"])
    if args.model not in ("ast", "ecapa_tdnn"):
        kwargs["in_channels"] = 2
    model = create(args.model, **kwargs)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        per_device_train_batch_size=32,
        learning_rate=3e-3,
        metric_for_best_model="f1_macro",
        mixed_precision="bf16"
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else None,
        overwrite_output_dir=True,
    )
    trainer = SignalTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        compute_metrics=build_compute_metrics("classification"),
        preprocessor=preprocess,
        callbacks=[EarlyStoppingCallback(patience=3, metric_name="f1_macro")],
    )
    trainer.train()
    print("eval:", trainer.evaluate())
    final_dir = trainer.save_model()

    # Inference: loads model + preprocessor.json from the saved directory.
    pipe = signalkit.pipeline(str(final_dir))
    sample = SyntheticSignalDataset(num_samples=1, seed=7, **common)[0]
    print("prediction:", pipe(sample["signal"], top_k=2), "true:", sample["labels"])


if __name__ == "__main__":
    main()
