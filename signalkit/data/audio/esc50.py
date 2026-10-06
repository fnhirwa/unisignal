"""ESC-50 environmental sound classification (Piczak, 2015).

2,000 five-second clips at 44.1 kHz in 50 classes, pre-arranged in 5 folds.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

from signalkit.core.registry import register_dataset
from signalkit.data.io import load_audio
from signalkit.data.signal_dataset import BaseSignalDataset
from signalkit.data.utils import download_and_extract

ESC50_URL = "https://github.com/karolpiczak/ESC-50/archive/master.zip"


@register_dataset("esc50", domains=["audio"], tasks=["classification"])
class ESC50Dataset(BaseSignalDataset):
    """ESC-50 loader.

    Args:
        root: directory containing ``ESC-50-master/`` (or the extracted
            folder contents directly).
        split: ``"train"`` (all folds except ``test_fold``) or ``"test"``.
        folds: explicit folds to use; overrides ``split``.
        esc10: restrict to the 10-class ESC-10 subset.
    """

    _tags = {
        "domain": "audio",
        "task": "classification",
        "num_classes": 50,
        "sample_rate": 44100,
        "signal_length": 220500,
    }

    def __init__(
        self,
        root: Union[str, Path],
        split: str = "train",
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        download: bool = False,
        test_fold: int = 5,
        folds: Optional[Sequence[int]] = None,
        esc10: bool = False,
        mono: bool = True,
        return_signal_data: bool = False,
    ):
        if split not in ("train", "test"):
            raise ValueError("split must be 'train' or 'test'")
        self.test_fold = test_fold
        self.folds = list(folds) if folds is not None else None
        self.esc10 = esc10
        self.mono = mono
        super().__init__(root, split, transform, target_transform, download, return_signal_data)

    @property
    def base_dir(self) -> Path:
        nested = self.root / "ESC-50-master"
        return nested if nested.exists() else self.root

    def _download(self):
        if (self.base_dir / "meta" / "esc50.csv").exists():
            return
        download_and_extract(
            ESC50_URL, self.root, filename="ESC-50-master.zip", remove_archive=True
        )

    def _load_metadata(self):
        meta = self.base_dir / "meta" / "esc50.csv"
        if not meta.exists():
            raise FileNotFoundError(f"{meta} not found; pass download=True")
        folds = self.folds
        if folds is None:
            folds = (
                [self.test_fold]
                if self.split == "test"
                else [f for f in range(1, 6) if f != self.test_fold]
            )
        with open(meta, newline="") as f:
            rows = list(csv.DictReader(f))
        names = {int(r["target"]): r["category"] for r in rows}
        if self.esc10:
            rows = [r for r in rows if r["esc10"].lower() == "true"]
            targets = sorted({int(r["target"]) for r in rows})
            remap = {t: i for i, t in enumerate(targets)}
            self.classes = [names[t] for t in targets]
        else:
            remap = {t: t for t in names}
            self.classes = [names[t] for t in sorted(names)]
        self.samples = [
            (self.base_dir / "audio" / r["filename"], remap[int(r["target"])])
            for r in rows
            if int(r["fold"]) in folds
        ]
        self.set_tags(num_classes=len(self.classes))

    def _load_sample(self, idx):
        path, label = self.samples[idx]
        x, _ = load_audio(path, mono=self.mono)
        return x, label

    def get_labels(self):
        return [label for _, label in self.samples]
