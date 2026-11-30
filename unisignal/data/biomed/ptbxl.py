"""PTB-XL 12-lead ECG dataset (Wagner et al., Scientific Data 2020).

21,799 10-second records at 100 Hz (``records100``) or 500 Hz
(``records500``). Labels are multi-hot over SCP statement groups; the
standard benchmark split uses ``strat_fold`` 1-8 / 9 / 10 for
train / val / test.
"""

from __future__ import annotations

import ast
import csv
from pathlib import Path
from typing import Callable, Optional, Union

import torch

from unisignal.core.registry import register_dataset
from unisignal.data.io import read_wfdb
from unisignal.data.signal_dataset import BaseSignalDataset
from unisignal.data.utils import download_and_extract

PTBXL_URL = (
    "https://physionet.org/static/published-projects/ptb-xl/"
    "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip"
)
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SPLIT_FOLDS = {"train": set(range(1, 9)), "val": {9}, "test": {10}}
TASKS = ("superdiagnostic", "diagnostic", "form", "rhythm", "all")


@register_dataset("ptbxl", domains=["biomedical"], tasks=["classification"])
class PTBXLDataset(BaseSignalDataset):
    """PTB-XL loader with multi-hot labels.

    Args:
        root: directory containing ``ptbxl_database.csv`` (searched one
            level down as well, to accept the extracted PhysioNet folder).
        sampling_rate: 100 or 500.
        task: label space -- ``"superdiagnostic"`` (5 classes: CD, HYP, MI,
            NORM, STTC), ``"diagnostic"``, ``"form"``, ``"rhythm"``, ``"all"``.
        drop_unlabeled: drop records with no label in the chosen space
            (standard practice for the benchmark).
        min_likelihood: minimum SCP statement likelihood to count as present.
    """

    _tags = {
        "domain": "biomedical",
        "task": "classification",
        "signal_length": 1000,
        "sample_rate": 100,
    }

    def __init__(
        self,
        root: Union[str, Path],
        split: str = "train",
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        download: bool = False,
        sampling_rate: int = 100,
        task: str = "superdiagnostic",
        drop_unlabeled: bool = True,
        min_likelihood: float = 0.0,
        return_signal_data: bool = False,
    ):
        if split not in SPLIT_FOLDS:
            raise ValueError("split must be 'train', 'val' or 'test'")
        if sampling_rate not in (100, 500):
            raise ValueError("sampling_rate must be 100 or 500")
        if task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}")
        self.sampling_rate = sampling_rate
        self.task = task
        self.drop_unlabeled = drop_unlabeled
        self.min_likelihood = min_likelihood
        super().__init__(root, split, transform, target_transform, download, return_signal_data)
        self.set_tags(sample_rate=sampling_rate, signal_length=10 * sampling_rate)

    @property
    def base_dir(self) -> Path:
        if (self.root / "ptbxl_database.csv").exists():
            return self.root
        for child in self.root.iterdir() if self.root.exists() else []:
            if (child / "ptbxl_database.csv").exists():
                return child
        return self.root

    def _download(self):
        if (self.base_dir / "ptbxl_database.csv").exists():
            return
        download_and_extract(PTBXL_URL, self.root, filename="ptbxl.zip", remove_archive=True)

    def _statement_map(self) -> dict[str, list[str]]:
        """SCP code -> label names in the chosen label space."""
        path = self.base_dir / "scp_statements.csv"
        mapping: dict[str, list[str]] = {}
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                code = row.get("") or row.get("Unnamed: 0") or next(iter(row.values()))
                flag = lambda k: str(row.get(k, "")).strip() in ("1", "1.0")  # noqa: E731
                if self.task == "superdiagnostic":
                    if flag("diagnostic") and row.get("diagnostic_class"):
                        mapping[code] = [row["diagnostic_class"]]
                elif self.task in ("diagnostic", "form", "rhythm"):
                    if flag(self.task):
                        mapping[code] = [code]
                else:
                    mapping[code] = [code]
        return mapping

    def _load_metadata(self):
        db = self.base_dir / "ptbxl_database.csv"
        if not db.exists():
            raise FileNotFoundError(f"{db} not found; pass download=True")
        stmap = self._statement_map()
        self.classes = sorted({c for v in stmap.values() for c in v})
        index = {c: i for i, c in enumerate(self.classes)}
        folds = SPLIT_FOLDS[self.split]
        col = "filename_lr" if self.sampling_rate == 100 else "filename_hr"
        samples = []
        with open(db, newline="") as f:
            for row in csv.DictReader(f):
                if int(float(row["strat_fold"])) not in folds:
                    continue
                codes = ast.literal_eval(row["scp_codes"])  # safe: literals only
                target = torch.zeros(len(self.classes))
                for code, likelihood in codes.items():
                    if code in stmap and float(likelihood) >= self.min_likelihood:
                        for c in stmap[code]:
                            target[index[c]] = 1.0
                if self.drop_unlabeled and target.sum() == 0:
                    continue
                samples.append((int(float(row["ecg_id"])), row[col], target))
        self.samples = samples
        self.set_tags(num_classes=len(self.classes))

    def _load_sample(self, idx):
        _, rel, target = self.samples[idx]
        x, _ = read_wfdb(self.base_dir / rel)
        return x, target.clone()

    def get_labels(self):
        return [t for _, _, t in self.samples]

    def pos_weight(self) -> torch.Tensor:
        """``neg/pos`` per class for ``BCEWithLogitsLoss(pos_weight=...)``."""
        y = torch.stack(self.get_labels())
        pos = y.sum(0).clamp_min(1.0)
        return (len(y) - pos) / pos
