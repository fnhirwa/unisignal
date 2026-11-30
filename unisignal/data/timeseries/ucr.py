"""UCR (univariate) / UEA (multivariate) time-series classification archives.

Supports both on-disk formats:

* ``{root}/{name}/{name}_{TRAIN|TEST}.ts``  (sktime/aeon ``.ts``; uni- and
  multivariate, equal or unequal length) -- the format served by
  timeseriesclassification.com and fetched by ``download=True``;
* ``{root}/{name}/{name}_{TRAIN|TEST}.tsv`` (UCR 2018 archive; univariate,
  label in the first column, NaN-padded for unequal length).

String/number class labels are mapped to ``0..K-1`` in sorted order using the
labels of *both* splits, so train/test indices always agree.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np
import torch

from unisignal.core.registry import register_dataset
from unisignal.data.signal_dataset import BaseSignalDataset
from unisignal.data.utils import download_and_extract

TSC_URL = "https://www.timeseriesclassification.com/aeon-toolkit/{name}.zip"


def _parse_value(tok: str) -> float:
    tok = tok.strip()
    return math.nan if tok in ("?", "NaN", "nan", "") else float(tok)


def load_ts_file(path: Union[str, Path]) -> tuple[list[np.ndarray], list[str], dict[str, Any]]:
    """Parse a ``.ts`` file into (series list of (dims, len) arrays, labels, header)."""
    header: dict[str, Any] = {}
    series: list[np.ndarray] = []
    labels: list[str] = []
    in_data = False
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if not in_data:
                if line.lower().startswith("@data"):
                    in_data = True
                    continue
                if line.startswith("@"):
                    key, _, value = line[1:].partition(" ")
                    key = key.lower()
                    if key == "classlabel":
                        parts = value.split()
                        header["classlabel"] = parts[0].lower() == "true"
                        header["class_values"] = parts[1:]
                    else:
                        header[key] = value.strip()
                continue
            if header.get("timestamps", "false").lower() == "true":
                raise NotImplementedError(".ts files with timestamps are not supported")
            dims = line.split(":")
            has_label = header.get("classlabel", True)
            if has_label:
                labels.append(dims[-1].strip())
                dims = dims[:-1]
            arr = [np.array([_parse_value(t) for t in d.split(",")], np.float32) for d in dims]
            length = max(len(a) for a in arr)
            out = np.full((len(arr), length), np.nan, np.float32)
            for i, a in enumerate(arr):
                out[i, : len(a)] = a
            series.append(out)
    if not in_data:
        raise ValueError(f"{path}: no @data section")
    return series, labels, header


def load_ucr_tsv(path: Union[str, Path]) -> tuple[list[np.ndarray], list[str]]:
    data = np.loadtxt(path, delimiter="\t", dtype=np.float64, ndmin=2)
    labels = [str(int(v)) if float(v).is_integer() else str(v) for v in data[:, 0]]
    series = [row[None, :].astype(np.float32) for row in data[:, 1:]]
    return series, labels


def _trim_trailing_nan(x: np.ndarray) -> np.ndarray:
    valid = ~np.isnan(x).all(axis=0)
    if valid.all():
        return x
    last = int(np.flatnonzero(valid)[-1]) + 1 if valid.any() else 1
    return x[:, :last]


def _sort_labels(values: set[str]) -> list[str]:
    try:
        return sorted(values, key=float)
    except ValueError:
        return sorted(values)


@register_dataset("ucr", domains=["general"], tasks=["classification"])
class UCRDataset(BaseSignalDataset):
    """A dataset from the UCR/UEA archives.

    Args:
        root: directory containing ``{name}/``.
        name: dataset name, e.g. ``"ECG200"`` or ``"BasicMotions"``.
        split: ``"train"`` or ``"test"``.
        nan_to_num: replace interior missing values by this value; trailing
            NaN padding (unequal length) is always trimmed.
    """

    _tags = {"domain": "general", "task": "classification"}

    def __init__(
        self,
        root: Union[str, Path],
        name: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        download: bool = False,
        nan_to_num: float = 0.0,
        return_signal_data: bool = False,
    ):
        if split not in ("train", "test"):
            raise ValueError("split must be 'train' or 'test'")
        self.name = name
        self.nan_to_num = nan_to_num
        super().__init__(root, split, transform, target_transform, download, return_signal_data)

    @property
    def dataset_dir(self) -> Path:
        return self.root / self.name

    def _file(self, split: str) -> Path:
        for ext in (".ts", ".tsv"):
            p = self.dataset_dir / f"{self.name}_{split.upper()}{ext}"
            if p.exists():
                return p
        raise FileNotFoundError(
            f"{self.name}_{split.upper()}.ts/.tsv not found in {self.dataset_dir}; "
            "pass download=True"
        )

    def _download(self):
        if any(self.dataset_dir.glob(f"{self.name}_TRAIN.*")):
            return
        download_and_extract(TSC_URL.format(name=self.name), self.dataset_dir, remove_archive=True)

    @staticmethod
    def _read(path: Path) -> tuple[list[np.ndarray], list[str], list[str]]:
        if path.suffix == ".ts":
            series, labels, header = load_ts_file(path)
            return series, labels, header.get("class_values") or []
        series, labels = load_ucr_tsv(path)
        return series, labels, []

    def _load_metadata(self):
        series, labels, declared = self._read(self._file(self.split))
        other = "test" if self.split == "train" else "train"
        all_labels = set(labels) | set(declared)
        try:
            all_labels |= set(self._read(self._file(other))[1])
        except FileNotFoundError:
            pass
        self.classes = _sort_labels(all_labels)
        index = {c: i for i, c in enumerate(self.classes)}
        self._series = [
            torch.from_numpy(np.nan_to_num(_trim_trailing_nan(s), nan=self.nan_to_num))
            for s in series
        ]
        self._labels = [index[lab] for lab in labels]
        self.samples = list(range(len(self._series)))
        lengths = {s.shape[-1] for s in self._series}
        self.set_tags(
            num_classes=len(self.classes),
            signal_length=lengths.pop() if len(lengths) == 1 else None,
        )

    @property
    def num_channels(self) -> int:
        return int(self._series[0].shape[0]) if self._series else 0

    def _load_sample(self, idx):
        return self._series[idx], self._labels[idx]

    def get_labels(self):
        return list(self._labels)


UEADataset = UCRDataset
