"""Google Speech Commands v0.02 keyword spotting (Warden, 2018)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Union

import torch.nn.functional as F

from signalkit.core.registry import register_dataset
from signalkit.data.io import load_audio
from signalkit.data.signal_dataset import BaseSignalDataset
from signalkit.data.utils import download_and_extract

SPEECH_COMMANDS_URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
SAMPLE_RATE = 16000


@register_dataset("speech_commands", domains=["audio"], tasks=["classification"])
class SpeechCommandsDataset(BaseSignalDataset):
    """Speech Commands v2 (35 words), using the official validation/test lists.

    Clips are zero-padded to exactly one second (16,000 samples) unless
    ``pad_to_one_second=False``.
    """

    _tags = {
        "domain": "audio",
        "task": "classification",
        "num_classes": 35,
        "sample_rate": SAMPLE_RATE,
        "signal_length": SAMPLE_RATE,
    }

    def __init__(
        self,
        root: Union[str, Path],
        split: str = "train",
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        download: bool = False,
        pad_to_one_second: bool = True,
        return_signal_data: bool = False,
    ):
        if split not in ("train", "val", "test"):
            raise ValueError("split must be 'train', 'val' or 'test'")
        self.pad_to_one_second = pad_to_one_second
        super().__init__(root, split, transform, target_transform, download, return_signal_data)

    @property
    def data_dir(self) -> Path:
        nested = self.root / "SpeechCommands" / "speech_commands_v0.02"
        return nested if nested.exists() else self.root

    def _download(self):
        if (self.data_dir / "testing_list.txt").exists():
            return
        dest = self.root / "SpeechCommands" / "speech_commands_v0.02"
        download_and_extract(SPEECH_COMMANDS_URL, dest, remove_archive=True)

    def _read_list(self, name: str) -> set[str]:
        path = self.data_dir / name
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; pass download=True")
        return {ln.strip() for ln in path.read_text().splitlines() if ln.strip()}

    def _load_metadata(self):
        val = self._read_list("validation_list.txt")
        test = self._read_list("testing_list.txt")
        words = sorted(
            d.name for d in self.data_dir.iterdir() if d.is_dir() and not d.name.startswith("_")
        )
        self.classes = words
        index = {w: i for i, w in enumerate(words)}
        samples = []
        for word in words:
            for wav in sorted((self.data_dir / word).glob("*.wav")):
                rel = f"{word}/{wav.name}"
                in_split = (
                    rel in val
                    if self.split == "val"
                    else rel in test
                    if self.split == "test"
                    else rel not in val and rel not in test
                )
                if in_split:
                    samples.append((wav, index[word]))
        self.samples = samples
        self.set_tags(num_classes=len(words))

    def _load_sample(self, idx):
        path, label = self.samples[idx]
        x, _ = load_audio(path, mono=True)
        if self.pad_to_one_second and x.shape[-1] < SAMPLE_RATE:
            x = F.pad(x, (0, SAMPLE_RATE - x.shape[-1]))
        return x[..., :SAMPLE_RATE] if self.pad_to_one_second else x, label

    def get_labels(self):
        return [label for _, label in self.samples]
