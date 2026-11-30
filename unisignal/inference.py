"""High-level inference: model + preprocessing in one callable.

>>> pipe = unisignal.pipeline("./results/final")          # or a Hub repo id
>>> pipe(waveform)                                         # one signal
[{'label': 'dog_bark', 'score': 0.93}, ...]
>>> pipe([sig_a, sig_b, "clip.wav"], top_k=1)              # mixed inputs

`SignalPipeline` loads the model with `AutoModel` and, when present, the
``preprocessor.json`` written by `SignalTrainer` / `TransformPipeline.save`,
so inference applies exactly the transforms used in training. Inputs of
different lengths are length-sorted, padded per batch and (for models that
accept one) given an attention mask; outputs are returned in input order and
trimmed back to each input's length for sequence-to-sequence tasks.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F

from unisignal.core.signal import SignalData, SignalMetadata
from unisignal.transforms.pipeline import PIPELINE_NAME as PREPROCESSOR_NAME

logger = logging.getLogger(__name__)

SEQ2SEQ_KEYS = {"separation": "estimates", "denoising": "enhanced"}

InputLike = Union[torch.Tensor, np.ndarray, SignalData, str, Path]


def _resolve_device(device: Union[None, str, int, torch.device]) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(device, int):
        return torch.device("cpu") if device < 0 else torch.device(f"cuda:{device}")
    return torch.device(device)


class SignalPipeline:
    """Run a trained model end to end on raw signals.

    Args:
        model: a UniSignal model.
        preprocessor: callable applied to each input (tensor or `SignalData`)
            before batching, typically a `TransformPipeline`.
        device: ``None`` picks CUDA when available; ints follow the HF
            convention (-1 = CPU).
        batch_size: maximum signals per forward pass.
        sample_rate: assumed sample rate for raw tensors (audio files carry
            their own); forwarded to transforms through `SignalData`.
        dtype: run the model in this dtype (e.g. ``torch.float16`` on GPU).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        preprocessor: Optional[Callable] = None,
        device: Union[None, str, int, torch.device] = None,
        batch_size: int = 32,
        sample_rate: Optional[float] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.device = _resolve_device(device)
        self.dtype = dtype
        self.model = model.to(self.device, dtype=dtype).eval()
        self.preprocessor = preprocessor
        self.batch_size = batch_size
        self.sample_rate = sample_rate
        get_tag = getattr(model, "get_tag", None)
        self.task = get_tag("task", None) if get_tag else None
        if self.task is None:
            raise ValueError("model does not declare a 'task' tag")

    # ------------------------------------------------------------ loading
    @classmethod
    def from_pretrained(
        cls,
        pretrained: Union[str, Path],
        preprocessor: Union[None, bool, Callable] = None,
        device: Union[None, str, int, torch.device] = None,
        revision: Optional[str] = None,
        cache_dir: Optional[str] = None,
        token: Optional[str] = None,
        **kwargs: Any,
    ) -> SignalPipeline:
        """Load model (+ ``preprocessor.json`` if saved) from a dir or Hub repo.

        ``preprocessor=False`` skips the saved preprocessor; passing a callable
        overrides it.
        """
        from unisignal.hub.hub_mixin import resolve_pretrained_dir
        from unisignal.models import AutoModel
        from unisignal.transforms.pipeline import TransformPipeline

        directory = resolve_pretrained_dir(pretrained, revision, cache_dir, token)
        model = AutoModel.from_pretrained(directory)
        if preprocessor is None or preprocessor is True:
            path = directory / PREPROCESSOR_NAME
            preprocessor = TransformPipeline.load(path) if path.exists() else None
        elif preprocessor is False:
            preprocessor = None
        return cls(model, preprocessor=preprocessor, device=device, **kwargs)

    # ------------------------------------------------------------ helpers
    def _load(self, item: InputLike) -> Union[torch.Tensor, SignalData]:
        if isinstance(item, (str, Path)):
            from unisignal.data.io import load_audio

            waveform, sr = load_audio(item)
            return self._wrap(waveform, sr)
        if isinstance(item, np.ndarray):
            item = torch.from_numpy(np.ascontiguousarray(item))
        if isinstance(item, torch.Tensor):
            if self.sample_rate is not None:
                return self._wrap(item if item.dim() > 1 else item.unsqueeze(0), self.sample_rate)
            return item
        if isinstance(item, SignalData):
            return item
        raise TypeError(f"unsupported input type {type(item).__name__}")

    @staticmethod
    def _wrap(x: torch.Tensor, sample_rate: float) -> SignalData:
        meta = SignalMetadata(sample_rate=sample_rate, num_channels=x.shape[0])
        return SignalData(x, metadata=meta)

    def preprocess(self, item: InputLike) -> torch.Tensor:
        """One input -> model-ready tensor ``(C, T)`` (or ``(C, T, 2)`` for IQ)."""
        data = self._load(item)
        if self.preprocessor is not None:
            data = self.preprocessor(data)
        x = data.tensor if isinstance(data, SignalData) else data
        if not torch.is_complex(x):
            x = x.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return x

    @staticmethod
    def _time_dim(x: torch.Tensor) -> int:
        # (C, T, 2) interleaved IQ keeps time at dim 1; otherwise time is last
        return 1 if (x.dim() == 3 and x.shape[-1] == 2) else -1

    def _pad_batch(self, xs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        tdim = self._time_dim(xs[0])
        lengths = [x.shape[tdim] for x in xs]
        max_len = max(lengths)
        padded = []
        for x, n in zip(xs, lengths):
            if n < max_len:
                if tdim == 1:
                    x = F.pad(x, (0, 0, 0, max_len - n))
                else:
                    x = F.pad(x, (0, max_len - n))
            padded.append(x)
        batch = torch.stack(padded)
        mask = torch.arange(max_len).unsqueeze(0) < torch.tensor(lengths).unsqueeze(1)
        return batch, mask, lengths

    def _forward(self, batch: torch.Tensor, mask: torch.Tensor) -> dict[str, Any]:
        batch = batch.to(self.device, non_blocking=True)
        if self.dtype is not None and not torch.is_complex(batch):
            batch = batch.to(self.dtype)
        kwargs = {}
        if getattr(self.model, "_accepts_mask", False) and not bool(mask.all()):
            kwargs["attention_mask"] = mask.to(self.device)
        with torch.inference_mode():
            return self.model(batch, **kwargs)

    # ------------------------------------------------------------ outputs
    def _label(self, idx: int) -> Union[str, int]:
        names = getattr(self.model.config, "label_names", None)
        return names[idx] if names else idx

    def _format_classification(
        self, logits: torch.Tensor, top_k: Optional[int], threshold: float
    ) -> list[list[dict[str, Any]]]:
        multi = getattr(self.model, "is_multi_label", False)
        probs = (torch.sigmoid(logits) if multi else logits.softmax(-1)).float().cpu()
        results = []
        for row in probs:
            if multi and top_k is None:
                keep = (row > threshold).nonzero().flatten().tolist()
                keep.sort(key=lambda i: -row[i].item())
            else:
                k = min(top_k or row.numel(), row.numel())
                keep = row.topk(k).indices.tolist()
            results.append([{"label": self._label(i), "score": row[i].item()} for i in keep])
        return results

    # -------------------------------------------------------------- call
    def __call__(
        self,
        inputs: Union[InputLike, Sequence[InputLike]],
        top_k: Optional[int] = None,
        threshold: float = 0.5,
    ) -> Any:
        """Run inference.

        Args:
            inputs: one signal or a list. Signals are ``(T,)``/``(C, T)``
                tensors or arrays, `SignalData`, or audio file paths.
            top_k: classification only; number of labels per input. Defaults
                to all labels (single-label) or those above ``threshold``
                (multi-label).

        Returns:
            classification: list of ``{"label", "score"}`` dicts per input.
            forecasting: ``(C, prediction_length)`` tensor per input.
            separation / denoising: output tensor per input, trimmed to the
            input length.
            other tasks: the model's raw output dict per batch item.
            A single (non-list) input returns a single result.
        """
        single = not isinstance(inputs, (list, tuple))
        items = [inputs] if single else list(inputs)
        if not items:
            return []
        tensors = [self.preprocess(it) for it in items]
        results: list[Any] = [None] * len(tensors)
        for idx in self._batches(tensors):
            batch, mask, lengths = self._pad_batch([tensors[i] for i in idx])
            out = self._forward(batch, mask)
            for j, formatted in enumerate(self._postprocess(out, lengths, top_k, threshold)):
                results[idx[j]] = formatted
        return results[0] if single else results

    def _batches(self, tensors: list[torch.Tensor]) -> list[list[int]]:
        """Length-sorted index batches.

        Models that take an attention mask get padded mixed-length batches;
        for the rest, padding would leak into the output, so a batch only
        ever holds inputs of identical shape.
        """
        order = sorted(range(len(tensors)), key=lambda i: tuple(tensors[i].shape))
        can_pad = getattr(self.model, "_accepts_mask", False)
        batches: list[list[int]] = []
        for i in order:
            last = batches[-1] if batches else None
            if (
                last is not None
                and len(last) < self.batch_size
                and (can_pad or tensors[last[0]].shape == tensors[i].shape)
            ):
                last.append(i)
            else:
                batches.append([i])
        return batches

    def _postprocess(self, out, lengths, top_k, threshold) -> list[Any]:
        if self.task == "classification":
            return self._format_classification(out["logits"], top_k, threshold)
        if self.task == "forecasting":
            return list(out["predictions"].float().cpu())
        if self.task in SEQ2SEQ_KEYS:
            y = out[SEQ2SEQ_KEYS[self.task]].float().cpu()
            return [y[i, ..., :n] for i, n in enumerate(lengths)]
        return [
            {k: (v[i].cpu() if torch.is_tensor(v) and v.dim() else v) for k, v in out.items()}
            for i in range(len(lengths))
        ]

    def __repr__(self) -> str:
        return (
            f"SignalPipeline(model={type(self.model).__name__}, task={self.task!r}, "
            f"device={self.device}, preprocessor={self.preprocessor!r})"
        )


def pipeline(
    model: Union[str, Path, torch.nn.Module],
    preprocessor: Union[None, bool, Callable] = None,
    device: Union[None, str, int, torch.device] = None,
    **kwargs: Any,
) -> SignalPipeline:
    """Build a `SignalPipeline` from a path / Hub repo id or a model instance."""
    if isinstance(model, torch.nn.Module):
        return SignalPipeline(model, preprocessor=preprocessor or None, device=device, **kwargs)
    return SignalPipeline.from_pretrained(model, preprocessor=preprocessor, device=device, **kwargs)
