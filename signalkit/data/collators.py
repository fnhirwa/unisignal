"""Batch collation for variable-length signals.

`SignalCollator` pads along the time axis with a single vectorized
``pad_sequence`` call, builds an attention mask, and collates every other
key in the sample dicts (labels, multi-hot targets, separation sources,
forecasting futures, detection target lists) generically.
"""

from __future__ import annotations

import numbers
from typing import Any, Optional, Sequence

import torch
from torch.nn.utils.rnn import pad_sequence

from signalkit.core.signal import SignalData

PADDING_STRATEGIES = ("longest", "max_length", "none")


def _to_tensor(x: Any) -> Any:
    if isinstance(x, SignalData):
        return x.tensor
    return x


def collate_values(values: list[Any]) -> Any:
    """Collate a list of per-sample values into a batch value.

    Numbers -> 1D tensor (int64 for ints, float32 for floats); same-shape
    tensors -> stacked; dicts -> dict of collated values; anything else
    (ragged tensors, detection target dicts with varying sizes, strings) is
    returned as a list.
    """
    first = values[0]
    if first is None:
        return None
    if isinstance(first, bool):
        return torch.tensor(values, dtype=torch.bool)
    if isinstance(first, numbers.Integral):
        return torch.tensor(values, dtype=torch.long)
    if isinstance(first, numbers.Real):
        return torch.tensor(values, dtype=torch.float32)
    if isinstance(first, torch.Tensor):
        if all(isinstance(v, torch.Tensor) and v.shape == first.shape for v in values):
            return torch.stack(values)
        return list(values)
    if isinstance(first, dict) and not any("boxes" in v for v in values if isinstance(v, dict)):
        return {k: collate_values([v[k] for v in values]) for k in first}
    return list(values)


class SignalCollator:
    """Collate variable-length signals into padded batches.

    Args:
        pad_value: value used for padding.
        max_length: truncate to this length; target length for "max_length".
        padding: "longest" pads to the longest item (capped by ``max_length``),
            "max_length" pads/truncates every batch to ``max_length``,
            "none" stacks directly (all items must share a shape).
        pad_to_multiple_of: round the padded length up to a multiple (useful
            for patch-based models and tensor-core friendly shapes).
        signal_key: name of the signal field in the sample dicts.
        time_dim: time axis of each *sample* tensor; ``None`` infers it
            (-2 for interleaved complex ``(C, T, 2)`` when ``complex_input``,
            else -1).
        complex_input: samples are interleaved complex ``(C, T, 2)``.
    """

    def __init__(
        self,
        pad_value: float = 0.0,
        max_length: Optional[int] = None,
        padding: str = "longest",
        pad_to_multiple_of: Optional[int] = None,
        signal_key: str = "signal",
        time_dim: Optional[int] = None,
        complex_input: bool = False,
    ):
        if padding not in PADDING_STRATEGIES:
            raise ValueError(f"padding must be one of {PADDING_STRATEGIES}")
        if padding == "max_length" and max_length is None:
            raise ValueError("padding='max_length' requires max_length")
        self.pad_value = pad_value
        self.max_length = max_length
        self.padding = padding
        self.pad_to_multiple_of = pad_to_multiple_of
        self.signal_key = signal_key
        self.time_dim = time_dim if time_dim is not None else (-2 if complex_input else -1)

    def _target_length(self, lengths: Sequence[int]) -> int:
        if self.padding == "max_length":
            target = self.max_length
        else:
            target = max(lengths)
            if self.max_length is not None:
                target = min(target, self.max_length)
        m = self.pad_to_multiple_of
        if m:
            target = -(-target // m) * m
        return target

    def _pad(self, signals: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        td = self.time_dim
        lengths = [s.shape[td] for s in signals]
        target = self._target_length(lengths)
        # Move time to the front so pad_sequence (C++ kernel) pads it.
        seqs = [s.movedim(td, 0)[:target] for s in signals]
        padded = pad_sequence(seqs, batch_first=True, padding_value=self.pad_value)
        if padded.shape[1] < target:
            extra = target - padded.shape[1]
            filler = padded.new_full((padded.shape[0], extra, *padded.shape[2:]), self.pad_value)
            padded = torch.cat([padded, filler], dim=1)
        # (B, T, ...) -> time back to its original position (offset by batch dim)
        dst = td if td < 0 else td + 1
        padded = padded.movedim(1, dst)
        clipped = torch.tensor([min(n, target) for n in lengths])
        mask = torch.arange(target).unsqueeze(0) < clipped.unsqueeze(1)
        return padded, mask, lengths

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        if not batch:
            raise ValueError("Cannot collate an empty batch")
        signals = [_to_tensor(item[self.signal_key]) for item in batch]
        out: dict[str, Any] = {}

        if self.padding == "none":
            out[self.signal_key] = torch.stack(signals)
        else:
            padded, mask, lengths = self._pad(signals)
            out[self.signal_key] = padded
            out["attention_mask"] = mask
            out["lengths"] = torch.tensor(lengths, dtype=torch.long)

        for key in batch[0]:
            if key == self.signal_key:
                continue
            out[key] = collate_values([item.get(key) for item in batch])
        return out


def default_collator(task: str = "classification", **kwargs) -> SignalCollator:
    """Collator with sensible settings for a task."""
    if task == "forecasting":
        return SignalCollator(padding="none", signal_key="past", **kwargs)
    if task == "separation":
        return SignalCollator(padding="none", signal_key="mixture", **kwargs)
    if task == "denoising":
        return SignalCollator(padding="none", signal_key="noisy", **kwargs)
    return SignalCollator(**kwargs)
