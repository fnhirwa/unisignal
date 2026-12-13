"""Parameter-efficient adaptation of pretrained models.

* `apply_lora` swaps selected ``nn.Linear`` layers for `LoRALinear`
  (``W x + (alpha / r) B A x`` with ``B = 0`` at start, so the adapted model
  initially equals the pretrained one) and freezes everything else.
* `merge_lora` folds the adapters back into plain ``nn.Linear`` layers, so the
  result saves, loads and runs like the original architecture.
* `freeze_backbone` keeps only named parts trainable (linear probing / head
  tuning).

Typical use::

    model = PatchRecurrentForecaster.from_pretrained(path)
    apply_lora(model, targets=["*.mixer.*"], rank=8, trainable=["head"])
    trainer.train()
    merge_lora(model).save_pretrained("adapted")
"""

from __future__ import annotations

import fnmatch
import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "LoRALinear",
    "apply_lora",
    "merge_lora",
    "lora_state_dict",
    "load_lora_state_dict",
    "freeze_backbone",
    "count_parameters",
]


class LoRALinear(nn.Module):
    """A frozen ``nn.Linear`` plus a trainable low-rank update.

    Args:
        base: the layer to adapt (its parameters are frozen).
        rank: update rank ``r``.
        alpha: scaling numerator; the update is scaled by ``alpha / r``.
        dropout: dropout on the adapter input.
    """

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.rank, self.scaling = rank, alpha / rank
        w = base.weight
        self.lora_a = nn.Parameter(
            torch.empty(rank, base.in_features, device=w.device, dtype=w.dtype)
        )
        self.lora_b = nn.Parameter(
            torch.zeros(base.out_features, rank, device=w.device, dtype=w.dtype)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    @property
    def weight(self) -> torch.Tensor:
        """The effective (merged) weight."""
        return self.base.weight + self.scaling * (self.lora_b @ self.lora_a)

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = F.linear(F.linear(self.drop(x), self.lora_a), self.lora_b)
        return self.base(x) + self.scaling * update

    def merge(self) -> nn.Linear:
        """A plain ``nn.Linear`` computing the same function (no dropout)."""
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        with torch.no_grad():
            merged.weight.copy_(self.weight)
            if self.base.bias is not None:
                merged.bias.copy_(self.base.bias)
        return merged

    def extra_repr(self) -> str:
        return f"rank={self.rank}, scaling={self.scaling:g}"


def _matches(name: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatchcase(name, p) or p == name for p in patterns)


def freeze_backbone(model: nn.Module, trainable: Sequence[str] = ()) -> int:
    """Freeze all parameters except those under modules/params matching ``trainable``.

    Patterns are glob-style on qualified names (``"head"``, ``"blocks.3.*"``);
    a pattern matching a module name unfreezes everything below it.
    Returns the number of trainable parameters.
    """
    for name, p in model.named_parameters():
        parts = name.split(".")
        prefixes = [".".join(parts[:i]) for i in range(1, len(parts) + 1)]
        p.requires_grad_(any(_matches(pre, trainable) for pre in prefixes))
    return count_parameters(model, trainable_only=True)


def apply_lora(
    model: nn.Module,
    targets: Sequence[str] = ("*",),
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    trainable: Sequence[str] = (),
    exclude: Sequence[str] = (),
) -> list[str]:
    """Wrap matching ``nn.Linear`` modules with `LoRALinear`, in place.

    Args:
        model: model to adapt.
        targets: glob patterns on qualified module names to adapt.
        rank: adapter rank (see `LoRALinear`).
        alpha: adapter scaling numerator.
        dropout: dropout on the adapter input.
        trainable: extra modules kept fully trainable (e.g. a new head).
        exclude: patterns never adapted (applied after ``targets``).

    Returns:
        The qualified names of the adapted layers.
    """
    adapted = {n for n, m in model.named_modules() if isinstance(m, LoRALinear)}
    chosen = [
        name
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear)
        and name
        and name.rpartition(".")[0] not in adapted  # never wrap an adapter's base
        and _matches(name, targets)
        and not _matches(name, exclude)
        and not _matches(name, trainable)
    ]
    if not chosen:
        raise ValueError(f"no nn.Linear layers match {list(targets)}")
    freeze_backbone(model, [*trainable, *(f"{n}.lora_*" for n in adapted)])
    for name in chosen:
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, LoRALinear(getattr(parent, attr), rank, alpha, dropout))
    return chosen


def merge_lora(model: nn.Module) -> nn.Module:
    """Replace every `LoRALinear` with its merged ``nn.Linear`` (in place).

    Trainability of the merged layers follows the adapters (trainable).
    """
    for name, mod in list(model.named_modules()):
        if isinstance(mod, LoRALinear):
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, mod.merge())
    return model


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Only the adapter weights (and any other trainable parameters)."""
    return {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if p.requires_grad or name.endswith(("lora_a", "lora_b"))
    }


def load_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Load weights saved by `lora_state_dict` into an identically adapted model."""
    params = dict(model.named_parameters())
    unknown = sorted(set(state) - set(params))
    if unknown:
        raise KeyError(f"unexpected keys: {unknown}")
    with torch.no_grad():
        for name, value in state.items():
            params[name].copy_(value)


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
