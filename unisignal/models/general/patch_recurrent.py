"""Patch-recurrent probabilistic forecaster (TiRex-style foundation model).

Inspired by TiRex (Auer et al., 2025, arXiv:2505.23719): a decoder-only
xLSTM over patches that predicts quantiles of the next patch, trained so it
can forecast several patches ahead in one pass.

* Channel independent: every channel is a separate univariate series, so a
  pretrained model applies to any number of channels.
* Instance normalisation with NaN-aware mean/std of the observed context.
* Each patch is embedded together with its missing-value mask, so NaN
  (missing data, left padding of short contexts, masked patches) is a
  first-class input.
* Backbone: `RecurrentStack` (sLSTM by default, as TiRex; any mixer or a
  hybrid list works).
* Head: quantiles of the next patch, trained with the pinball loss at every
  position (teacher forcing over context + future).
* Contiguous Patch Masking (CPM): during training random spans of input
  patches are replaced by "all missing" patches while targets stay the true
  next patches. At inference ``k - 1`` masked patches are appended after the
  context and all ``k`` future patches are read from one forward pass, with
  no error-compounding autoregressive feedback (``inference="masked"``).
  ``inference="autoregressive"`` instead feeds the median back, reusing the
  recurrent state so each extra patch costs one step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from unisignal.base.forecasting import BaseSignalForecaster
from unisignal.core.config import ForecastingConfig
from unisignal.core.registry import register_model
from unisignal.foundation.base import FoundationForecasterMixin, interpolate_quantiles
from unisignal.nn.losses import quantile_loss
from unisignal.nn.recurrent import MIXERS, RecurrentStack

__all__ = ["PatchRecurrentForecaster", "PatchRecurrentForecasterConfig"]


@dataclass
class PatchRecurrentForecasterConfig(ForecastingConfig):
    """Config for `PatchRecurrentForecaster`.

    Attributes:
        context_length: context fed to the model (shorter contexts are
            NaN-padded, longer ones truncated by `forecast`).
        prediction_length: horizon of one forward pass.
        patch_size: samples per patch (token).
        d_model: hidden width.
        n_layers: recurrent blocks.
        mixer: mixer name (``slstm``, ``mlstm``, ``mingru``, ``rglru``,
            ``mamba2``) or a per-layer list for hybrids.
        mixer_kwargs: forwarded to the mixers (flat, or keyed by mixer name).
        ffn_mult: SwiGLU width multiple per block (0 disables).
        dropout: residual/MLP dropout.
        quantiles: predicted quantile levels, strictly increasing in (0, 1).
        cpm_prob: probability that a training sequence gets a masked span.
        max_masked_patches: longest masked span (default: patches in the
            horizon minus one, exactly what masked inference needs).
        inference: ``"masked"`` (one pass) or ``"autoregressive"``.
        min_scale: lower bound of the normalisation scale.
    """

    model_type = "patch_recurrent_forecaster"

    context_length: int = 512
    prediction_length: int = 64
    patch_size: int = 32
    d_model: int = 128
    n_layers: int = 4
    mixer: Union[str, list[str]] = "slstm"
    mixer_kwargs: dict[str, Any] = field(default_factory=dict)
    ffn_mult: float = 2.0
    dropout: float = 0.0
    quantiles: list[float] = field(
        default_factory=lambda: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    )
    cpm_prob: float = 0.5
    max_masked_patches: Optional[int] = None
    inference: str = "masked"
    min_scale: float = 1e-5

    def validate(self) -> None:
        super().validate()
        if self.patch_size < 1 or self.d_model < 1 or self.n_layers < 1:
            raise ValueError("patch_size, d_model and n_layers must be >= 1")
        kinds = [self.mixer] if isinstance(self.mixer, str) else list(self.mixer)
        bad = [k for k in kinds if k not in MIXERS]
        if bad:
            raise ValueError(f"unknown mixer(s) {bad}; available: {sorted(MIXERS)}")
        if not isinstance(self.mixer, str) and len(kinds) != self.n_layers:
            raise ValueError(f"{len(kinds)} mixers given for n_layers={self.n_layers}")
        q = list(self.quantiles)
        if not q or any(not 0 < v < 1 for v in q) or any(a >= b for a, b in zip(q, q[1:])):
            raise ValueError(f"quantiles must be strictly increasing in (0, 1), got {q}")
        if not 0 <= self.cpm_prob <= 1:
            raise ValueError("cpm_prob must be in [0, 1]")
        if self.inference not in ("masked", "autoregressive"):
            raise ValueError("inference must be 'masked' or 'autoregressive'")

    @property
    def horizon_patches(self) -> int:
        return math.ceil(self.prediction_length / self.patch_size)


class _ResidualMLP(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)
        self.skip = nn.Linear(d_in, d_out)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.fc2(self.drop(F.silu(self.fc1(x))))


@register_model(
    name="patch_recurrent_forecaster",
    domains=["audio", "rf", "biomedical", "general"],
    tasks=["forecasting"],
    paper="https://arxiv.org/abs/2505.23719",
)
class PatchRecurrentForecaster(FoundationForecasterMixin, BaseSignalForecaster):
    """TiRex-style patch-recurrent quantile forecaster (pretrainable foundation model).

    ``forward(past, future=None)`` returns ``{"loss", "predictions",
    "quantiles"}``: ``predictions`` is the median ``(B, C, H)`` and
    ``quantiles`` is ``(B, C, H, Q)``. In training mode the loss is the
    next-patch pinball loss over context and future (with CPM); in eval mode
    it is the pinball loss of the actual forecast, both on the normalised
    scale. Use `forecast` for zero-shot inference on raw series.
    """

    config_class = PatchRecurrentForecasterConfig
    _tags = {"variable_length": True, "causal": True, "probabilistic": True, "streaming": True}

    def __init__(self, config: PatchRecurrentForecasterConfig):
        super().__init__(config)
        p, d, nq = config.patch_size, config.d_model, len(config.quantiles)
        self.patch_embed = _ResidualMLP(2 * p, 2 * d, d, config.dropout)
        self.backbone = RecurrentStack(
            d,
            config.n_layers,
            mixer=config.mixer,
            ffn_mult=config.ffn_mult,
            dropout=config.dropout,
            mixer_kwargs=config.mixer_kwargs,
        )
        self.head = _ResidualMLP(d, 2 * d, p * nq, config.dropout)
        self.register_buffer(
            "quantile_levels", torch.tensor(config.quantiles, dtype=torch.float32), persistent=False
        )

    # ----------------------------------------------------------- building blocks
    def _normalize(self, rows: torch.Tensor):
        """NaN-aware per-row standardisation; returns ``(z, loc, scale)``."""
        rows = rows.float()
        observed = ~torch.isnan(rows)
        count = observed.sum(-1, keepdim=True).clamp_min(1)
        loc = torch.where(observed, rows, 0.0).sum(-1, keepdim=True) / count
        var = torch.where(observed, rows - loc, 0.0).pow(2).sum(-1, keepdim=True) / count
        scale = var.sqrt().clamp_min(self.config.min_scale)
        return (rows - loc) / scale, loc, scale

    def _patchify(self, z: torch.Tensor) -> torch.Tensor:
        """``(N, T) -> (N, ceil(T / P), P)``, left-padding with NaN."""
        p = self.config.patch_size
        pad = (-z.shape[-1]) % p
        if pad:
            z = F.pad(z, (pad, 0), value=float("nan"))
        return z.view(z.shape[0], -1, p)

    def _encode(self, patches: torch.Tensor) -> torch.Tensor:
        missing = torch.isnan(patches)
        values = torch.where(missing, 0.0, patches).clamp(-1e4, 1e4)
        return self.patch_embed(torch.cat([values, missing.to(values.dtype)], dim=-1))

    def _quantile_head(self, h: torch.Tensor) -> torch.Tensor:
        """``(N, n, D) -> (N, n, P, Q)``: quantiles of the *next* patch."""
        return self.head(h).view(*h.shape[:2], self.config.patch_size, len(self.config.quantiles))

    def _mask_spans(self, inp: torch.Tensor) -> torch.Tensor:
        """Contiguous patch masking: one random span per selected row becomes NaN."""
        cfg = self.config
        max_span = cfg.max_masked_patches
        if max_span is None:
            max_span = max(1, cfg.horizon_patches - 1)
        if cfg.cpm_prob <= 0 or max_span <= 0:
            return inp
        n_rows, n = inp.shape[:2]
        dev = inp.device
        apply = torch.rand(n_rows, device=dev) < cfg.cpm_prob
        span = torch.randint(1, max_span + 1, (n_rows, 1), device=dev)
        start = torch.randint(0, n, (n_rows, 1), device=dev)
        pos = torch.arange(n, device=dev)
        masked = apply[:, None] & (pos >= start) & (pos < start + span)
        return inp.masked_fill(masked.unsqueeze(-1), float("nan"))

    # ---------------------------------------------------------------- inference
    def _predict_normalized(self, z: torch.Tensor) -> torch.Tensor:
        """Normalised context rows ``(N, T)`` -> normalised quantiles ``(N, H, Q)``."""
        cfg = self.config
        k = cfg.horizon_patches
        patches = self._patchify(z)
        if cfg.inference == "masked" or k == 1:
            masked = patches.new_full((patches.shape[0], k - 1, cfg.patch_size), float("nan"))
            h, _ = self.backbone(self._encode(torch.cat([patches, masked], dim=1)))
            q = self._quantile_head(h[:, -k:])
        else:
            h, state = self.backbone(self._encode(patches))
            outs = [self._quantile_head(h[:, -1:])]
            for _ in range(k - 1):
                median = interpolate_quantiles(outs[-1], cfg.quantiles, [0.5])[..., 0]
                h, state = self.backbone(self._encode(median), state)
                outs.append(self._quantile_head(h))
            q = torch.cat(outs, dim=1)
        q = q.reshape(q.shape[0], k * cfg.patch_size, -1)[:, : cfg.prediction_length]
        return q.sort(dim=-1).values  # no quantile crossing

    def _predict_quantiles(self, rows: torch.Tensor) -> torch.Tensor:
        z, loc, scale = self._normalize(rows)
        q = self._predict_normalized(z)
        return q * scale.unsqueeze(-1) + loc.unsqueeze(-1)

    def _embed(self, rows: torch.Tensor) -> torch.Tensor:
        z, _, _ = self._normalize(rows)
        h, _ = self.backbone(self._encode(self._patchify(z)))
        return h

    def _forecast(self, past: torch.Tensor) -> torch.Tensor:
        q = self._predict_quantiles(past.reshape(-1, past.shape[-1]))
        median = interpolate_quantiles(q, self.config.quantiles, [0.5])[..., 0]
        return median.view(*past.shape[:-1], -1)

    # ------------------------------------------------------------------ forward
    def _train_loss(self, past: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        p = self.config.patch_size
        rows_p = past.reshape(-1, past.shape[-1])
        z_p, loc, scale = self._normalize(rows_p)
        z_f = (future.reshape(-1, future.shape[-1]).float() - loc) / scale
        z_f = F.pad(z_f, (0, (-z_f.shape[-1]) % p), value=float("nan"))
        seq = torch.cat([self._patchify(z_p), z_f.view(z_f.shape[0], -1, p)], dim=1)
        inp, target = seq[:, :-1], seq[:, 1:]
        h, _ = self.backbone(self._encode(self._mask_spans(inp)))
        return quantile_loss(self._quantile_head(h), target, self.quantile_levels)

    def forward(
        self, past: torch.Tensor, future: Optional[torch.Tensor] = None, **kwargs
    ) -> dict[str, Any]:
        if future is not None and self.training:
            return {"loss": self._train_loss(past, future), "predictions": None, "quantiles": None}
        lead = past.shape[:-1]
        z, loc, scale = self._normalize(past.reshape(-1, past.shape[-1]))
        qz = self._predict_normalized(z)
        loss = None
        if future is not None:
            zf = (future.reshape(-1, future.shape[-1]).float() - loc) / scale
            loss = quantile_loss(qz, zf, self.quantile_levels)
        q = (qz * scale.unsqueeze(-1) + loc.unsqueeze(-1)).view(*lead, qz.shape[1], qz.shape[2])
        median = interpolate_quantiles(q, self.config.quantiles, [0.5])[..., 0]
        return {"loss": loss, "predictions": median, "quantiles": q}
