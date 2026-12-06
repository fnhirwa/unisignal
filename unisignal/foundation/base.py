"""Zero-shot inference interface shared by foundation forecasters."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch

__all__ = ["ForecastOutput", "FoundationForecasterMixin", "interpolate_quantiles", "pack_series"]

SeriesInput = Union[torch.Tensor, Sequence[torch.Tensor]]


@dataclass
class ForecastOutput:
    """Probabilistic forecast.

    Attributes:
        quantiles: ``(..., H, Q)`` predicted quantiles (sorted along ``Q``).
        quantile_levels: the ``Q`` levels.
    """

    quantiles: torch.Tensor
    quantile_levels: list[float]

    @property
    def median(self) -> torch.Tensor:
        """``(..., H)``: the 0.5 quantile (interpolated if not predicted)."""
        return interpolate_quantiles(self.quantiles, self.quantile_levels, [0.5])[..., 0]

    def quantile(self, level: float) -> torch.Tensor:
        """``(..., H)`` at any level (linear interpolation between predicted ones)."""
        return interpolate_quantiles(self.quantiles, self.quantile_levels, [level])[..., 0]


def interpolate_quantiles(
    quantiles: torch.Tensor, levels: Sequence[float], new_levels: Sequence[float]
) -> torch.Tensor:
    """Linearly interpolate ``(..., Q)`` quantiles to ``new_levels``.

    Levels outside the predicted range are clamped to the outermost quantile
    (with a warning): extrapolating tails from a few quantiles is unreliable.
    """
    lv = torch.as_tensor(list(levels), dtype=quantiles.dtype, device=quantiles.device)
    new = torch.as_tensor(list(new_levels), dtype=quantiles.dtype, device=quantiles.device)
    if ((new < lv[0]) | (new > lv[-1])).any():
        warnings.warn(
            f"quantile levels {list(new_levels)} outside the predicted range "
            f"[{float(lv[0])}, {float(lv[-1])}] are clamped",
            stacklevel=2,
        )
    new = new.clamp(lv[0], lv[-1])
    hi = torch.searchsorted(lv, new).clamp(1, len(lv) - 1)
    lo = hi - 1
    w = ((new - lv[lo]) / (lv[hi] - lv[lo]).clamp_min(1e-12)).clamp(0, 1)
    return quantiles[..., lo] * (1 - w) + quantiles[..., hi] * w


def pack_series(context: SeriesInput, length: Optional[int] = None) -> tuple[torch.Tensor, tuple]:
    """Flatten any context layout into ``(N, T)`` rows, left-padding with NaN.

    Accepts ``(T,)``, ``(B, T)``, ``(B, C, T)`` or a list of 1-D tensors of
    different lengths. Returns the rows and the leading shape to restore.
    Rows longer than ``length`` keep their last ``length`` values.
    """
    if isinstance(context, torch.Tensor):
        lead = tuple(context.shape[:-1])
        rows = context.reshape(-1, context.shape[-1]).float()
        if length is not None:
            if rows.shape[-1] > length:
                rows = rows[:, -length:]
            elif rows.shape[-1] < length:
                pad = rows.new_full((rows.shape[0], length - rows.shape[-1]), float("nan"))
                rows = torch.cat([pad, rows], dim=-1)
        return rows, lead
    series = [torch.as_tensor(s).float().flatten() for s in context]
    if not series:
        raise ValueError("empty context")
    t = length or max(len(s) for s in series)
    rows = torch.full((len(series), t), float("nan"), device=series[0].device)
    for i, s in enumerate(series):
        s = s[-t:]
        if len(s):
            rows[i, t - len(s) :] = s
    return rows, (len(series),)


class FoundationForecasterMixin:
    """Adds `forecast` (and `embed`) to a channel-independent forecaster.

    The host provides ``config.context_length``, ``config.prediction_length``,
    ``config.quantiles`` and ``_predict_quantiles(rows) -> (N, H, Q)`` for
    ``(N, context_length)`` rows that may contain NaN (missing/padding).
    ``embed`` additionally needs ``_embed(rows) -> (N, P, D)``.
    """

    def _rows_batches(self, rows: torch.Tensor, batch_size: int):
        for s in range(0, rows.shape[0], batch_size):
            yield rows[s : s + batch_size].to(self.device)

    @torch.no_grad()
    def forecast(
        self,
        context: SeriesInput,
        horizon: Optional[int] = None,
        quantile_levels: Optional[Sequence[float]] = None,
        batch_size: int = 256,
    ) -> ForecastOutput:
        """Zero-shot probabilistic forecast of every series in ``context``.

        Args:
            context: ``(T,)``, ``(B, T)``, ``(B, C, T)`` or a list of 1-D
                series of any lengths; NaN marks missing values.
            horizon: steps to forecast (default: the model's
                ``prediction_length``). Longer horizons are rolled out by
                feeding the median back as context.
            quantile_levels: levels to return (default: the trained ones).
            batch_size: rows per forward pass.

        Returns:
            `ForecastOutput` with ``quantiles`` of shape ``(*lead, horizon, Q)``.
        """
        from unisignal.base.classification import eval_mode

        cfg = self.config
        horizon = horizon or cfg.prediction_length
        levels = list(cfg.quantiles)
        rows, lead = pack_series(context)
        mid = levels.index(0.5) if 0.5 in levels else None
        outs = []
        with eval_mode(self):
            for batch in self._rows_batches(rows, batch_size):
                pieces, done = [], 0
                while done < horizon:
                    ctx, _ = pack_series(batch, cfg.context_length)
                    q = self._predict_quantiles(ctx)
                    q = q[:, : horizon - done]
                    pieces.append(q)
                    done += q.shape[1]
                    if done < horizon:
                        med = q[..., mid] if mid is not None else q.median(-1).values
                        batch = torch.cat([batch, med], dim=-1)
                outs.append(torch.cat(pieces, dim=1).cpu())
        q = torch.cat(outs, dim=0)
        if quantile_levels is not None:
            q = interpolate_quantiles(q, levels, quantile_levels)
            levels = list(quantile_levels)
        return ForecastOutput(q.reshape(*lead, horizon, len(levels)), levels)

    @torch.no_grad()
    def embed(self, context: SeriesInput, batch_size: int = 256) -> torch.Tensor:
        """Per-patch hidden states ``(*lead, P, D)`` for downstream tasks."""
        from unisignal.base.classification import eval_mode

        rows, lead = pack_series(context, self.config.context_length)
        with eval_mode(self):
            out = torch.cat([self._embed(b).cpu() for b in self._rows_batches(rows, batch_size)])
        return out.reshape(*lead, *out.shape[1:])
