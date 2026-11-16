"""Base class for signal separation models."""

from __future__ import annotations

import itertools
from functools import lru_cache
from typing import Any, ClassVar, Optional

import torch

from signalkit.base.model import BaseSignalModel
from signalkit.core.config import BaseConfig, SeparationConfig

EPS = 1e-8


def _flatten_sources(x: torch.Tensor) -> torch.Tensor:
    """(B, S, C, T) -> (B, S, C*T); (B, S, T) unchanged."""
    return x.flatten(start_dim=2) if x.dim() > 3 else x


def pairwise_si_snr(estimates: torch.Tensor, references: torch.Tensor) -> torch.Tensor:
    """SI-SNR (dB) of every estimate against every reference.

    Args:
        estimates: (batch, num_sources, time)
        references: (batch, num_sources, time)

    Returns:
        (batch, num_est, num_ref) SI-SNR matrix.
    """
    est = estimates - estimates.mean(dim=-1, keepdim=True)
    ref = references - references.mean(dim=-1, keepdim=True)
    # (B, S_est, S_ref)
    dot = torch.einsum("bit,bjt->bij", est, ref)
    ref_energy = ref.pow(2).sum(-1).unsqueeze(1) + EPS  # (B, 1, S_ref)
    est_energy = est.pow(2).sum(-1).unsqueeze(2)  # (B, S_est, 1)
    # ||s_target||^2 = dot^2/||ref||^2 ; ||e_noise||^2 = ||est||^2 - ||s_target||^2
    target_energy = dot.pow(2) / ref_energy
    noise_energy = (est_energy - target_energy).clamp_min(0.0)
    return 10 * torch.log10(target_energy / (noise_energy + EPS) + EPS)


def si_snr_loss(estimates: torch.Tensor, references: torch.Tensor) -> torch.Tensor:
    """Negative SI-SNR with a fixed source order.

    Args:
        estimates: (batch, num_sources, time) or (batch, S, C, time)
        references: same shape as ``estimates``.
    """
    est, ref = _flatten_sources(estimates), _flatten_sources(references)
    est = est - est.mean(dim=-1, keepdim=True)
    ref = ref - ref.mean(dim=-1, keepdim=True)
    dot = (est * ref).sum(dim=-1, keepdim=True)
    s_target = dot * ref / (ref.pow(2).sum(dim=-1, keepdim=True) + EPS)
    e_noise = est - s_target
    si_snr = 10 * torch.log10(s_target.pow(2).sum(-1) / (e_noise.pow(2).sum(-1) + EPS) + EPS)
    return -si_snr.mean()


@lru_cache(maxsize=16)
def _permutations(num_sources: int) -> torch.Tensor:
    return torch.tensor(list(itertools.permutations(range(num_sources))), dtype=torch.long)


def pit_si_snr(
    estimates: torch.Tensor, references: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Utterance-level permutation-invariant SI-SNR.

    Computes the S x S pairwise matrix once, then scores all S! assignments
    with a single gather (cheap for the usual S <= 4).

    Returns:
        (best_si_snr (batch,), best_perm (batch, S)) where
        ``estimates[b, best_perm[b, j]]`` matches ``references[b, j]``.
    """
    est, ref = _flatten_sources(estimates), _flatten_sources(references)
    num_sources = est.shape[1]
    pair = pairwise_si_snr(est, ref)  # (B, S_est, S_ref)
    perms = _permutations(num_sources).to(pair.device)  # (P, S)
    ref_idx = torch.arange(num_sources, device=pair.device)
    # scores[b, p] = mean_j pair[b, perms[p, j], j]
    scores = pair[:, perms, ref_idx].mean(-1)  # (B, P)
    best, best_idx = scores.max(dim=-1)
    return best, perms[best_idx]


def pit_si_snr_loss(estimates: torch.Tensor, references: torch.Tensor) -> torch.Tensor:
    best, _ = pit_si_snr(estimates, references)
    return -best.mean()


def reorder_sources(estimates: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    """Apply per-item permutation from `pit_si_snr` to estimates."""
    idx = perm.view(*perm.shape, *([1] * (estimates.dim() - 2))).expand_as(estimates)
    return estimates.gather(1, idx)


class BaseSignalSeparator(BaseSignalModel):
    """Base class for source separation models.

    Use cases: speech separation, music source separation,
    RF interference cancellation.

    Contract:
        forward(mixture, sources=None) -> {"loss": ..., "estimates": ...}
        mixture: (batch, channels, time)
        estimates/sources: (batch, num_sources, time) for mono or
                           (batch, num_sources, channels, time).

    The default loss is permutation-invariant SI-SNR; set
    ``config.permutation_invariant = False`` for fixed-order targets
    (e.g. music stems).
    """

    config_class: ClassVar[type[BaseConfig]] = SeparationConfig
    _tags: ClassVar[dict[str, Any]] = {"task": "separation"}

    def __init__(self, config: BaseConfig):
        super().__init__(config)
        self.num_sources = getattr(config, "num_sources", 2)

    def _separate(self, mixture: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_loss(self, estimates: torch.Tensor, sources: torch.Tensor) -> torch.Tensor:
        if getattr(self.config, "permutation_invariant", True):
            return pit_si_snr_loss(estimates, sources)
        return si_snr_loss(estimates, sources)

    def forward(
        self,
        mixture: torch.Tensor,
        sources: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> dict[str, Any]:
        estimates = self._separate(mixture)
        loss = self.compute_loss(estimates, sources) if sources is not None else None
        return {"loss": loss, "estimates": estimates}
