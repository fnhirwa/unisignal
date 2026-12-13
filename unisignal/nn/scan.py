"""Parallel scans for linear recurrences.

Two kernels cover every recurrent layer in `unisignal.nn.recurrent` and
`unisignal.nn.ssm`:

* `linear_scan` - elementwise recurrence ``h_t = a_t * h_{t-1} + b_t``,
  evaluated with a Hillis-Steele parallel prefix scan in ``ceil(log2 T)``
  vectorised steps. It only multiplies decays and adds, so it is exact and
  numerically stable for any ``a`` (no division by cumulative products, no
  log/exp round trips). Used by minGRU and RG-LRU.

* `chunked_gla` - gated linear attention with a scalar decay per head,
  ``S_t = exp(g_t) S_{t-1} + k_t v_t^T``, ``y_t = S_t^T q_t``. Within a chunk
  it is a masked, decay-weighted attention (matmuls); across chunks the
  ``(d_k, d_v)`` state is carried with `linear_scan`. All exponents are
  differences of cumulative log-decays with ``s <= t``, so they are
  ``<= 0``: no overflow regardless of sequence length. Used by Mamba-2 (SSD).

Both accept an initial state and return the final state, so long sequences
can be processed in pieces (streaming) with results identical to one call.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from unisignal.kernels import use_triton_for

__all__ = ["linear_scan", "chunked_gla", "gla_step"]


def linear_scan(
    a: torch.Tensor, b: torch.Tensor, h0: Optional[torch.Tensor] = None, dim: int = -1
) -> torch.Tensor:
    """All states of ``h_t = a_t * h_{t-1} + b_t`` along dimension ``dim``.

    On CUDA (with Triton) this runs a fused time-sequential, channel-parallel
    kernel with a reverse-scan backward; elsewhere a Hillis-Steele scan.

    Args:
        a: decays, broadcastable to ``b``.
        b: inputs; the scanned dimension has length ``T``.
        h0: optional initial state, ``b``'s shape without ``dim``; zero if omitted.
        dim: the time dimension.

    Returns:
        ``h`` with the shape of ``b``; its last entry along ``dim`` is the final state.
    """
    a = a.expand_as(b)
    dim = dim % b.dim()
    if b.shape[dim] > 0 and use_triton_for(a, b):
        from unisignal.kernels.scan import fused_linear_scan

        return fused_linear_scan(a, b, h0, dim)
    if dim != b.dim() - 1:
        out = linear_scan(a.movedim(dim, -1), b.movedim(dim, -1), h0, dim=-1)
        return out.movedim(-1, dim)
    if h0 is not None:
        b = torch.cat([b[..., :1] + a[..., :1] * h0.unsqueeze(-1), b[..., 1:]], dim=-1)
    t = b.shape[-1]
    step = 1
    while step < t:
        # (a2, b2) o (a1, b1) = (a2 a1, a2 b1 + b2): combine with the element `step` back
        b = torch.cat([b[..., :step], b[..., step:] + a[..., step:] * b[..., :-step]], dim=-1)
        a = torch.cat([a[..., :step], a[..., step:] * a[..., :-step]], dim=-1)
        step *= 2
    return b


def chunked_gla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gated linear attention with a scalar log-decay per head and step.

    Recurrence (per batch and head)::

        S_t = exp(g_t) * S_{t-1} + k_t v_t^T        # (d_k, d_v)
        y_t = S_t^T q_t                              # (d_v,)

    Args:
        q: queries ``(B, H, T, d_k)``.
        k: keys ``(B, H, T, d_k)``.
        v: ``(B, H, T, d_v)``.
        log_decay: ``g``, ``(B, H, T)``, must be ``<= 0``.
        initial_state: ``(B, H, d_k, d_v)`` or None.
        chunk_size: intra-chunk attention size (memory ~ ``B H C^2``).

    Returns:
        ``y`` of shape ``(B, H, T, d_v)`` and the final state ``(B, H, d_k, d_v)``.
    """
    bsz, heads, t, dk = q.shape
    dv = v.shape[-1]
    c = max(1, min(chunk_size, t))
    pad = (-t) % c
    if pad:
        # zero k/v and zero log-decay (decay 1) leave the state unchanged
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        log_decay = F.pad(log_decay, (0, pad))
    n = (t + pad) // c
    q = q.reshape(bsz, heads, n, c, dk)
    k = k.reshape(bsz, heads, n, c, dk)
    v = v.reshape(bsz, heads, n, c, dv)
    g = log_decay.reshape(bsz, heads, n, c).cumsum(dim=-1)  # G_t within each chunk

    # intra-chunk: y_t += sum_{s<=t} exp(G_t - G_s) (q_t . k_s) v_s
    causal = torch.ones(c, c, dtype=torch.bool, device=q.device).tril()
    diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).masked_fill(~causal, float("-inf"))
    scores = (q @ k.transpose(-1, -2)) * diff.exp()
    y = scores @ v

    # per-chunk state contribution: sum_s exp(G_last - G_s) k_s v_s^T
    g_last = g[..., -1:]  # (B, H, n, 1)
    k_decayed = k * (g_last - g).exp().unsqueeze(-1)
    contrib = k_decayed.transpose(-1, -2) @ v  # (B, H, n, dk, dv)

    # carry states across chunks: S_j = exp(G_last_j) S_{j-1} + contrib_j
    chunk_decay = g_last.squeeze(-1).exp()  # (B, H, n)
    states = linear_scan(
        chunk_decay[:, :, None, None, :],
        contrib.permute(0, 1, 3, 4, 2),
        initial_state,
    )  # (B, H, dk, dv, n): state after each chunk
    if initial_state is None:
        initial_state = torch.zeros(bsz, heads, dk, dv, device=q.device, dtype=q.dtype)
    before = torch.cat([initial_state.unsqueeze(-1), states[..., :-1]], dim=-1)
    before = before.permute(0, 1, 4, 2, 3)  # (B, H, n, dk, dv): state entering each chunk
    y = y + (q * g.exp().unsqueeze(-1)) @ before

    y = y.reshape(bsz, heads, n * c, dv)[:, :, :t]
    return y, states[..., -1]


def gla_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One recurrent step of `chunked_gla` (streaming).

    Shapes: q, k ``(B, H, d_k)``, v ``(B, H, d_v)``, log_decay ``(B, H)``,
    state ``(B, H, d_k, d_v)``.
    """
    state = log_decay.exp()[..., None, None] * state + k.unsqueeze(-1) * v.unsqueeze(-2)
    y = (q.unsqueeze(-2) @ state).squeeze(-2)
    return y, state
