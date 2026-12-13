"""Triton linear scan: ``h_t = a_t * h_{t-1} + b_t`` along one dimension.

Inputs are viewed as ``(R, T, C)`` (everything before the scanned dim, the
scanned dim, everything after). Each program owns one row and a block of
channels and walks through time, so loads are contiguous whenever the
channels are the innermost dimension (the ``(B, T, C)`` layout of the
recurrent layers). Backward is the reverse scan::

    g_t   = dL/dh_t + a_{t+1} g_{t+1}
    db_t  = g_t,   da_t = g_t h_{t-1},   dh0 = a_0 g_0

Accumulation is in float32 regardless of the input dtype.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl

__all__ = ["fused_linear_scan"]

BLOCK_C = 256


@triton.jit
def _scan_fwd_kernel(A, X, H0, HS, T, C, HAS_H0: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < C
    base = row.to(tl.int64) * T * C
    h = tl.zeros([BLOCK], dtype=tl.float32)
    if HAS_H0:
        h = tl.load(H0 + row.to(tl.int64) * C + cols, mask=mask, other=0.0)
    for t in range(T):
        off = base + t * C + cols
        a = tl.load(A + off, mask=mask, other=0.0)
        x = tl.load(X + off, mask=mask, other=0.0)
        h = a * h + x
        tl.store(HS + off, h, mask=mask)


@triton.jit
def _scan_bwd_kernel(A, HS, H0, DHS, DA, DX, DH0, T, C, HAS_H0: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < C
    base = row.to(tl.int64) * T * C
    carry = tl.zeros([BLOCK], dtype=tl.float32)
    for tt in range(T):
        t = T - 1 - tt
        off = base + t * C + cols
        g = tl.load(DHS + off, mask=mask, other=0.0) + carry
        tl.store(DX + off, g, mask=mask)
        prev = tl.load(HS + off - C, mask=mask & (t > 0), other=0.0)
        if HAS_H0:
            prev += tl.load(H0 + row.to(tl.int64) * C + cols, mask=mask & (t == 0), other=0.0)
        tl.store(DA + off, g * prev, mask=mask)
        carry = tl.load(A + off, mask=mask, other=0.0) * g
    if HAS_H0:
        tl.store(DH0 + row.to(tl.int64) * C + cols, carry, mask=mask)


class _LinearScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, x: torch.Tensor, h0: Optional[torch.Tensor]):
        r, t, c = x.shape
        hs = torch.empty_like(x)
        grid = (r, triton.cdiv(c, BLOCK_C))
        has_h0 = h0 is not None
        h0_arg = h0 if has_h0 else x  # dummy pointer, never read
        _scan_fwd_kernel[grid](a, x, h0_arg, hs, t, c, HAS_H0=has_h0, BLOCK=BLOCK_C)
        ctx.has_h0 = has_h0
        ctx.save_for_backward(a, hs, h0 if has_h0 else None)
        return hs

    @staticmethod
    def backward(ctx, dhs: torch.Tensor):
        a, hs, h0 = ctx.saved_tensors
        r, t, c = hs.shape
        dhs = dhs.contiguous().float()
        da, dx = torch.empty_like(hs), torch.empty_like(hs)
        dh0 = torch.empty_like(h0) if ctx.has_h0 else None
        grid = (r, triton.cdiv(c, BLOCK_C))
        _scan_bwd_kernel[grid](
            a,
            hs,
            h0 if ctx.has_h0 else hs,
            dhs,
            da,
            dx,
            dh0 if ctx.has_h0 else hs,
            t,
            c,
            HAS_H0=ctx.has_h0,
            BLOCK=BLOCK_C,
        )
        return da, dx, dh0


def fused_linear_scan(
    a: torch.Tensor, b: torch.Tensor, h0: Optional[torch.Tensor] = None, dim: int = -1
) -> torch.Tensor:
    """Triton version of `unisignal.nn.scan.linear_scan` (``a`` already expanded)."""
    dim = dim % b.dim()
    shape = b.shape
    r = math.prod(shape[:dim])
    c = math.prod(shape[dim + 1 :])
    view = (r, shape[dim], c)
    a32 = a.float().contiguous().view(view)
    b32 = b.float().contiguous().view(view)
    h32 = h0.float().contiguous().view(r, c) if h0 is not None else None
    return _LinearScan.apply(a32, b32, h32).view(shape).to(b.dtype)
