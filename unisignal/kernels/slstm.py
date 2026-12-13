"""Fused sLSTM recurrence (Triton).

One persistent program per (block of 16 batch rows, head) keeps the head's
four ``(d, d)`` recurrent matrices in registers and walks through time; each
step is four small ``tl.dot`` s plus the gate arithmetic, with no kernel
launches or Python in the loop. ``ieee`` fp32 dots keep it numerically
equivalent to the PyTorch loop.

Backward walks time in reverse, recomputing the gates from the saved
pre-activations and previous hidden state (only ``h, c, n, m`` are stored).
The stabiliser ``m`` is treated as a constant, as in the xLSTM kernels: the
hidden outputs are invariant to it, so the gradients are exact. ``dR`` is
one batched matmul outside the kernel.

Layouts: ``pre`` is ``(B, T, 4, H, d)`` with gates ordered ``i, f, z, o``;
``r`` is ``(H, d, 4d)``; states are ``(B, H, d)``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

__all__ = ["fused_slstm", "SUPPORTED_HEAD_DIMS"]

SUPPORTED_HEAD_DIMS = (16, 32, 64)
BLOCK_B = 16


@triton.jit
def _sigmoid(x):
    return 1.0 / (1.0 + tl.exp(-x))


@triton.jit
def _tanh(x):
    return 2.0 / (1.0 + tl.exp(-2.0 * x)) - 1.0


@triton.jit
def _logsigmoid(x):
    return tl.minimum(x, 0.0) - tl.log(1.0 + tl.exp(-tl.abs(x)))


@triton.jit
def _slstm_fwd_kernel(
    PRE, R, HS, CS, NS, MS, B, T, NH: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr
):
    pid_b = tl.program_id(0)
    head = tl.program_id(1)
    rows = (pid_b * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    cols = tl.arange(0, D)
    rmask = rows[:, None] < B
    k = tl.arange(0, D)
    r_ptr = R + head * D * 4 * D + k[:, None] * 4 * D + cols[None, :]
    r_i = tl.load(r_ptr)
    r_f = tl.load(r_ptr + D)
    r_z = tl.load(r_ptr + 2 * D)
    r_o = tl.load(r_ptr + 3 * D)
    # state buffers are (B, T + 1, NH, D); slot 0 holds the initial state
    s_off = rows[:, None] * (T + 1) * NH * D + head * D + cols[None, :]
    h = tl.load(HS + s_off, mask=rmask, other=0.0)
    c = tl.load(CS + s_off, mask=rmask, other=0.0)
    n = tl.load(NS + s_off, mask=rmask, other=1.0)
    m = tl.load(MS + s_off, mask=rmask, other=0.0)
    gate = NH * D
    for t in range(T):
        p_off = (rows[:, None] * T + t) * 4 * gate + head * D + cols[None, :]
        gi = tl.load(PRE + p_off, mask=rmask, other=0.0)
        gi += tl.dot(h, r_i, input_precision="ieee")
        gf = tl.load(PRE + p_off + gate, mask=rmask, other=0.0)
        gf += tl.dot(h, r_f, input_precision="ieee")
        gz = tl.load(PRE + p_off + 2 * gate, mask=rmask, other=0.0)
        gz += tl.dot(h, r_z, input_precision="ieee")
        go = tl.load(PRE + p_off + 3 * gate, mask=rmask, other=0.0)
        go += tl.dot(h, r_o, input_precision="ieee")
        log_f = _logsigmoid(gf)
        m_new = tl.maximum(log_f + m, gi)
        i_g = tl.exp(gi - m_new)
        f_g = tl.exp(log_f + m - m_new)
        c = f_g * c + i_g * _tanh(gz)
        n = f_g * n + i_g
        m = m_new
        h = _sigmoid(go) * c / n
        o_off = s_off + (t + 1) * NH * D
        tl.store(HS + o_off, h, mask=rmask)
        tl.store(CS + o_off, c, mask=rmask)
        tl.store(NS + o_off, n, mask=rmask)
        tl.store(MS + o_off, m, mask=rmask)


@triton.jit
def _slstm_bwd_kernel(
    PRE,
    R,
    HS,
    CS,
    NS,
    MS,
    DHS,
    DCT,
    DNT,
    DPRE,
    DH0,
    DC0,
    DN0,
    B,
    T,
    NH: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_b = tl.program_id(0)
    head = tl.program_id(1)
    rows = (pid_b * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    cols = tl.arange(0, D)
    rmask = rows[:, None] < B
    k = tl.arange(0, D)
    r_ptr = R + head * D * 4 * D + k[:, None] * 4 * D + cols[None, :]
    r_i = tl.load(r_ptr)
    r_f = tl.load(r_ptr + D)
    r_z = tl.load(r_ptr + 2 * D)
    r_o = tl.load(r_ptr + 3 * D)
    st_off = rows[:, None] * NH * D + head * D + cols[None, :]  # (B, NH, D) tensors
    s_off = rows[:, None] * (T + 1) * NH * D + head * D + cols[None, :]
    dh_rec = tl.zeros([BLOCK, D], dtype=tl.float32)
    dc = tl.load(DCT + st_off, mask=rmask, other=0.0)
    dn = tl.load(DNT + st_off, mask=rmask, other=0.0)
    gate = NH * D
    for tt in range(T):
        t = T - 1 - tt
        prev = s_off + t * NH * D
        cur = prev + NH * D
        hp = tl.load(HS + prev, mask=rmask, other=0.0)
        cp = tl.load(CS + prev, mask=rmask, other=0.0)
        np_ = tl.load(NS + prev, mask=rmask, other=1.0)
        mp = tl.load(MS + prev, mask=rmask, other=0.0)
        c_t = tl.load(CS + cur, mask=rmask, other=0.0)
        n_t = tl.load(NS + cur, mask=rmask, other=1.0)
        m_t = tl.load(MS + cur, mask=rmask, other=0.0)
        p_off = (rows[:, None] * T + t) * 4 * gate + head * D + cols[None, :]
        gi = tl.load(PRE + p_off, mask=rmask, other=0.0)
        gi += tl.dot(hp, r_i, input_precision="ieee")
        gf = tl.load(PRE + p_off + gate, mask=rmask, other=0.0)
        gf += tl.dot(hp, r_f, input_precision="ieee")
        gz = tl.load(PRE + p_off + 2 * gate, mask=rmask, other=0.0)
        gz += tl.dot(hp, r_z, input_precision="ieee")
        go = tl.load(PRE + p_off + 3 * gate, mask=rmask, other=0.0)
        go += tl.dot(hp, r_o, input_precision="ieee")
        log_f = _logsigmoid(gf)
        i_g = tl.exp(gi - m_t)
        f_g = tl.exp(log_f + mp - m_t)
        tz = _tanh(gz)
        o = _sigmoid(go)

        dh = tl.load(DHS + (rows[:, None] * T + t) * NH * D + head * D + cols[None, :],
                     mask=rmask, other=0.0) + dh_rec  # fmt: skip
        inv_n = 1.0 / n_t
        d_go = dh * c_t * inv_n * o * (1.0 - o)
        dct = dc + dh * o * inv_n
        dnt = dn - dh * o * c_t * inv_n * inv_n
        d_gi = (dct * tz + dnt) * i_g
        d_gf = (dct * cp + dnt * np_) * f_g * (1.0 - _sigmoid(gf))
        d_gz = dct * i_g * (1.0 - tz * tz)
        tl.store(DPRE + p_off, d_gi, mask=rmask)
        tl.store(DPRE + p_off + gate, d_gf, mask=rmask)
        tl.store(DPRE + p_off + 2 * gate, d_gz, mask=rmask)
        tl.store(DPRE + p_off + 3 * gate, d_go, mask=rmask)
        dc = dct * f_g
        dn = dnt * f_g
        dh_rec = tl.dot(d_gi, tl.trans(r_i), input_precision="ieee")
        dh_rec += tl.dot(d_gf, tl.trans(r_f), input_precision="ieee")
        dh_rec += tl.dot(d_gz, tl.trans(r_z), input_precision="ieee")
        dh_rec += tl.dot(d_go, tl.trans(r_o), input_precision="ieee")
    tl.store(DH0 + st_off, dh_rec, mask=rmask)
    tl.store(DC0 + st_off, dc, mask=rmask)
    tl.store(DN0 + st_off, dn, mask=rmask)


def _num_warps(d: int) -> int:
    return 8 if d >= 64 else 4


class _FusedSLSTM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pre, r, h0, c0, n0, m0):
        b, t, _, nh, d = pre.shape
        bufs = []
        for s in (h0, c0, n0, m0):
            buf = torch.empty(b, t + 1, nh, d, device=pre.device, dtype=torch.float32)
            buf[:, 0] = s
            bufs.append(buf)
        hs, cs, ns, ms = bufs
        grid = (triton.cdiv(b, BLOCK_B), nh)
        _slstm_fwd_kernel[grid](
            pre,
            r,
            hs,
            cs,
            ns,
            ms,
            b,
            t,
            NH=nh,
            D=d,
            BLOCK=BLOCK_B,
            num_warps=_num_warps(d),
            num_stages=1,
        )
        ctx.save_for_backward(pre, r, hs, cs, ns, ms)
        m_t = ms[:, -1].clone()
        ctx.mark_non_differentiable(m_t)
        return hs[:, 1:], cs[:, -1].clone(), ns[:, -1].clone(), m_t

    @staticmethod
    def backward(ctx, d_hs, d_c, d_n, _d_m):
        pre, r, hs, cs, ns, ms = ctx.saved_tensors
        b, t, _, nh, d = pre.shape

        def grad(g, shape):
            return torch.zeros(shape, device=pre.device) if g is None else g.float().contiguous()

        d_hs = grad(d_hs, (b, t, nh, d))
        d_c = grad(d_c, (b, nh, d))
        d_n = grad(d_n, (b, nh, d))
        d_pre = torch.empty_like(pre)
        d_h0, d_c0, d_n0 = (torch.empty(b, nh, d, device=pre.device) for _ in range(3))
        grid = (triton.cdiv(b, BLOCK_B), nh)
        _slstm_bwd_kernel[grid](
            pre, r, hs, cs, ns, ms, d_hs, d_c, d_n, d_pre, d_h0, d_c0, d_n0, b, t,
            NH=nh, D=d, BLOCK=BLOCK_B, num_warps=_num_warps(d), num_stages=1,
        )  # fmt: skip
        # dR[h, k, g, j] = sum_{b,t} h_{t-1}[b, h, k] * d_pre[b, t, g, h, j]
        d_r = torch.einsum("bthk,btghj->hkgj", hs[:, :-1], d_pre).reshape(nh, d, 4 * d)
        return d_pre, d_r, d_h0, d_c0, d_n0, None


def fused_slstm(
    pre: torch.Tensor,
    r: torch.Tensor,
    h0: torch.Tensor,
    c0: torch.Tensor,
    n0: torch.Tensor,
    m0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the sLSTM recurrence.

    Args:
        pre: input pre-activations ``(B, T, 4, H, d)`` (gates i, f, z, o).
        r: recurrent weights ``(H, d, 4d)``.
        h0: initial hidden state ``(B, H, d)``.
        c0: initial cell state ``(B, H, d)``.
        n0: initial normaliser state ``(B, H, d)``.
        m0: initial stabiliser state ``(B, H, d)``.

    Returns:
        ``(h_all (B, T, H, d), c_T, n_T, m_T)`` in float32.
    """
    f32 = [x.float().contiguous() for x in (pre, r, h0, c0, n0, m0)]
    return _FusedSLSTM.apply(*f32)
