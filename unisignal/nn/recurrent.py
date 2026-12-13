"""Recurrent sequence mixers with a uniform streaming interface.

Every mixer maps ``(B, T, D) -> (B, T, D)`` and carries an explicit state::

    y, state = mixer(x)                 # full sequence, zero initial state
    y2, state = mixer(x_next, state)    # continue where the last call ended
    y_t, state = mixer.step(x_t, state) # one sample at a time, (B, D)

Feeding a sequence in arbitrary pieces gives the same outputs as one call, so
models built from these layers can run on unbounded streams with constant
memory. States are ``dict[str, Tensor]`` (a list of those for a stack).

Mixers (``make_mixer`` names):

* ``slstm`` - xLSTM scalar-memory LSTM with exponential input gating,
  normaliser/stabiliser states and block-diagonal (per-head) recurrence.
  Non-linear in its state, so it runs as a loop; it can track state, which
  linear recurrences cannot. TiRex is built from these.
* ``mlstm`` - xLSTM matrix-memory LSTM. Linear in its state: trained with a
  stabilised parallel (attention-like) form, processed chunk by chunk.
* ``mingru`` - minimal GRU (gates depend only on the input), parallel scan.
* ``rglru`` - Hawk/Griffin real-gated linear recurrent unit block.
* ``mamba2`` - Mamba-2 state-space duality layer on the chunked GLA kernel.
"""

from __future__ import annotations

import functools
import math
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from unisignal.kernels import use_triton_for
from unisignal.nn.scan import chunked_gla, linear_scan

# head sizes the fused Triton sLSTM kernel supports (tl.dot needs >= 16)
SLSTM_KERNEL_HEAD_DIMS = (16, 32, 64)

__all__ = [
    "State",
    "RMSNorm",
    "MultiHeadNorm",
    "ShortConv",
    "RecurrentMixer",
    "SLSTM",
    "MLSTM",
    "MinGRU",
    "RGLRU",
    "Mamba2",
    "SwiGLU",
    "RecurrentBlock",
    "RecurrentStack",
    "MIXERS",
    "make_mixer",
    "detach_state",
]

State = dict
# initial log-stabiliser: exp(M_INIT) == 0 in any float dtype, but finite (fp16-safe)
M_INIT = -1.0e4


class RMSNorm(nn.Module):
    """Root-mean-square norm over the last dimension (no mean subtraction)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * scale).to(x.dtype) * self.weight


class MultiHeadNorm(nn.Module):
    """Per-head layer norm (xLSTM "group norm") with a per-channel scale."""

    def __init__(self, dim: int, n_heads: int, eps: float = 1e-5):
        super().__init__()
        self.n_heads = n_heads
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x = x.reshape(*shape[:-1], self.n_heads, shape[-1] // self.n_heads)
        x = F.layer_norm(x, x.shape[-1:], eps=self.eps)
        return x.reshape(shape) * self.weight


class ShortConv(nn.Module):
    """Depthwise causal convolution over time whose state is the last ``k-1`` inputs."""

    def __init__(self, dim: int, kernel_size: int = 4):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(dim, dim, kernel_size, groups=dim)

    def init_state(self, batch: int, device=None, dtype=None) -> torch.Tensor:
        return torch.zeros(
            batch, self.conv.in_channels, self.kernel_size - 1, device=device, dtype=dtype
        )

    def forward(self, x: torch.Tensor, cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        full = torch.cat([cache, x.transpose(1, 2)], dim=-1)
        y = self.conv(full).transpose(1, 2)
        return y, full[..., full.shape[-1] - (self.kernel_size - 1) :]


def _allow_empty(forward):
    """Zero-length chunks (common when streaming) return nothing and keep the state."""

    @functools.wraps(forward)
    def wrapper(self, x: torch.Tensor, state: Optional[State] = None):
        if x.shape[1] == 0:
            state = self._state(x, state)
            return x.new_zeros(x.shape[0], 0, self.d_model), state
        return forward(self, x, state)

    return wrapper


class RecurrentMixer(nn.Module):
    """Base class: ``forward(x, state) -> (y, state)`` plus ``step`` and ``init_state``."""

    d_model: int

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "forward" in cls.__dict__:
            cls.forward = _allow_empty(cls.__dict__["forward"])

    def init_state(self, batch: int, device=None, dtype=None) -> State:
        raise NotImplementedError

    def _state(self, x: torch.Tensor, state: Optional[State]) -> State:
        if state is None:
            return self.init_state(x.shape[0], device=x.device, dtype=x.dtype)
        return state

    def step(self, x: torch.Tensor, state: Optional[State] = None) -> tuple[torch.Tensor, State]:
        """Process a single time step ``x`` of shape ``(B, D)``."""
        y, state = self(x.unsqueeze(1), state)
        return y.squeeze(1), state


def _forget_bias(n: int, low: float = 3.0, high: float = 6.0) -> torch.Tensor:
    # sigmoid(3..6) = 0.95..0.998: long memory at initialisation
    return torch.linspace(low, high, n)


class SLSTM(RecurrentMixer):
    """Scalar-memory xLSTM cell (Beck et al., 2024), as used by TiRex.

    Gates ``i, f, z, o`` come from the input plus a block-diagonal recurrent
    projection of the previous hidden state. With stabiliser ``m``::

        m_t = max(log f_t + m_{t-1}, i_t)
        c_t = exp(log f_t + m_{t-1} - m_t) c_{t-1} + exp(i_t - m_t) tanh(z_t)
        n_t = exp(log f_t + m_{t-1} - m_t) n_{t-1} + exp(i_t - m_t)
        h_t = sigmoid(o_t) * c_t / n_t

    ``n_t >= 1`` after the first step, so the division is always safe.

    Args:
        d_model: model width.
        n_heads: number of independent recurrent heads (block-diagonal ``R``).
        conv_kernel: causal conv on the input/forget gate path (0 disables).
    """

    def __init__(self, d_model: int, n_heads: int = 4, conv_kernel: int = 4):
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model={d_model} is not divisible by n_heads={n_heads}")
        self.d_model, self.n_heads, self.head_dim = d_model, n_heads, d_model // n_heads
        self.conv = ShortConv(d_model, conv_kernel) if conv_kernel > 0 else None
        self.w_if = nn.Linear(d_model, 2 * d_model)
        self.w_zo = nn.Linear(d_model, 2 * d_model)
        self.r = nn.Parameter(torch.empty(n_heads, self.head_dim, 4 * self.head_dim))
        self.norm = MultiHeadNorm(d_model, n_heads)
        self.out = nn.Linear(d_model, d_model)
        nn.init.normal_(self.r, std=0.5 / math.sqrt(self.head_dim))
        with torch.no_grad():
            self.w_if.bias[d_model:] = _forget_bias(d_model)

    def init_state(self, batch: int, device=None, dtype=None) -> State:
        z = torch.zeros(batch, self.d_model, device=device, dtype=dtype)
        state = {"h": z, "c": z.clone(), "n": z.clone(), "m": torch.full_like(z, M_INIT)}
        if self.conv is not None:
            state["conv"] = self.conv.init_state(batch, device, dtype)
        return state

    def forward(self, x: torch.Tensor, state: Optional[State] = None) -> tuple[torch.Tensor, State]:
        state = self._state(x, state)
        b, t, d = x.shape
        hh, dh = self.n_heads, self.head_dim
        new_state: State = {}
        if self.conv is not None:
            xc, new_state["conv"] = self.conv(x, state["conv"])
            xc = F.silu(xc)
        else:
            xc = x
        # (B, T, 4, H, dh) with gate order i, f, z, o
        pre = torch.cat([self.w_if(xc), self.w_zo(x)], dim=-1).view(b, t, 4, hh, dh)
        h, c, n, m = (state[k].view(b, hh, dh) for k in ("h", "c", "n", "m"))
        if dh in SLSTM_KERNEL_HEAD_DIMS and use_triton_for(pre, self.r):
            from unisignal.kernels.slstm import fused_slstm

            hs, c, n, m = fused_slstm(pre, self.r, h, c, n, m)
            h = hs[:, -1]
        else:
            hs, (h, c, n, m) = slstm_recurrence(pre, self.r, h, c, n, m)
        y = hs.reshape(b, t, d)
        new_state.update(h=h.reshape(b, d), c=c.reshape(b, d), n=n.reshape(b, d), m=m.reshape(b, d))
        return self.out(self.norm(y)), new_state


def slstm_recurrence(pre, r, h, c, n, m):
    """Reference sLSTM loop (PyTorch). ``pre`` is ``(B, T, 4, H, d)``, states ``(B, H, d)``.

    Returns ``(h_all (B, T, H, d), (h, c, n, m))``.
    """
    b, t, _, hh, dh = pre.shape
    outs = []
    for step in range(t):
        rec = torch.einsum("bhd,hde->bhe", h, r).view(b, hh, 4, dh).transpose(1, 2)
        i_, f_, z_, o_ = (pre[:, step] + rec).unbind(1)
        log_f = F.logsigmoid(f_)
        m_new = torch.maximum(log_f + m, i_)
        i_g = torch.exp(i_ - m_new)
        f_g = torch.exp(log_f + m - m_new)
        c = f_g * c + i_g * torch.tanh(z_)
        n = f_g * n + i_g
        m = m_new
        h = torch.sigmoid(o_) * c / n
        outs.append(h)
    return torch.stack(outs, dim=1), (h, c, n, m)


def _mlstm_chunk(q, k, v, log_i, log_f, c0, n0, m0):
    """Stabilised parallel mLSTM over one chunk, starting from ``(c0, n0, m0)``.

    Shapes: q, k, v ``(B, H, T, d)``; log_i, log_f ``(B, H, T)``;
    c0 ``(B, H, d, d)``; n0 ``(B, H, d)``; m0 ``(B, H)``.
    """
    t = q.shape[2]
    fc = log_f.cumsum(-1)  # F_t
    d = fc.unsqueeze(-1) - fc.unsqueeze(-2) + log_i.unsqueeze(-2)  # (B, H, T, S)
    causal = torch.ones(t, t, dtype=torch.bool, device=q.device).tril()
    d = d.masked_fill(~causal, float("-inf"))
    prev = fc + m0.unsqueeze(-1)  # log-weight of the carried-in state at step t
    m = torch.maximum(d.amax(-1), prev)  # == recurrent stabiliser m_t
    w = torch.exp(d - m.unsqueeze(-1))
    wp = torch.exp(prev - m)
    s = w * (q @ k.transpose(-1, -2))
    num = s @ v + wp.unsqueeze(-1) * (q @ c0)
    den = s.sum(-1) + wp * (q @ n0.unsqueeze(-1)).squeeze(-1)
    h = num / torch.maximum(den.abs(), torch.exp(-m)).unsqueeze(-1)
    kw = k * w[:, :, -1].unsqueeze(-1)  # weights of each step in the final state
    c = wp[..., -1, None, None] * c0 + kw.transpose(-1, -2) @ v
    n = wp[..., -1, None] * n0 + kw.sum(-2)
    return h, c, n, m[..., -1]


class MLSTM(RecurrentMixer):
    """Matrix-memory xLSTM block (Beck et al., 2024).

    ``C_t = f_t C_{t-1} + i_t k_t v_t^T`` with exponential input gate, sigmoid
    forget gate and the same stabiliser as `SLSTM`; read out with ``q_t``.
    Pre-up-projection block: up-project, causal conv + SiLU for ``q``/``k``,
    per-head norm, learnable skip, SiLU output gate, down-project.

    Training uses the exact parallel form chunk by chunk (memory
    ``O(T * chunk_size)``); results match the step-by-step recurrence.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        expand: int = 2,
        conv_kernel: int = 4,
        chunk_size: int = 256,
    ):
        super().__init__()
        inner = expand * d_model
        if inner % n_heads:
            raise ValueError(f"expand*d_model={inner} is not divisible by n_heads={n_heads}")
        self.d_model, self.inner, self.n_heads = d_model, inner, n_heads
        self.head_dim = inner // n_heads
        self.chunk_size = chunk_size
        self.up = nn.Linear(d_model, 2 * inner)
        self.conv = ShortConv(inner, max(conv_kernel, 1))
        self.wq = nn.Linear(inner, inner, bias=False)
        self.wk = nn.Linear(inner, inner, bias=False)
        self.wv = nn.Linear(inner, inner, bias=False)
        self.gates = nn.Linear(inner, 2 * n_heads)
        self.norm = MultiHeadNorm(inner, n_heads)
        self.skip = nn.Parameter(torch.ones(inner))
        self.down = nn.Linear(inner, d_model)
        with torch.no_grad():
            self.gates.weight.zero_()
            self.gates.bias[:n_heads].normal_(std=0.1)
            self.gates.bias[n_heads:] = _forget_bias(n_heads)

    def init_state(self, batch: int, device=None, dtype=None) -> State:
        hh, dh = self.n_heads, self.head_dim
        return {
            "c": torch.zeros(batch, hh, dh, dh, device=device, dtype=dtype),
            "n": torch.zeros(batch, hh, dh, device=device, dtype=dtype),
            "m": torch.full((batch, hh), M_INIT, device=device, dtype=dtype),
            "conv": self.conv.init_state(batch, device, dtype),
        }

    def forward(self, x: torch.Tensor, state: Optional[State] = None) -> tuple[torch.Tensor, State]:
        state = self._state(x, state)
        b, t, _ = x.shape
        hh, dh = self.n_heads, self.head_dim
        xm, z = self.up(x).chunk(2, dim=-1)
        xc, conv_state = self.conv(xm, state["conv"])
        xc = F.silu(xc)

        def heads(u: torch.Tensor) -> torch.Tensor:
            return u.view(b, t, hh, dh).transpose(1, 2)

        q, k, v = heads(self.wq(xc)), heads(self.wk(xc)) / math.sqrt(dh), heads(self.wv(xm))
        log_i, f_pre = self.gates(xc).transpose(1, 2).chunk(2, dim=1)
        log_f = F.logsigmoid(f_pre)
        c, n, m = state["c"], state["n"], state["m"]
        outs = []
        for s in range(0, t, self.chunk_size):
            sl = slice(s, s + self.chunk_size)
            h, c, n, m = _mlstm_chunk(
                q[:, :, sl], k[:, :, sl], v[:, :, sl], log_i[..., sl], log_f[..., sl], c, n, m
            )
            outs.append(h)
        h = torch.cat(outs, dim=2).transpose(1, 2).reshape(b, t, self.inner)
        y = (self.norm(h) + self.skip * xc) * F.silu(z)
        return self.down(y), {"c": c, "n": n, "m": m, "conv": conv_state}


class MinGRU(RecurrentMixer):
    """Minimal GRU (Feng et al., 2024): ``h_t = (1 - z_t) h_{t-1} + z_t h~_t``.

    Gates depend only on ``x_t``, so the whole sequence is one parallel scan.
    """

    def __init__(self, d_model: int, expand: int = 1):
        super().__init__()
        self.d_model, self.inner = d_model, expand * d_model
        self.proj = nn.Linear(d_model, 2 * self.inner)
        self.out = nn.Linear(self.inner, d_model)

    def init_state(self, batch: int, device=None, dtype=None) -> State:
        return {"h": torch.zeros(batch, self.inner, device=device, dtype=dtype)}

    def forward(self, x: torch.Tensor, state: Optional[State] = None) -> tuple[torch.Tensor, State]:
        state = self._state(x, state)
        z, cand = self.proj(x).chunk(2, dim=-1)
        z = torch.sigmoid(z)
        h = linear_scan(1 - z, z * cand, state["h"], dim=1)
        return self.out(h), {"h": h[:, -1]}


class RGLRU(RecurrentMixer):
    """Hawk / Griffin recurrent block with the RG-LRU (De et al., 2024).

    Two branches: ``GELU(W_g x)`` gates the output of ``W_x x -> causal conv ->
    RG-LRU``, where ``a_t = sigmoid(Lambda)^(c r_t)`` and
    ``h_t = a_t h_{t-1} + sqrt(1 - a_t^2) (i_t * x_t)``.
    """

    def __init__(self, d_model: int, expand: float = 1.0, conv_kernel: int = 4, c: float = 8.0):
        super().__init__()
        inner = int(round(expand * d_model))
        self.d_model, self.inner, self.c = d_model, inner, c
        self.gate = nn.Linear(d_model, inner)
        self.inp = nn.Linear(d_model, inner)
        self.conv = ShortConv(inner, max(conv_kernel, 1))
        self.w_r = nn.Linear(inner, inner)
        self.w_i = nn.Linear(inner, inner)
        # a^c ~ U(0.9, 0.999) at r = 1 (Griffin initialisation)
        a = torch.empty(inner).uniform_(0.9, 0.999) ** (1.0 / c)
        self.lam = nn.Parameter(torch.log(a / (1 - a)))
        self.out = nn.Linear(inner, d_model)

    def init_state(self, batch: int, device=None, dtype=None) -> State:
        return {
            "h": torch.zeros(batch, self.inner, device=device, dtype=dtype),
            "conv": self.conv.init_state(batch, device, dtype),
        }

    def forward(self, x: torch.Tensor, state: Optional[State] = None) -> tuple[torch.Tensor, State]:
        state = self._state(x, state)
        gate = F.gelu(self.gate(x))
        u, conv_state = self.conv(self.inp(x), state["conv"])
        r, i = torch.sigmoid(self.w_r(u)), torch.sigmoid(self.w_i(u))
        log_a = -self.c * r * F.softplus(-self.lam)
        mult = torch.sqrt((-torch.expm1(2 * log_a)).clamp_min(1e-12))
        h = linear_scan(log_a.exp(), mult * i * u, state["h"], dim=1)
        return self.out(h * gate), {"h": h[:, -1], "conv": conv_state}


class Mamba2(RecurrentMixer):
    """Mamba-2 layer (Dao & Gu, 2024): selective SSM with scalar decay per head.

    ``S_t = exp(dt_t A) S_{t-1} + B_t (dt_t x_t)^T``, ``y_t = S_t^T C_t + D x_t``,
    computed with `chunked_gla` (the state-space duality form), followed by a
    SiLU-gated RMSNorm.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        head_dim: int = 16,
        expand: int = 2,
        conv_kernel: int = 4,
        chunk_size: int = 64,
        dt_min: float = 1e-3,
        dt_max: float = 0.1,
    ):
        super().__init__()
        inner = expand * d_model
        if inner % head_dim:
            raise ValueError(f"expand*d_model={inner} is not divisible by head_dim={head_dim}")
        self.d_model, self.inner, self.d_state = d_model, inner, d_state
        self.head_dim, self.n_heads, self.chunk_size = head_dim, inner // head_dim, chunk_size
        self.in_proj = nn.Linear(d_model, 2 * inner + 2 * d_state + self.n_heads)
        self.conv = ShortConv(inner + 2 * d_state, max(conv_kernel, 1))
        dt = torch.exp(
            torch.rand(self.n_heads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        )
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus
        self.a_log = nn.Parameter(torch.log(torch.empty(self.n_heads).uniform_(1, 16)))
        self.d_skip = nn.Parameter(torch.ones(self.n_heads))
        self.norm = RMSNorm(inner)
        self.out = nn.Linear(inner, d_model)

    def init_state(self, batch: int, device=None, dtype=None) -> State:
        return {
            "ssm": torch.zeros(
                batch, self.n_heads, self.d_state, self.head_dim, device=device, dtype=dtype
            ),
            "conv": self.conv.init_state(batch, device, dtype),
        }

    def forward(self, x: torch.Tensor, state: Optional[State] = None) -> tuple[torch.Tensor, State]:
        state = self._state(x, state)
        b, t, _ = x.shape
        hh, p, n = self.n_heads, self.head_dim, self.d_state
        z, xbc, dt = self.in_proj(x).split([self.inner, self.inner + 2 * n, hh], dim=-1)
        xbc, conv_state = self.conv(xbc, state["conv"])
        xs, bm, cm = F.silu(xbc).split([self.inner, n, n], dim=-1)
        dt = F.softplus(dt + self.dt_bias).transpose(1, 2)  # (B, H, T)
        log_decay = -torch.exp(self.a_log)[:, None] * dt
        xh = xs.view(b, t, hh, p).transpose(1, 2)  # (B, H, T, P)
        y, ssm = chunked_gla(
            cm.unsqueeze(1).expand(b, hh, t, n),
            bm.unsqueeze(1).expand(b, hh, t, n),
            xh * dt.unsqueeze(-1),
            log_decay,
            state["ssm"],
            chunk_size=self.chunk_size,
        )
        y = y + self.d_skip[:, None, None] * xh
        y = y.transpose(1, 2).reshape(b, t, self.inner)
        y = self.norm(y * F.silu(z))
        return self.out(y), {"ssm": ssm, "conv": conv_state}


MIXERS: dict[str, type[RecurrentMixer]] = {
    "slstm": SLSTM,
    "mlstm": MLSTM,
    "mingru": MinGRU,
    "rglru": RGLRU,
    "mamba2": Mamba2,
}


def make_mixer(kind: str, d_model: int, **kwargs) -> RecurrentMixer:
    """Build a mixer by name (see `MIXERS`); unknown keyword arguments raise."""
    if kind not in MIXERS:
        raise ValueError(f"Unknown mixer '{kind}'; available: {sorted(MIXERS)}")
    return MIXERS[kind](d_model, **kwargs)


class SwiGLU(nn.Module):
    """Gated feed-forward: ``W_3 (SiLU(W_1 x) * W_2 x)``."""

    def __init__(self, d_model: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * hidden)
        self.w3 = nn.Linear(hidden, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, g = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * g))


class RecurrentBlock(nn.Module):
    """Pre-norm residual block: ``x + mixer(norm(x))`` then ``x + SwiGLU(norm(x))``.

    Args:
        d_model: width.
        mixer: a `MIXERS` name or a ready `RecurrentMixer`.
        ffn_mult: SwiGLU hidden size as a multiple of ``d_model`` (0 disables).
        dropout: residual dropout.
        mixer_kwargs: forwarded to `make_mixer`.
    """

    def __init__(
        self,
        d_model: int,
        mixer: Union[str, RecurrentMixer] = "slstm",
        ffn_mult: float = 4 / 3,
        dropout: float = 0.0,
        mixer_kwargs: Optional[dict] = None,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = (
            mixer
            if isinstance(mixer, nn.Module)
            else make_mixer(mixer, d_model, **(mixer_kwargs or {}))
        )
        self.ffn = None
        if ffn_mult > 0:
            self.norm2 = RMSNorm(d_model)
            self.ffn = SwiGLU(d_model, max(8, int(round(ffn_mult * d_model))), dropout)
        self.drop = nn.Dropout(dropout)

    def init_state(self, batch: int, device=None, dtype=None) -> State:
        return self.mixer.init_state(batch, device, dtype)

    def forward(self, x: torch.Tensor, state: Optional[State] = None) -> tuple[torch.Tensor, State]:
        y, state = self.mixer(self.norm1(x), state)
        x = x + self.drop(y)
        if self.ffn is not None:
            x = x + self.drop(self.ffn(self.norm2(x)))
        return x, state


class RecurrentStack(nn.Module):
    """A stack of `RecurrentBlock` s with a final norm.

    ``mixer`` may be one name or a per-layer list, which builds hybrids such as
    xLSTM[7:1] (``["mlstm"] * 7 + ["slstm"]``) or Griffin-style mixes.
    """

    def __init__(
        self,
        d_model: int,
        n_layers: int,
        mixer: Union[str, Sequence[str]] = "slstm",
        ffn_mult: float = 4 / 3,
        dropout: float = 0.0,
        mixer_kwargs: Optional[dict] = None,
    ):
        super().__init__()
        kinds = [mixer] * n_layers if isinstance(mixer, str) else list(mixer)
        if len(kinds) != n_layers:
            raise ValueError(f"got {len(kinds)} mixer kinds for {n_layers} layers")
        kwargs = mixer_kwargs or {}
        per_kind = _nested(kwargs)
        self.blocks = nn.ModuleList(
            RecurrentBlock(d_model, k, ffn_mult, dropout, kwargs.get(k, {}) if per_kind else kwargs)
            for k in kinds
        )
        self.norm = RMSNorm(d_model)

    def init_state(self, batch: int, device=None, dtype=None) -> list[State]:
        return [blk.init_state(batch, device, dtype) for blk in self.blocks]

    def forward(
        self, x: torch.Tensor, state: Optional[list[State]] = None
    ) -> tuple[torch.Tensor, list[State]]:
        state = state if state is not None else [None] * len(self.blocks)
        new_state = []
        for blk, s in zip(self.blocks, state):
            x, s = blk(x, s)
            new_state.append(s)
        return self.norm(x), new_state

    def step(
        self, x: torch.Tensor, state: Optional[list[State]] = None
    ) -> tuple[torch.Tensor, list[State]]:
        y, state = self(x.unsqueeze(1), state)
        return y.squeeze(1), state


def _nested(kwargs: dict) -> bool:
    # {"slstm": {...}, "mlstm": {...}} gives per-kind kwargs; a flat dict applies to every layer
    return bool(kwargs) and all(k in MIXERS and isinstance(v, dict) for k, v in kwargs.items())


def detach_state(state):
    """Detach a state (dict, list of dicts or tensor) for truncated BPTT."""
    if isinstance(state, torch.Tensor):
        return state.detach()
    if isinstance(state, dict):
        return {k: detach_state(v) for k, v in state.items()}
    if isinstance(state, (list, tuple)):
        return type(state)(detach_state(s) for s in state)
    return state
