"""Fused Triton kernels must match the PyTorch reference paths (GPU only)."""

import pytest
import torch

from unisignal import kernels
from unisignal.nn.recurrent import RGLRU, SLSTM, MinGRU, RecurrentStack
from unisignal.nn.scan import linear_scan

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and kernels.HAS_TRITON), reason="needs CUDA and Triton"
)


@pytest.fixture(autouse=True)
def full_fp32_matmuls():
    """The reference path uses cuBLAS; other tests (the trainer) may enable TF32 globally."""
    old = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


@pytest.fixture
def reference():
    """Context switch: run a callable with the fused kernels disabled."""

    def run(fn, *args):
        kernels.set_triton_enabled(False)
        try:
            return fn(*args)
        finally:
            kernels.set_triton_enabled(True)

    return run


def _grads(module, x, fn):
    module.zero_grad()
    x = x.clone().requires_grad_(True)
    out = fn(module, x)
    out.backward(torch.ones_like(out) * 0.01 + out.detach() * 0.1)
    return out.detach(), x.grad, {n: p.grad.clone() for n, p in module.named_parameters()}


def _close(a, b, rtol=1e-4, atol=1e-5):
    assert torch.allclose(a, b, rtol=rtol, atol=atol), (a - b).abs().max().item()


@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("with_h0", [False, True])
def test_linear_scan_matches_reference(dim, with_h0, reference):
    torch.manual_seed(0)
    shape = [3, 5, 7]
    shape[dim] = 300
    a = torch.rand(shape, device="cuda", requires_grad=True)
    b = torch.randn(shape, device="cuda", requires_grad=True)
    h0_shape = [s for i, s in enumerate(shape) if i != dim]
    h0 = torch.randn(h0_shape, device="cuda", requires_grad=True) if with_h0 else None

    def run():
        out = linear_scan(a, b, h0, dim=dim)
        g = torch.autograd.grad(
            (out * out.detach().sin()).sum(), [a, b] + ([h0] if with_h0 else [])
        )
        return out, g

    out, grads = run()
    ref_out, ref_grads = reference(run)
    _close(out, ref_out)
    for g, r in zip(grads, ref_grads):
        _close(g, r, rtol=1e-3, atol=1e-4)


def test_linear_scan_broadcast_decay_gradient(reference):
    a = torch.rand(2, 50, 1, device="cuda", requires_grad=True)
    b = torch.randn(2, 50, 8, device="cuda")

    def run():
        return torch.autograd.grad(linear_scan(a, b, dim=1).sum(), a)[0]

    _close(run(), reference(run), rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("d_model,n_heads", [(32, 2), (64, 2), (128, 2), (64, 4)])
@pytest.mark.parametrize("batch", [1, 5, 19])
def test_fused_slstm_matches_loop(d_model, n_heads, batch, reference):
    torch.manual_seed(0)
    m = SLSTM(d_model, n_heads=n_heads).cuda()
    x = torch.randn(batch, 23, d_model, device="cuda")

    def fn(mod, inp):
        return mod(inp)[0]

    out, gx, gp = _grads(m, x, fn)
    ref_out, ref_gx, ref_gp = reference(_grads, m, x, fn)
    _close(out, ref_out)
    _close(gx, ref_gx, rtol=1e-3, atol=1e-4)
    for name in gp:
        _close(gp[name], ref_gp[name], rtol=1e-3, atol=1e-4)


def test_fused_slstm_state_carry_and_state_gradients(reference):
    torch.manual_seed(0)
    m = SLSTM(64, n_heads=2).cuda()
    x = torch.randn(3, 30, 64, device="cuda")
    y_full, s_full = m(x)
    y1, s = m(x[:, :11])
    y2, s = m(x[:, 11:], s)
    _close(torch.cat([y1, y2], 1), y_full)
    for k in ("h", "c", "n", "m"):
        _close(s[k], s_full[k])

    def chained(mod, inp):  # gradients through the carried c, n and h
        y_a, st = mod(inp[:, :13])
        y_b, _ = mod(inp[:, 13:], st)
        return torch.cat([y_a, y_b], 1)

    out, gx, gp = _grads(m, x, chained)
    ref_out, ref_gx, ref_gp = reference(_grads, m, x, chained)
    _close(gx, ref_gx, rtol=1e-3, atol=1e-4)
    _close(gp["r"], ref_gp["r"], rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("cls", [MinGRU, RGLRU])
def test_scan_mixers_match_reference(cls, reference):
    torch.manual_seed(0)
    m = cls(48).cuda()
    x = torch.randn(4, 70, 48, device="cuda")

    def fn(mod, inp):
        return mod(inp)[0]

    out, gx, gp = _grads(m, x, fn)
    ref_out, ref_gx, ref_gp = reference(_grads, m, x, fn)
    _close(out, ref_out)
    _close(gx, ref_gx, rtol=1e-3, atol=1e-4)


def test_unsupported_head_dim_falls_back():
    m = SLSTM(24, n_heads=2).cuda()  # head_dim 12 < 16: PyTorch loop
    y, _ = m(torch.randn(2, 5, 24, device="cuda"))
    assert torch.isfinite(y).all()


def test_bf16_autocast_training_step():
    torch.manual_seed(0)
    stack = RecurrentStack(64, 2, mixer=["slstm", "rglru"]).cuda()
    x = torch.randn(8, 40, 64, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y, _ = stack(x)
        loss = y.float().pow(2).mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in stack.parameters() if p.grad is not None)
