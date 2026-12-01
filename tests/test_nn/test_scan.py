"""Parallel scans must equal their sequential definitions exactly."""

import pytest
import torch

from unisignal.nn.scan import chunked_gla, gla_step, linear_scan


def naive_linear(a, b, h0=None):
    h = torch.zeros(b.shape[:-1], dtype=b.dtype) if h0 is None else h0
    out = []
    for t in range(b.shape[-1]):
        h = a[..., t] * h + b[..., t]
        out.append(h)
    return torch.stack(out, dim=-1)


def naive_gla(q, k, v, g, s0=None):
    b, h, t, dk = q.shape
    s = torch.zeros(b, h, dk, v.shape[-1], dtype=q.dtype) if s0 is None else s0
    ys = []
    for i in range(t):
        y, s = gla_step(q[:, :, i], k[:, :, i], v[:, :, i], g[:, :, i], s)
        ys.append(y)
    return torch.stack(ys, dim=2), s


@pytest.mark.parametrize("t", [1, 2, 7, 64, 100])
def test_linear_scan_matches_loop(t):
    torch.manual_seed(t)
    a = torch.rand(3, 5, t, dtype=torch.float64)
    b = torch.randn(3, 5, t, dtype=torch.float64)
    h0 = torch.randn(3, 5, dtype=torch.float64)
    assert torch.allclose(linear_scan(a, b), naive_linear(a, b))
    assert torch.allclose(linear_scan(a, b, h0), naive_linear(a, b, h0))


def test_linear_scan_is_stable_for_extreme_decays():
    # tiny decays would overflow any cumprod-division formulation
    a = torch.full((2, 500), 1e-6)
    a[:, ::7] = 1.0
    b = torch.randn(2, 500)
    out = linear_scan(a, b)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, naive_linear(a, b), atol=1e-5)


def test_linear_scan_broadcasts_decay_and_backprops():
    a = torch.rand(4, 1, 30, requires_grad=True)
    b = torch.randn(4, 6, 30, requires_grad=True)
    linear_scan(a, b).sum().backward()
    assert a.grad.shape == a.shape and torch.isfinite(a.grad).all()


@pytest.mark.parametrize("t,chunk", [(1, 4), (13, 4), (64, 16), (50, 64), (33, 8)])
def test_chunked_gla_matches_recurrence(t, chunk):
    torch.manual_seed(0)
    b, h, dk, dv = 2, 3, 4, 5
    q, k = (
        torch.randn(b, h, t, dk, dtype=torch.float64),
        torch.randn(b, h, t, dk, dtype=torch.float64),
    )
    v = torch.randn(b, h, t, dv, dtype=torch.float64)
    g = -torch.rand(b, h, t, dtype=torch.float64) * 3
    s0 = torch.randn(b, h, dk, dv, dtype=torch.float64)
    y, s = chunked_gla(q, k, v, g, s0, chunk_size=chunk)
    y_ref, s_ref = naive_gla(q, k, v, g, s0)
    assert torch.allclose(y, y_ref) and torch.allclose(s, s_ref)


def test_chunked_gla_streams_in_pieces():
    torch.manual_seed(1)
    q, k = torch.randn(1, 2, 40, 3), torch.randn(1, 2, 40, 3)
    v, g = torch.randn(1, 2, 40, 4), -torch.rand(1, 2, 40)
    y_full, s_full = chunked_gla(q, k, v, g, chunk_size=8)
    y1, s1 = chunked_gla(q[:, :, :17], k[:, :, :17], v[:, :, :17], g[:, :, :17], chunk_size=8)
    y2, s2 = chunked_gla(q[:, :, 17:], k[:, :, 17:], v[:, :, 17:], g[:, :, 17:], s1, chunk_size=8)
    assert torch.allclose(torch.cat([y1, y2], 2), y_full, atol=1e-5)
    assert torch.allclose(s2, s_full, atol=1e-5)


def test_chunked_gla_no_overflow_with_strong_decay():
    q = k = torch.randn(1, 1, 256, 2)
    v = torch.randn(1, 1, 256, 2)
    g = torch.full((1, 1, 256), -50.0)
    y, s = chunked_gla(q, k, v, g, chunk_size=64)
    assert torch.isfinite(y).all() and torch.isfinite(s).all()
