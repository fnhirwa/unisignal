"""Tests for the BaseSignalSeparator contract."""

import torch

from .mocks import _TinySeparator


def test_separator_forward_with_sources():
    model = _TinySeparator(num_sources=2)
    mixture = torch.randn(4, 1, 1000)
    sources = torch.randn(4, 2, 1000)
    out = model(mixture, sources=sources)
    assert out["loss"] is not None
    assert out["estimates"].shape == (4, 2, 1000)


def test_separator_forward_without_sources():
    model = _TinySeparator(num_sources=3)
    out = model(torch.randn(2, 1, 500))
    assert out["loss"] is None
    assert out["estimates"].shape[1] == 3


def test_separator_si_snr_loss_used():
    model = _TinySeparator()
    mixture = torch.randn(2, 1, 256)
    sources = torch.randn(2, 2, 256)
    out = model(mixture, sources=sources)
    assert torch.isfinite(out["loss"])


def test_pairwise_si_snr_matches_direct():
    from signalkit.base import pairwise_si_snr, si_snr_loss

    est, ref = torch.randn(3, 2, 400), torch.randn(3, 2, 400)
    pair = pairwise_si_snr(est, ref)
    assert pair.shape == (3, 2, 2)
    diag_mean = torch.diagonal(pair, dim1=1, dim2=2).mean()
    assert torch.allclose(-diag_mean, si_snr_loss(est, ref), atol=1e-4)


def test_pit_recovers_swapped_sources():
    from signalkit.base import pit_si_snr, reorder_sources

    ref = torch.randn(4, 3, 800)
    perm = torch.tensor([2, 0, 1])
    est = ref[:, perm] + 0.01 * torch.randn(4, 3, 800)
    best, best_perm = pit_si_snr(est, ref)
    assert (best > 30).all()
    reordered = reorder_sources(est, best_perm)
    assert torch.allclose(reordered, ref, atol=0.1)


def test_pit_loss_invariant_to_permutation():
    from signalkit.base import pit_si_snr_loss

    est, ref = torch.randn(2, 2, 300), torch.randn(2, 2, 300)
    assert torch.allclose(pit_si_snr_loss(est, ref), pit_si_snr_loss(est.flip(1), ref))


def test_pit_handles_multichannel_sources():
    from signalkit.base import pit_si_snr_loss

    est, ref = torch.randn(2, 2, 3, 100), torch.randn(2, 2, 3, 100)
    assert torch.isfinite(pit_si_snr_loss(est, ref))


def test_si_snr_scale_invariant():
    from signalkit.base import si_snr_loss

    ref = torch.randn(2, 2, 500)
    est = ref + 0.1 * torch.randn_like(ref)
    assert torch.allclose(si_snr_loss(est, ref), si_snr_loss(5 * est, ref), atol=1e-4)


def test_fixed_order_loss_option():
    model = _TinySeparator()
    model.config.permutation_invariant = False
    out = model(torch.randn(2, 1, 64), sources=torch.randn(2, 2, 64))
    assert torch.isfinite(out["loss"])
