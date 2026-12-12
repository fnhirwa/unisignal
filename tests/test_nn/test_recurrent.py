"""Recurrent mixers: streaming parity, chunking invariance, gradients."""

import pytest
import torch

from unisignal.nn.recurrent import (
    MIXERS,
    MLSTM,
    SLSTM,
    RecurrentBlock,
    RecurrentStack,
    detach_state,
    make_mixer,
)

KINDS = sorted(MIXERS)
SMALL = {
    "slstm": {"n_heads": 2},
    "mlstm": {"n_heads": 2, "chunk_size": 5},
    "mingru": {},
    "rglru": {},
    "mamba2": {"d_state": 4, "head_dim": 8, "chunk_size": 4},
}


def build(kind, d=16):
    torch.manual_seed(0)
    return make_mixer(kind, d, **SMALL[kind]).double().eval()


@pytest.mark.parametrize("kind", KINDS)
def test_step_by_step_matches_full_sequence(kind):
    m = build(kind)
    x = torch.randn(3, 13, 16, dtype=torch.float64)
    y, final = m(x)
    state, ys = None, []
    for t in range(x.shape[1]):
        y_t, state = m.step(x[:, t], state)
        ys.append(y_t)
    assert torch.allclose(torch.stack(ys, 1), y, atol=1e-8)
    for key in final:
        assert torch.allclose(state[key], final[key], atol=1e-8), key


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("cuts", [(1,), (6,), (3, 4, 11)])
def test_pieces_with_carried_state_match(kind, cuts):
    m = build(kind)
    x = torch.randn(2, 13, 16, dtype=torch.float64)
    y_full, _ = m(x)
    bounds = [0, *cuts, x.shape[1]]
    state, ys = None, []
    for a, b in zip(bounds[:-1], bounds[1:]):
        y, state = m(x[:, a:b], state)
        ys.append(y)
    assert torch.allclose(torch.cat(ys, 1), y_full, atol=1e-8)


@pytest.mark.parametrize("kind", KINDS)
def test_gradients_reach_every_parameter(kind):
    torch.manual_seed(0)
    m = make_mixer(kind, 16, **SMALL[kind])
    x = torch.randn(2, 9, 16, requires_grad=True)
    y, _ = m(x)
    assert y.shape == x.shape
    y.pow(2).mean().backward()
    assert torch.isfinite(x.grad).all()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


@pytest.mark.parametrize("kind", KINDS)
def test_empty_chunk_keeps_state(kind):
    m = build(kind)
    x = torch.randn(2, 5, 16, dtype=torch.float64)
    _, s = m(x)
    y, s2 = m(x[:, :0], s)
    assert y.shape == (2, 0, 16)
    assert all(torch.equal(s[k], s2[k]) for k in s)


@pytest.mark.parametrize("kind", KINDS)
def test_causal(kind):
    m = build(kind)
    x = torch.randn(1, 10, 16, dtype=torch.float64)
    x2 = x.clone()
    x2[:, 6:] += 5.0
    assert torch.allclose(m(x)[0][:, :6], m(x2)[0][:, :6])


def test_mlstm_chunk_size_does_not_change_result():
    torch.manual_seed(0)
    m = MLSTM(16, n_heads=4, chunk_size=64).double()
    x = torch.randn(2, 37, 16, dtype=torch.float64)
    y_big, s_big = m(x)
    m.chunk_size = 3
    y_small, s_small = m(x)
    assert torch.allclose(y_big, y_small, atol=1e-8)
    assert torch.allclose(s_big["c"], s_small["c"], atol=1e-8)


def test_slstm_stable_on_long_large_inputs():
    torch.manual_seed(0)
    m = SLSTM(16, n_heads=4)
    y, s = m(50 * torch.randn(1, 400, 16))
    assert torch.isfinite(y).all()
    assert (s["n"] >= 1 - 1e-5).all()  # normaliser never collapses


def test_hybrid_stack_streams_and_detaches():
    torch.manual_seed(0)
    stack = RecurrentStack(
        16,
        4,
        mixer=["mlstm", "slstm", "mamba2", "rglru"],
        mixer_kwargs={"mlstm": {"n_heads": 2}, "mamba2": {"head_dim": 8}},
    ).double()
    stack.eval()
    x = torch.randn(2, 11, 16, dtype=torch.float64)
    y, _ = stack(x)
    y1, s = stack(x[:, :4])
    s = detach_state(s)
    y2, _ = stack(x[:, 4:], s)
    assert torch.allclose(torch.cat([y1, y2], 1), y, atol=1e-8)
    assert all(not t.requires_grad for st in s for t in st.values())
    assert len(stack.init_state(2)) == 4


def test_block_flat_kwargs_and_errors():
    blk = RecurrentBlock(16, "mingru", ffn_mult=0, mixer_kwargs={"expand": 2})
    assert blk.mixer.inner == 32 and blk.ffn is None
    with pytest.raises(ValueError, match="Unknown mixer"):
        make_mixer("lstm9000", 16)
    with pytest.raises(ValueError, match="divisible"):
        SLSTM(10, n_heads=4)
    with pytest.raises(ValueError, match="layers"):
        RecurrentStack(16, 3, mixer=["slstm"])
