"""Tests for MiniRocket: backend parity, reference correctness, and accuracy."""

import numpy as np
import pytest
import torch

from signalkit._ext import HAS_MINIROCKET_EXT
from signalkit.data import SyntheticSignalDataset
from signalkit.models.general.rocket import (
    KERNEL_INDICES,
    MiniRocketClassifier,
    MiniRocketConfig,
    _dilations,
    _quantiles,
    fit_minirocket,
    transform_minirocket,
)

requires_ext = pytest.mark.skipif(not HAS_MINIROCKET_EXT, reason="Cython extension not built")


def _naive_features(x: np.ndarray, p) -> np.ndarray:
    """Direct per-kernel convolution + PPV, straight from the paper."""
    n, c, length = x.shape
    feats = np.zeros((n, p.num_features), np.float32)
    starts = np.concatenate([[0], np.cumsum(p.num_channels_per_combination)[:-1]])
    for i in range(n):
        fs = 0
        for di, d in enumerate(p.dilations):
            pad = 4 * d
            xp = np.pad(x[i], ((0, 0), (pad, pad)))
            for k in range(84):
                w = -np.ones(9, np.float32)
                w[KERNEL_INDICES[k]] = 2.0
                combo = di * 84 + k
                n_ch = p.num_channels_per_combination[combo]
                ch = p.channel_indices[starts[combo] : starts[combo] + n_ch]
                conv = np.zeros(length, np.float32)
                for ch_i in ch:
                    for j in range(9):
                        conv += w[j] * xp[ch_i, j * d : j * d + length]
                lo, hi = (0, length) if (di + k) % 2 == 0 else (d * 4, length - d * 4)
                if hi <= lo:
                    lo, hi = 0, length
                for f in range(p.num_features_per_dilation[di]):
                    feats[i, fs] = (conv[lo:hi] > p.biases[fs]).mean()
                    fs += 1
    return feats


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((6, 3, 64)).astype(np.float32)
    return x, fit_minirocket(x, num_features=840, max_dilations_per_kernel=8, seed=1)


def test_dilations_and_feature_count():
    dil, nfpd = _dilations(512, 10_000, 32)
    assert dil[0] == 1 and dil[-1] <= (512 - 1) // 8
    assert 84 * nfpd.sum() == 9996
    q = _quantiles(100)
    assert ((q > 0) & (q < 1)).all()


def test_torch_backend_matches_naive(data):
    x, p = data
    ours = transform_minirocket(torch.from_numpy(x), p, backend="torch").numpy()
    ref = _naive_features(x, p)
    assert ours.shape == ref.shape == (6, p.num_features)
    assert np.abs(ours - ref).max() < 1e-6 + 1.0 / 64  # allow one boundary tie flip


@requires_ext
def test_cython_matches_torch(data):
    x, p = data
    xt = torch.from_numpy(x)
    a = transform_minirocket(xt, p, backend="cython")
    b = transform_minirocket(xt, p, backend="torch")
    mismatch = (a - b).abs().gt(1e-6).float().mean().item()
    assert mismatch < 0.002  # float summation order may flip rare exact ties
    single = transform_minirocket(xt, p, backend="cython", num_threads=1)
    assert torch.equal(a, single)


def test_univariate_2d_input_and_errors():
    x = np.random.randn(4, 100).astype(np.float32)
    p = fit_minirocket(x, num_features=168, seed=0)
    assert p.num_channels_per_combination.max() == 1
    out = transform_minirocket(torch.from_numpy(x), p, backend="torch")
    assert out.shape == (4, p.num_features)
    with pytest.raises(ValueError):
        transform_minirocket(torch.from_numpy(x), p, backend="numba")
    with pytest.raises(ValueError):
        fit_minirocket(np.zeros((2, 1, 5), np.float32))


def test_classifier_ridge_learns_and_round_trips(tmp_path):
    train = SyntheticSignalDataset(num_samples=80, num_classes=4, length=128, noise_std=0.5)
    test = SyntheticSignalDataset(num_samples=40, num_classes=4, length=128, noise_std=0.5, seed=3)
    xtr = torch.stack([train[i]["signal"] for i in range(len(train))])
    ytr = torch.tensor(train.get_labels())
    xte = torch.stack([test[i]["signal"] for i in range(len(test))])
    yte = torch.tensor(test.get_labels())
    cfg = MiniRocketConfig(in_channels=1, num_classes=4, seq_length=128, num_features=2000)
    model = MiniRocketClassifier(cfg)
    with pytest.raises(RuntimeError):
        model(xtr)
    model.fit_transform_parameters(xtr)
    alpha = model.fit_ridge(xtr, ytr)
    assert alpha > 0
    acc = (model.predict(xte) == yte).float().mean().item()
    assert acc > 0.9
    model.save_pretrained(tmp_path)
    loaded = MiniRocketClassifier.from_pretrained(tmp_path)
    assert torch.equal(loaded.predict(xte), model.predict(xte))
    with pytest.raises(ValueError):
        model.fit_transform_parameters(torch.randn(3, 2, 128))


def test_classifier_head_is_only_trainable_part():
    cfg = MiniRocketConfig(in_channels=2, num_classes=3, seq_length=64, num_features=336)
    model = MiniRocketClassifier(cfg).fit_transform_parameters(torch.randn(10, 2, 64))
    out = model(torch.randn(4, 2, 64), labels=torch.tensor([0, 1, 2, 0]))
    out["loss"].backward()
    assert model.classifier.weight.grad is not None
    assert [n for n, _ in model.named_parameters()] == ["classifier.weight", "classifier.bias"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_minirocket_cuda(data):
    x, p = data
    cpu = transform_minirocket(torch.from_numpy(x), p, backend="torch")
    gpu = transform_minirocket(torch.from_numpy(x).cuda(), p, backend="auto")
    assert gpu.is_cuda
    assert (cpu - gpu.cpu()).abs().gt(1e-6).float().mean() < 0.002
