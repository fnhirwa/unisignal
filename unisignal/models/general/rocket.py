"""MiniRocket: very fast (almost) deterministic time-series features.

Reference: Dempster, Schmidt & Webb (2021), "MiniRocket: A Very Fast (Almost)
Deterministic Transform for Time Series Classification", KDD.
Paper: https://arxiv.org/abs/2012.08791

84 fixed length-9 kernels (weights -1 / +2) at exponentially spaced
dilations; each feature is the proportion of positive values (PPV) of a
convolution output minus a bias drawn from quantiles of the training data.
Multivariate inputs use random channel subsets per kernel/dilation, as in
MiniRocketMultivariate.

Backends for the transform:
    "cython": compiled OpenMP kernel (CPU, parallel over examples)
    "torch":  grouped conv1d + batched PPV (GPU or CPU)
    "auto":   cython for CPU tensors when the extension is built, else torch
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from unisignal._ext import HAS_MINIROCKET_EXT, _minirocket
from unisignal.base.classification import BaseSignalClassifier
from unisignal.core.config import ClassificationConfig
from unisignal.core.registry import register_model

NUM_KERNELS = 84
KERNEL_LENGTH = 9
KERNEL_INDICES = np.array(list(combinations(range(KERNEL_LENGTH), 3)), dtype=np.int32)
BACKENDS = ("auto", "cython", "torch")


def _dilations(length: int, num_features: int, max_dilations_per_kernel: int):
    """Dilations and features per dilation (as in the reference implementation)."""
    num_features_per_kernel = num_features // NUM_KERNELS
    true_max = min(num_features_per_kernel, max_dilations_per_kernel)
    multiplier = num_features_per_kernel / true_max
    max_exponent = math.log2(max(1.0, (length - 1) / (KERNEL_LENGTH - 1)))
    dilations, counts = np.unique(
        np.logspace(0, max_exponent, true_max, base=2).astype(np.int32), return_counts=True
    )
    nfpd = (counts * multiplier).astype(np.int32)
    remainder = num_features_per_kernel - int(nfpd.sum())
    i = 0
    while remainder > 0:
        nfpd[i] += 1
        remainder -= 1
        i = (i + 1) % len(nfpd)
    return dilations.astype(np.int32), nfpd


def _quantiles(n: int) -> np.ndarray:
    """Low-discrepancy sequence in (0, 1) based on the golden ratio."""
    return np.array([(i * ((math.sqrt(5) + 1) / 2)) % 1 for i in range(1, n + 1)], np.float32)


def _channel_subsets(num_channels: int, num_combinations: int, rng: np.random.Generator):
    max_exp = math.log2(min(num_channels, KERNEL_LENGTH) + 1)
    counts = (2 ** rng.uniform(0, max_exp, num_combinations)).astype(np.int32)
    counts = np.clip(counts, 1, num_channels)
    indices = np.concatenate(
        [rng.choice(num_channels, int(c), replace=False) for c in counts]
    ).astype(np.int32)
    return counts, indices


def _conv_single(x: np.ndarray, dilation: int, kernel_index: int, channels: np.ndarray):
    """MiniRocket kernel response for one example (C, L) on a channel subset."""
    length = x.shape[-1]
    xs = x[channels].sum(axis=0)
    a = -xs
    g = 3.0 * xs
    c = np.zeros(length, dtype=np.float32)
    idx = KERNEL_INDICES[kernel_index]
    for j in range(KERNEL_LENGTH):
        off = (j - KERNEL_LENGTH // 2) * dilation
        src_lo, src_hi = max(0, off), min(length, length + off)
        dst_lo = src_lo - off
        seg = a[src_lo:src_hi] + (g[src_lo:src_hi] if j in idx else 0.0)
        c[dst_lo : dst_lo + (src_hi - src_lo)] += seg
    return c


@dataclass
class MiniRocketParameters:
    dilations: np.ndarray
    num_features_per_dilation: np.ndarray
    num_channels_per_combination: np.ndarray
    channel_indices: np.ndarray
    biases: np.ndarray

    @property
    def num_features(self) -> int:
        return int(self.biases.shape[0])


def fit_minirocket(
    X: np.ndarray,
    num_features: int = 10_000,
    max_dilations_per_kernel: int = 32,
    seed: Optional[int] = 0,
) -> MiniRocketParameters:
    """Fit dilations, channel subsets and biases on training data (N, C, L)."""
    X = np.ascontiguousarray(X, dtype=np.float32)
    if X.ndim == 2:
        X = X[:, None, :]
    n, num_channels, length = X.shape
    if length < KERNEL_LENGTH:
        raise ValueError(f"MiniRocket needs series of length >= {KERNEL_LENGTH}")
    rng = np.random.default_rng(seed)
    dilations, nfpd = _dilations(length, num_features, max_dilations_per_kernel)
    combos = len(dilations) * NUM_KERNELS
    counts, indices = _channel_subsets(num_channels, combos, rng)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    quantiles = _quantiles(NUM_KERNELS * int(nfpd.sum()))
    biases = np.zeros(NUM_KERNELS * int(nfpd.sum()), dtype=np.float32)
    fs = 0
    for di, dilation in enumerate(dilations):
        for k in range(NUM_KERNELS):
            combo = di * NUM_KERNELS + k
            ch = indices[starts[combo] : starts[combo] + counts[combo]]
            example = X[rng.integers(n)]
            c = _conv_single(example, int(dilation), k, ch)
            fe = fs + int(nfpd[di])
            biases[fs:fe] = np.quantile(c, quantiles[fs:fe])
            fs = fe
    return MiniRocketParameters(dilations, nfpd, counts, indices, biases)


# ------------------------------------------------------------- transforms


def _transform_cython(X: torch.Tensor, p: MiniRocketParameters, num_threads: int = 0):
    arr = np.ascontiguousarray(X.detach().cpu().numpy(), dtype=np.float32)
    out = _minirocket.transform(
        arr,
        p.dilations,
        p.num_features_per_dilation,
        p.num_channels_per_combination,
        p.channel_indices,
        p.biases,
        KERNEL_INDICES,
        num_threads,
    )
    return torch.from_numpy(out)


def _kernel_weights(device, dtype) -> torch.Tensor:
    w = torch.full((NUM_KERNELS, KERNEL_LENGTH), -1.0, dtype=dtype, device=device)
    idx = torch.as_tensor(KERNEL_INDICES, dtype=torch.long, device=device)
    w.scatter_(1, idx, 2.0)
    return w  # (84, 9)


def _channel_masks(p: MiniRocketParameters, num_channels: int, device) -> torch.Tensor:
    """(D, 84, C) 0/1 masks selecting each combination's channel subset."""
    counts = torch.as_tensor(p.num_channels_per_combination, dtype=torch.long)
    combo = torch.repeat_interleave(torch.arange(len(counts)), counts)
    mask = torch.zeros(len(counts), num_channels)
    mask[combo, torch.as_tensor(p.channel_indices, dtype=torch.long)] = 1.0
    return mask.view(len(p.dilations), NUM_KERNELS, num_channels).to(device)


def _ppv(conv: torch.Tensor, biases: torch.Tensor) -> torch.Tensor:
    """Proportion of positive values: (b, 84, L) x (84, nfd) -> (b, 84, nfd)."""
    return (conv.unsqueeze(2) > biases.unsqueeze(0).unsqueeze(-1)).mean(-1, dtype=conv.dtype)


def _transform_torch(X: torch.Tensor, p: MiniRocketParameters, chunk_size: int = 64):
    device = X.device
    X = X.float()
    n, num_channels, length = X.shape
    w = _kernel_weights(device, X.dtype)
    weight = w.repeat(num_channels, 1).unsqueeze(1)  # (C*84, 1, 9)
    masks = _channel_masks(p, num_channels, device)
    biases = torch.as_tensor(p.biases, device=device)
    out = torch.empty(n, p.num_features, device=device)
    valid_k = torch.arange(NUM_KERNELS, device=device)
    fs = 0
    for di, dilation in enumerate(p.dilations.tolist()):
        nfd = int(p.num_features_per_dilation[di])
        pad = ((KERNEL_LENGTH - 1) * dilation) // 2
        b = biases[fs : fs + NUM_KERNELS * nfd].view(NUM_KERNELS, nfd)
        valid = ((valid_k + di) % 2 == 1).view(1, -1, 1)  # valid-region kernels
        lo, hi = (pad, length - pad) if length - 2 * pad > 0 else (0, length)
        for s in range(0, n, chunk_size):
            xb = X[s : s + chunk_size]
            if num_channels == 1:
                conv = F.conv1d(xb, w.unsqueeze(1), padding=4 * dilation, dilation=dilation)
            else:
                per_ch = F.conv1d(
                    xb, weight, padding=4 * dilation, dilation=dilation, groups=num_channels
                ).view(xb.shape[0], num_channels, NUM_KERNELS, length)
                conv = torch.einsum("bckl,kc->bkl", per_ch, masks[di])
            full = _ppv(conv, b)
            region = _ppv(conv[..., lo:hi].contiguous(), b) if (lo, hi) != (0, length) else full
            feats = torch.where(valid, region, full)
            out[s : s + chunk_size, fs : fs + NUM_KERNELS * nfd] = feats.reshape(xb.shape[0], -1)
        fs += NUM_KERNELS * nfd
    return out


def transform_minirocket(
    X: torch.Tensor,
    params: MiniRocketParameters,
    backend: str = "auto",
    num_threads: int = 0,
    chunk_size: int = 64,
) -> torch.Tensor:
    """PPV features (N, F) for inputs (N, C, L) or (N, L)."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    if X.dim() == 2:
        X = X.unsqueeze(1)
    if backend == "auto":
        backend = "cython" if (HAS_MINIROCKET_EXT and X.device.type == "cpu") else "torch"
    if backend == "cython":
        if not HAS_MINIROCKET_EXT:
            raise RuntimeError("MiniRocket Cython extension not built; use backend='torch'")
        return _transform_cython(X, params, num_threads).to(X.device)
    return _transform_torch(X, params, chunk_size)


# ------------------------------------------------------------------ model


@dataclass
class MiniRocketConfig(ClassificationConfig):
    model_type = "minirocket"

    seq_length: int = 512
    num_features: int = 10_000
    max_dilations_per_kernel: int = 32
    seed: int = 0
    backend: str = "auto"
    num_threads: int = 0
    chunk_size: int = 64

    def validate(self) -> None:
        super().validate()
        if self.seq_length < KERNEL_LENGTH:
            raise ValueError(f"seq_length must be >= {KERNEL_LENGTH}")
        if self.num_features < NUM_KERNELS:
            raise ValueError(f"num_features must be >= {NUM_KERNELS}")
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}")


@register_model(
    name="minirocket",
    domains=["audio", "rf", "biomedical", "general"],
    tasks=["classification"],
    paper="https://arxiv.org/abs/2012.08791",
)
class MiniRocketClassifier(BaseSignalClassifier):
    """MiniRocket features + linear head.

    Workflow::

        model = MiniRocketClassifier(MiniRocketConfig(in_channels=C, seq_length=L, num_classes=K))
        model.fit_transform_parameters(X_train)   # biases, channel subsets, feature scaling
        model.fit_ridge(X_train, y_train)          # closed-form head (small/medium data)
        # ...or train the head with SignalTrainer (large data, as in the paper)

    The transform is fixed (no gradients); only ``classifier`` is trainable.
    """

    config_class = MiniRocketConfig
    _tags = {"variable_length": False}

    def __init__(self, config: MiniRocketConfig):
        super().__init__(config)
        dil, nfpd = _dilations(
            config.seq_length, config.num_features, config.max_dilations_per_kernel
        )
        num_features = NUM_KERNELS * int(nfpd.sum())
        combos = len(dil) * NUM_KERNELS
        max_ch = combos * min(config.in_channels, KERNEL_LENGTH)
        self.register_buffer("dilations", torch.as_tensor(dil))
        self.register_buffer("num_features_per_dilation", torch.as_tensor(nfpd))
        self.register_buffer("num_channels_per_combination", torch.ones(combos, dtype=torch.int32))
        self.register_buffer("channel_indices", torch.zeros(max_ch, dtype=torch.int32))
        self.register_buffer("biases", torch.zeros(num_features))
        self.register_buffer("feature_mean", torch.zeros(num_features))
        self.register_buffer("feature_std", torch.ones(num_features))
        self.register_buffer("fitted", torch.zeros((), dtype=torch.bool))
        self.classifier = nn.Linear(num_features, config.num_classes)

    @property
    def num_features(self) -> int:
        return int(self.biases.numel())

    def parameters_(self) -> MiniRocketParameters:
        counts = self.num_channels_per_combination.cpu().numpy().astype(np.int32)
        return MiniRocketParameters(
            dilations=self.dilations.cpu().numpy().astype(np.int32),
            num_features_per_dilation=self.num_features_per_dilation.cpu().numpy().astype(np.int32),
            num_channels_per_combination=counts,
            channel_indices=self.channel_indices[: int(counts.sum())]
            .cpu()
            .numpy()
            .astype(np.int32),
            biases=self.biases.cpu().numpy().astype(np.float32),
        )

    @torch.no_grad()
    def fit_transform_parameters(self, X: torch.Tensor) -> MiniRocketClassifier:
        """Fit biases / channel subsets on training signals (N, C, L), then
        standardisation statistics of the resulting features."""
        X = torch.as_tensor(X)
        if X.dim() == 2:
            X = X.unsqueeze(1)
        if X.shape[1] != self.config.in_channels or X.shape[-1] != self.config.seq_length:
            raise ValueError(
                f"Expected (N, {self.config.in_channels}, {self.config.seq_length}), "
                f"got {tuple(X.shape)}"
            )
        p = fit_minirocket(
            X.cpu().numpy(),
            self.config.num_features,
            self.config.max_dilations_per_kernel,
            self.config.seed,
        )
        dev = self.biases.device
        self.num_channels_per_combination.copy_(torch.as_tensor(p.num_channels_per_combination))
        self.channel_indices.zero_()
        self.channel_indices[: len(p.channel_indices)] = torch.as_tensor(
            p.channel_indices, device=dev
        )
        self.biases.copy_(torch.as_tensor(p.biases))
        self.fitted.fill_(True)
        feats = self.transform(X.to(dev), normalize=False)
        self.feature_mean.copy_(feats.mean(0))
        self.feature_std.copy_(feats.std(0).clamp_min(1e-6))
        return self

    @torch.no_grad()
    def transform(self, signal: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        if not bool(self.fitted):
            raise RuntimeError("Call fit_transform_parameters(X_train) before using MiniRocket")
        feats = transform_minirocket(
            signal,
            self.parameters_(),
            backend=self.config.backend,
            num_threads=self.config.num_threads,
            chunk_size=self.config.chunk_size,
        ).to(self.biases.device)
        if normalize:
            feats = (feats - self.feature_mean) / self.feature_std
        return feats

    def _forward_features(self, signal: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.transform(signal))

    @torch.no_grad()
    def fit_ridge(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        alphas: Optional[torch.Tensor] = None,
    ) -> float:
        """Closed-form ridge head with leave-one-out alpha selection (like
        ``RidgeClassifierCV``), using one SVD of the feature matrix.

        Returns the chosen alpha.
        """
        feats = self.transform(torch.as_tensor(X).to(self.biases.device)).double()
        y = torch.as_tensor(y, device=feats.device)
        targets = (
            y.double()
            if self.is_multi_label
            else F.one_hot(y.long(), self.num_classes).double() * 2 - 1
        )
        alphas = alphas if alphas is not None else torch.logspace(-3, 3, 10)
        x_mean = feats.mean(0)
        y_mean = targets.mean(0)
        xc, yc = feats - x_mean, targets - y_mean
        u, s, vh = torch.linalg.svd(xc, full_matrices=False)
        uty = u.T @ yc
        best_alpha, best_err, best_w = None, float("inf"), None
        for a in alphas.tolist():
            d = s / (s**2 + a)
            w = vh.T @ (d[:, None] * uty)  # (F, K)
            h = (u**2 * (s**2 / (s**2 + a))).sum(1)  # leverage (diag of hat matrix)
            resid = (yc - xc @ w) / (1 - h).clamp_min(1e-12)[:, None]
            err = resid.pow(2).mean().item()
            if err < best_err:
                best_alpha, best_err, best_w = a, err, w
        self.classifier.weight.copy_(best_w.T.float())
        self.classifier.bias.copy_((y_mean - x_mean @ best_w).float())
        return float(best_alpha)
