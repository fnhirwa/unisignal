import math

import torch


def sine(freq, sr, seconds=1.0, channels=1, amp=1.0):
    t = torch.arange(int(sr * seconds), dtype=torch.float32) / sr
    return (amp * torch.sin(2 * math.pi * freq * t)).repeat(channels, 1)


def dominant_freq(x, sr):
    spec = torch.fft.rfft(x, dim=-1).abs()
    idx = spec.argmax(dim=-1)
    return idx.float() * sr / x.shape[-1]


requires_cuda = None
try:
    import pytest

    requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
except ImportError:  # pragma: no cover
    pass
