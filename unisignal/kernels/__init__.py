"""Optional fused GPU kernels (Triton) for the recurrent layers.

Kernels are used automatically for CUDA tensors when Triton is importable;
everything has a pure-PyTorch fallback with identical semantics.

* `fused_slstm` - the whole sLSTM recurrence in one persistent kernel per
  (batch block, head), with a hand-written backward kernel.
* `fused_linear_scan` - ``h_t = a_t h_{t-1} + b_t`` scanned in time,
  parallel over channels, with a reverse-scan backward.

Set ``UNISIGNAL_DISABLE_TRITON=1`` (or call ``set_triton_enabled(False)``)
to force the PyTorch paths, e.g. for debugging.
"""

from __future__ import annotations

import os

import torch

__all__ = ["HAS_TRITON", "set_triton_enabled", "triton_enabled", "use_triton_for"]

try:  # Triton ships with Linux CUDA wheels of PyTorch; absent elsewhere
    import triton  # noqa: F401

    HAS_TRITON = True
except Exception:  # pragma: no cover - depends on the platform
    HAS_TRITON = False

_ENABLED = os.environ.get("UNISIGNAL_DISABLE_TRITON", "0") != "1"


def set_triton_enabled(enabled: bool) -> None:
    """Globally enable or disable the Triton kernels."""
    global _ENABLED
    _ENABLED = bool(enabled)


def triton_enabled() -> bool:
    return HAS_TRITON and _ENABLED


def use_triton_for(*tensors: torch.Tensor) -> bool:
    """True if the fused kernels can run on these tensors (CUDA, fp32/fp16/bf16)."""
    return triton_enabled() and all(
        t.is_cuda and t.dtype in (torch.float32, torch.float16, torch.bfloat16) for t in tensors
    )
