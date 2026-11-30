"""Signal representation layer.

SignalData wraps a raw tensor with domain-specific metadata. This enables
automatic transform selection, compatibility checking, and model card
generation without forcing models to depend on the wrapper.

Models receive plain tensors. SignalData is a dataset/pipeline construct.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import torch


@dataclass
class SignalMetadata:
    """Metadata describing a signal's physical and domain properties."""

    sample_rate: Optional[float] = None
    num_channels: int = 1
    is_complex: bool = False
    duration_seconds: Optional[float] = None
    domain: Optional[str] = None  # "audio", "rf", "biomedical", "general"
    channel_names: Optional[list[str]] = None
    # RF-specific
    center_frequency: Optional[float] = None
    bandwidth: Optional[float] = None
    snr_db: Optional[float] = None
    # Biomedical-specific
    electrode_montage: Optional[str] = None
    # Extensible
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def num_samples(self) -> Optional[int]:
        if self.sample_rate is not None and self.duration_seconds is not None:
            return int(self.sample_rate * self.duration_seconds)
        return None


@dataclass
class SignalData:
    """A signal tensor paired with its metadata.

    Tensor layout conventions:
        Real signals:    (channels, time)
        Complex signals: (channels, time, 2)  -- interleaved [real, imag]
        Spectrograms:    (channels, freq_bins, time_frames)

    The interleaved complex layout is chosen over torch.complex64 for
    compatibility with ONNX export, TVM Relax, and older PyTorch ops.
    """

    tensor: torch.Tensor
    metadata: SignalMetadata = field(default_factory=SignalMetadata)
    label: Optional[Any] = None

    def __post_init__(self):
        if self.metadata.is_complex and self.tensor.shape[-1] != 2:
            raise ValueError(
                f"Complex signal tensor must have last dim=2, got shape {self.tensor.shape}"
            )

    @property
    def num_channels(self) -> int:
        return self.tensor.shape[0]

    @property
    def num_samples(self) -> int:
        if self.metadata.is_complex:
            return self.tensor.shape[-2]
        return self.tensor.shape[-1]

    @property
    def device(self) -> torch.device:
        return self.tensor.device

    def to(self, device: torch.device) -> "SignalData":
        return SignalData(
            tensor=self.tensor.to(device),
            metadata=self.metadata,
            label=self.label,
        )

    def to_complex(self) -> torch.Tensor:
        """Convert interleaved representation to torch.complex64."""
        if not self.metadata.is_complex:
            raise ValueError("Signal is not complex-valued.")
        return torch.complex(self.tensor[..., 0], self.tensor[..., 1])

    @classmethod
    def from_complex(
        cls, tensor: torch.Tensor, metadata: Optional[SignalMetadata] = None
    ) -> "SignalData":
        """Create SignalData from a torch.complex64 tensor."""
        interleaved = torch.stack([tensor.real, tensor.imag], dim=-1)
        meta = metadata or SignalMetadata()
        meta.is_complex = True
        return cls(tensor=interleaved, metadata=meta)
