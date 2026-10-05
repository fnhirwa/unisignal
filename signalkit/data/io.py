"""File readers: audio (WAV) and WFDB (PhysioNet) records.

Readers return ``float32`` tensors shaped ``(channels, time)``. Audio uses
`soundfile` when installed (any libsndfile format) and falls back to
`scipy.io.wavfile` for PCM/float WAV. The WFDB reader is a small native
implementation of the subset used by PTB-XL / most PhysioNet databases
(formats 16, 80 and 212), so the `wfdb` package is optional.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch

from signalkit.core.imports import is_module_available

PathLike = Union[str, Path]

# --------------------------------------------------------------------- audio


def load_audio(path: PathLike, mono: bool = False) -> tuple[torch.Tensor, int]:
    """Load an audio file as ``(channels, time)`` float32 in [-1, 1]."""
    path = str(path)
    if is_module_available("soundfile"):
        import soundfile as sf

        data, sr = sf.read(path, dtype="float32", always_2d=True)  # (time, channels)
        x = torch.from_numpy(np.ascontiguousarray(data.T))
    else:
        from scipy.io import wavfile

        sr, data = wavfile.read(path)
        data = np.asarray(data)
        if data.dtype == np.uint8:
            data = (data.astype(np.float32) - 128.0) / 128.0
        elif np.issubdtype(data.dtype, np.integer):
            data = data.astype(np.float32) / float(np.iinfo(data.dtype).max + 1)
        else:
            data = data.astype(np.float32)
        x = torch.from_numpy(np.ascontiguousarray(np.atleast_2d(data.T if data.ndim > 1 else data)))
    if mono and x.shape[0] > 1:
        x = x.mean(dim=0, keepdim=True)
    return x, int(sr)


def save_audio(path: PathLike, x: torch.Tensor, sample_rate: int) -> None:
    """Write ``(channels, time)`` float audio as 16-bit PCM WAV."""
    from scipy.io import wavfile

    arr = x.detach().cpu().numpy()
    arr = np.clip(arr, -1.0, 1.0 - 1.0 / 32768)
    wavfile.write(str(path), int(sample_rate), (arr.T * 32768).astype(np.int16))


# ---------------------------------------------------------------------- wfdb


@dataclass
class WFDBHeader:
    record_name: str
    n_sig: int
    fs: float
    sig_len: int
    file_names: list[str] = field(default_factory=list)
    fmts: list[str] = field(default_factory=list)
    gains: list[float] = field(default_factory=list)
    baselines: list[int] = field(default_factory=list)
    units: list[str] = field(default_factory=list)
    sig_names: list[str] = field(default_factory=list)
    comments: list[str] = field(default_factory=list)


def read_wfdb_header(path: PathLike) -> WFDBHeader:
    path = Path(path)
    if path.suffix != ".hea":
        path = path.with_suffix(".hea")
    lines = path.read_text().splitlines()
    comments = [ln[1:].strip() for ln in lines if ln.startswith("#")]
    lines = [ln for ln in lines if ln.strip() and not ln.startswith("#")]
    rec = lines[0].split()
    fs = float(rec[2].split("/")[0]) if len(rec) > 2 else 250.0
    hdr = WFDBHeader(
        record_name=rec[0],
        n_sig=int(rec[1]),
        fs=fs,
        sig_len=int(rec[3]) if len(rec) > 3 else 0,
        comments=comments,
    )
    for ln in lines[1 : 1 + hdr.n_sig]:
        parts = ln.split()
        hdr.file_names.append(parts[0])
        hdr.fmts.append(parts[1].split("x")[0].split(":")[0].split("+")[0])
        gain_field = parts[2] if len(parts) > 2 else "200"
        unit = "mV"
        if "/" in gain_field:
            gain_field, unit = gain_field.split("/", 1)
        baseline = None
        if "(" in gain_field:
            gain_field, base = gain_field.split("(")
            baseline = int(base.rstrip(")"))
        gain = float(gain_field) or 200.0
        hdr.gains.append(gain)
        hdr.units.append(unit)
        adc_zero = int(parts[4]) if len(parts) > 4 else 0
        hdr.baselines.append(baseline if baseline is not None else adc_zero)
        hdr.sig_names.append(parts[8] if len(parts) > 8 else f"sig{len(hdr.sig_names)}")
    return hdr


def _read_fmt212(raw: np.ndarray, n_samples: int) -> np.ndarray:
    raw = raw[: (n_samples * 3 + 1) // 2].astype(np.int32)
    pad = (-len(raw)) % 3
    raw = np.concatenate([raw, np.zeros(pad, np.int32)]).reshape(-1, 3)
    a = raw[:, 0] | ((raw[:, 1] & 0x0F) << 8)
    b = raw[:, 2] | ((raw[:, 1] & 0xF0) << 4)
    out = np.empty(len(a) * 2, dtype=np.int32)
    out[0::2], out[1::2] = a, b
    out[out > 2047] -= 4096
    return out[:n_samples]


def read_wfdb(path: PathLike, physical: bool = True) -> tuple[torch.Tensor, WFDBHeader]:
    """Read a WFDB record (``.hea`` + ``.dat``) as ``(channels, time)``.

    All signals must share one ``.dat`` file and format (the common case).
    """
    path = Path(path)
    base = path.with_suffix("") if path.suffix in (".hea", ".dat") else path
    hdr = read_wfdb_header(base.with_suffix(".hea"))
    if len(set(hdr.file_names)) != 1 or len(set(hdr.fmts)) != 1:
        raise NotImplementedError("Multi-file / mixed-format WFDB records are not supported")
    fmt = hdr.fmts[0]
    raw_path = base.parent / hdr.file_names[0]
    n = hdr.n_sig
    if fmt == "16":
        data = np.fromfile(raw_path, dtype="<i2").astype(np.int32)
    elif fmt == "80":
        data = np.fromfile(raw_path, dtype=np.uint8).astype(np.int32) - 128
    elif fmt == "212":
        raw = np.fromfile(raw_path, dtype=np.uint8)
        total = hdr.sig_len * n if hdr.sig_len else (len(raw) * 2) // 3
        data = _read_fmt212(raw, total)
    else:
        raise NotImplementedError(f"WFDB format {fmt} not supported; install `wfdb`")
    length = hdr.sig_len or len(data) // n
    digital = data[: length * n].reshape(length, n).T
    if not physical:
        return torch.from_numpy(np.ascontiguousarray(digital)), hdr
    gains = np.asarray(hdr.gains, dtype=np.float32)[:, None]
    base_v = np.asarray(hdr.baselines, dtype=np.float32)[:, None]
    phys = (digital.astype(np.float32) - base_v) / gains
    return torch.from_numpy(np.ascontiguousarray(phys)), hdr


def write_wfdb(
    path: PathLike,
    signal: np.ndarray,
    fs: float,
    sig_names: Optional[list[str]] = None,
    gain: float = 1000.0,
    units: str = "mV",
) -> None:
    """Write a format-16 WFDB record (used for tests and data export)."""
    path = Path(path)
    signal = np.asarray(signal, dtype=np.float64)
    n_sig, length = signal.shape
    sig_names = sig_names or [f"sig{i}" for i in range(n_sig)]
    digital = np.clip(np.round(signal * gain), -32768, 32767).astype("<i2")
    dat_name = path.name + ".dat"
    digital.T.tofile(path.parent / dat_name)
    lines = [f"{path.name} {n_sig} {fs:g} {length}"]
    for name in sig_names:
        lines.append(f"{dat_name} 16 {gain:g}(0)/{units} 16 0 0 0 0 {name}")
    (path.parent / (path.name + ".hea")).write_text("\n".join(lines) + "\n")
