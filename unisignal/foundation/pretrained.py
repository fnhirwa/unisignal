"""Registry of named pretrained checkpoints with license gating and checksums.

A checkpoint is a `PretrainedSpec`: where the weights live (Hub repo id or
local directory, pinned revision), which license they are under, and
optionally the SHA-256 of each file. `load_pretrained` refuses to load
weights whose license requires acceptance until `accept_license` was called
(or ``UNISIGNAL_ACCEPT_LICENSES`` lists the name, or is ``all``), and
verifies the checksums before deserialising anything.

Register your own checkpoints (for example ones produced by
``examples/pretrain_forecaster.py`` and pushed to the Hub)::

    register_pretrained(PretrainedSpec(
        name="my-forecaster",
        source="my-org/patch-recurrent-small",
        revision="3f2a1c...",            # pin a commit for reproducibility
        license="apache-2.0",
    ))
    model = load_pretrained("my-forecaster")
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

__all__ = [
    "PretrainedSpec",
    "register_pretrained",
    "list_pretrained",
    "get_spec",
    "accept_license",
    "load_pretrained",
    "LicenseNotAcceptedError",
]

# Licenses usable without an explicit acceptance step.
PERMISSIVE = {"apache-2.0", "mit", "bsd-3-clause", "bsd-2-clause", "cc-by-4.0", "cc0-1.0"}
ENV_ACCEPT = "UNISIGNAL_ACCEPT_LICENSES"


class LicenseNotAcceptedError(PermissionError):
    """Raised when loading weights whose license was not accepted."""


@dataclass(frozen=True)
class PretrainedSpec:
    """A named checkpoint.

    Attributes:
        name: registry key.
        source: Hub repo id or local directory saved by ``save_pretrained``.
        license: SPDX-style id (``apache-2.0``) or a custom name.
        revision: Hub revision (commit hash recommended).
        license_url: where the license text lives (shown when gating).
        requires_acceptance: force the gate even for permissive licenses;
            non-permissive licenses always require acceptance.
        sha256: optional ``{filename: hexdigest}`` verified before loading.
        description: one line for `list_pretrained`.
        load_kwargs: extra keyword arguments for ``from_pretrained``.
    """

    name: str
    source: str
    license: str
    revision: Optional[str] = None
    license_url: Optional[str] = None
    requires_acceptance: bool = False
    sha256: dict[str, str] = field(default_factory=dict)
    description: str = ""
    load_kwargs: dict[str, Any] = field(default_factory=dict)

    @property
    def gated(self) -> bool:
        return self.requires_acceptance or self.license.lower() not in PERMISSIVE


_REGISTRY: dict[str, PretrainedSpec] = {}
_ACCEPTED: set[str] = set()


def register_pretrained(spec: PretrainedSpec, overwrite: bool = False) -> PretrainedSpec:
    if spec.name in _REGISTRY and not overwrite:
        raise ValueError(f"pretrained '{spec.name}' is already registered")
    _REGISTRY[spec.name] = spec
    return spec


def list_pretrained() -> dict[str, PretrainedSpec]:
    return dict(_REGISTRY)


def get_spec(name: str) -> PretrainedSpec:
    if name not in _REGISTRY:
        raise KeyError(f"unknown pretrained '{name}'; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def accept_license(name: str) -> None:
    """Record that the user accepted the license of checkpoint ``name``."""
    get_spec(name)
    _ACCEPTED.add(name)


def _accepted(name: str) -> bool:
    env = {s.strip() for s in os.environ.get(ENV_ACCEPT, "").split(",") if s.strip()}
    return name in _ACCEPTED or name in env or "all" in env


def _verify(directory: Path, sha256: dict[str, str]) -> None:
    for fname, expected in sha256.items():
        path = directory / fname
        if not path.is_file():
            raise FileNotFoundError(f"{fname} missing from {directory}")
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != expected.lower():
            raise ValueError(f"checksum mismatch for {fname}: got {digest.hexdigest()}")


def load_pretrained(name: str, **kwargs: Any):
    """Download (if needed), verify and instantiate a registered checkpoint.

    Extra keyword arguments go to ``AutoModel.from_pretrained`` (for example
    ``map_location``); hub options ``cache_dir`` and ``token`` are honoured.
    """
    from unisignal.hub.hub_mixin import resolve_pretrained_dir
    from unisignal.models.auto import AutoModel

    spec = get_spec(name)
    if spec.gated and not _accepted(name):
        raise LicenseNotAcceptedError(
            f"'{name}' is distributed under the '{spec.license}' license"
            + (f" ({spec.license_url})" if spec.license_url else "")
            + f". Review it, then call unisignal.foundation.accept_license('{name}') "
            f"or set {ENV_ACCEPT}={name}."
        )
    hub = {k: kwargs.pop(k) for k in ("cache_dir", "token") if k in kwargs}
    directory = resolve_pretrained_dir(spec.source, revision=spec.revision, **hub)
    _verify(directory, spec.sha256)
    return AutoModel.from_pretrained(directory, **{**spec.load_kwargs, **kwargs})
