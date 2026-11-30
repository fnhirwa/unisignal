"""Optional compiled extensions.

Built from Cython sources at install time when a compiler is available.
`HAS_MINIROCKET_EXT` tells whether the fast CPU kernel is importable; every
feature has a pure-PyTorch fallback.
"""

try:  # pragma: no cover - depends on build environment
    from unisignal._ext import _minirocket  # noqa: F401

    HAS_MINIROCKET_EXT = True
except ImportError:  # pragma: no cover
    _minirocket = None
    HAS_MINIROCKET_EXT = False

try:  # pragma: no cover
    from unisignal._ext import _peaks  # noqa: F401

    HAS_PEAKS_EXT = True
except ImportError:  # pragma: no cover
    _peaks = None
    HAS_PEAKS_EXT = False
