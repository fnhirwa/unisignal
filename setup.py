"""Build script for UniSignal's optional Cython extensions.

Metadata lives in pyproject.toml. Extensions are compiled with OpenMP where
the toolchain supports it; if Cython, numpy headers or a C compiler are
missing (or compilation fails) the package still installs and falls back to
its pure-PyTorch implementations.

Set UNISIGNAL_NO_EXT=1 to skip building extensions entirely.
"""

import os
import sys

from setuptools import setup
from setuptools.command.build_ext import build_ext

EXTENSIONS = ["unisignal/_ext/_minirocket.pyx", "unisignal/_ext/_peaks.pyx"]


def _openmp_flags():
    if sys.platform == "win32":
        return ["/openmp", "/O2"], []
    if sys.platform == "darwin":
        # Apple clang lacks OpenMP by default; build single-threaded.
        return ["-O3"], []
    return ["-O3", "-fopenmp"], ["-fopenmp"]


class OptionalBuildExt(build_ext):
    """Do not fail the install when an extension cannot be compiled."""

    def run(self):
        try:
            super().run()
        except Exception as err:  # noqa: BLE001
            self.warn(f"Skipping UniSignal C extensions: {err}")

    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except Exception as err:  # noqa: BLE001
            self.warn(f"Failed to build {ext.name}: {err}; using the PyTorch fallback")


def get_extensions():
    if os.environ.get("UNISIGNAL_NO_EXT"):
        return []
    try:
        import numpy as np
        from Cython.Build import cythonize
        from setuptools import Extension
    except ImportError:
        return []
    compile_args, link_args = _openmp_flags()
    exts = [
        Extension(
            path[:-4].replace("/", "."),
            [path],
            include_dirs=[np.get_include()],
            extra_compile_args=compile_args,
            extra_link_args=link_args,
            define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
        )
        for path in EXTENSIONS
        if os.path.exists(path)
    ]
    # generated C goes to build/ so it never lands in the package or wheel
    return cythonize(
        exts, compiler_directives={"language_level": "3"}, build_dir="build/cython", quiet=True
    )


setup(ext_modules=get_extensions(), cmdclass={"build_ext": OptionalBuildExt})
