# Development

```bash
git clone https://github.com/fnhirwa/unisignal && cd unisignal
pip install -e ".[dev,docs]"
python setup.py build_ext --inplace     # optional Cython kernels
pre-commit install
```

## Tests and linting

```bash
pytest                                     # full suite; CUDA tests skip without a GPU
pytest tests/test_docs.py                  # runs the code in these docs
ruff check unisignal tests && ruff format --check unisignal tests
```

Blocks fenced as ` ```python ` in `docs/` are executed by `tests/test_docs.py`,
in order and in a temporary directory, so examples cannot drift from the
code. Use ` ```py ` for snippets that cannot run in CI, such as dataset
downloads or Hub uploads.

Notebooks in `examples/notebooks/` are executed by the same test module and
rendered into the docs.

## Documentation

```bash
mkdocs serve          # live preview at http://127.0.0.1:8000
mkdocs build --strict # what CI runs; warnings fail the build
```

The API reference is generated from docstrings (Google style) by
mkdocstrings. The site is deployed to GitHub Pages by
`.github/workflows/docs.yml` on every push to `main`. Pull requests build the
site without deploying it.

!!! note "One-time setup"
    In the repository settings, under **Pages → Build and deployment**, set
    the source to **GitHub Actions**.

## Native extensions

Cython sources live in `unisignal/_ext/*.pyx`. Every compiled kernel must
have a pure-PyTorch fallback and a test that compares the two
implementations. `setup.py` compiles with OpenMP on Linux and Windows, builds
single-threaded on macOS, and never fails the install.

## Releasing

1. Update `version` in `pyproject.toml` and `unisignal/__init__.py`, and
   update `CHANGELOG.md`.
2. Tag `vX.Y.Z` and publish a GitHub release. `wheels.yml` builds the sdist
   and wheels, smoke-tests the Linux wheel, and publishes to PyPI through
   trusted publishing.
